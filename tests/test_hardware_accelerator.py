from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from backend.tools import hardware_accelerator as hw
from backend.inpaint.utils.sttn_utils import frame_batches


def test_host_memory_respects_container_and_frame_size(monkeypatch):
    monkeypatch.setattr(hw.sys, 'platform', 'linux')
    monkeypatch.setattr(hw.psutil, 'virtual_memory', lambda: SimpleNamespace(available=8 << 30))
    files = {'memory.max': str(2 << 30), 'memory.current': str(1 << 30)}
    monkeypatch.setattr(hw.Path, 'read_text', lambda path: files[path.name])
    assert hw.available_memory('cpu') == 1 << 30
    assert hw.prefetch_limit((480, 852), 80) == 10
    assert hw.prefetch_limit((2160, 3840), 80) == 1
    files['memory.max'] = 'max'
    assert hw.available_memory('cpu') == 8 << 30
    assert hw.prefetch_limit((2160, 3840), 80) == 10
    assert hw.prefetch_limit((2160, 3840), 4) == 4


def test_device_memory_uses_selected_gpu_and_shared_memory(monkeypatch):
    device = torch.device('cuda:1')
    info = Mock(return_value=(1024, 8192))
    monkeypatch.setattr(torch.cuda, 'mem_get_info', info)
    monkeypatch.setattr(torch.cuda, 'memory_reserved', lambda d: 1024)
    monkeypatch.setattr(torch.cuda, 'memory_allocated', lambda d: 512)
    assert hw.available_memory(device) == 1536
    info.assert_called_once_with(device)
    info.side_effect = RuntimeError('unavailable')
    assert hw.available_memory(device) is None
    assert hw.memory_limited_batch(device, 16, 128 << 20) == 2
    monkeypatch.setattr(hw.sys, 'platform', 'darwin')
    monkeypatch.setattr(hw.psutil, 'virtual_memory', lambda: SimpleNamespace(available=4096))
    monkeypatch.setattr(torch.mps, 'recommended_max_memory', lambda: 8192)
    monkeypatch.setattr(torch.mps, 'current_allocated_memory', lambda: 1024)
    assert hw.available_memory('mps') == 4096
    monkeypatch.setattr(torch.mps, 'current_allocated_memory', lambda: 7168)
    assert hw.available_memory('mps') == 1024


def test_cuda_precedes_directml_and_cpu_override(monkeypatch):
    accelerator = hw.HardwareAccelerator()
    monkeypatch.setattr(hw.importlib.util, 'find_spec', lambda name: True)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    accelerator.check_directml_available()
    accelerator.check_cuda_available()
    assert accelerator.device == torch.device('cuda:0')
    assert accelerator.accelerator_name == 'GPU'
    accelerator.set_enabled(False)
    assert accelerator.device == torch.device('cpu')
    assert accelerator.get_available_vram_mb() == 0


def test_torch_respects_cpu_quota_and_keeps_lower_thread_setting(monkeypatch):
    accelerator = hw.HardwareAccelerator()
    monkeypatch.setattr(accelerator, 'load_onnx_providers', lambda: None)
    monkeypatch.setattr(hw, 'cpu_thread_limit', lambda: 3)
    monkeypatch.setattr(torch, 'get_num_threads', Mock(side_effect=[2, 8]))
    setter = Mock()
    monkeypatch.setattr(torch, 'set_num_threads', setter)
    accelerator.initialize()
    setter.assert_not_called()
    accelerator.initialize()
    setter.assert_called_once_with(3)


def test_frame_batch_pressure_and_oom_retry_keep_order(monkeypatch):
    frames = torch.arange(9)
    calls = []

    def layer(batch):
        calls.append(len(batch))
        if len(batch) > 2:
            raise torch.cuda.OutOfMemoryError()
        return batch + 1

    monkeypatch.setattr(hw, 'available_memory', lambda device: 8 << 30)
    assert torch.equal(frame_batches(layer, frames, 432 * 240, decode=True), frames + 1)
    assert calls == [4, 2, 2, 2, 2, 1]
    calls.clear()
    assert torch.equal(frame_batches(layer, frames, 432 * 240, decode=True), frames + 1)
    assert calls == [2, 2, 2, 2, 1]
    calls.clear()
    monkeypatch.setattr(hw, 'available_memory', lambda device: 0)
    assert torch.equal(frame_batches(layer, frames, 432 * 240), frames + 1)
    assert calls == [1] * len(frames)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        frame_batches(Mock(side_effect=torch.cuda.OutOfMemoryError()), frames, 1)
    with pytest.raises(RuntimeError, match='invalid'):
        frame_batches(Mock(side_effect=RuntimeError('invalid')), frames, 1)


@pytest.mark.parametrize('duration,chosen', [(1., 2), (1.9, 4), (3., 4)])
def test_batch_calibration_uses_real_frames_once_and_respects_memory(monkeypatch, duration, chosen):
    from backend.inpaint.utils import sttn_utils

    clock = Mock(side_effect=[0., 4., 10., 10. + duration])
    monkeypatch.setattr(sttn_utils, '_batch_time', clock)
    monkeypatch.setattr(hw, 'available_memory', lambda device: 8 << 30)
    frames = torch.arange(16)
    calls = []

    def layer(batch):
        calls.append(len(batch))
        return batch * 2

    def run(values):
        calls.clear()
        assert torch.equal(frame_batches(layer, values, 432 * 240, decode=True), values * 2)

    run(frames)
    assert calls == [4, 4, 2, 2] + [chosen] * (4 // chosen)
    run(frames)
    assert calls == [chosen] * (16 // chosen)
    run(frames[:8].float())
    assert calls == [4, 4]
    monkeypatch.setattr(hw, 'available_memory', lambda device: 0)
    run(frames)
    assert calls == [1] * 16
    assert clock.call_count == 4


def test_batch_calibration_can_grow_when_memory_recovers(monkeypatch):
    from backend.inpaint.utils import sttn_utils

    calls = []
    def layer(x):
        calls.append(len(x))
        return x

    monkeypatch.setattr(sttn_utils, '_batch_time', Mock(side_effect=[0., 2., 2., 3.]))
    monkeypatch.setattr(hw, 'available_memory', lambda device: 900 << 20)
    frames = torch.arange(8)
    frame_batches(layer, frames, 432 * 240, decode=True)
    assert calls == [2, 2, 1, 1, 2]
    calls.clear()
    monkeypatch.setattr(hw, 'available_memory', lambda device: 4 << 30)
    frame_batches(layer, frames, 432 * 240, decode=True)
    assert calls == [4, 4]


def test_attention_splits_queries_without_dropping_any_keys(monkeypatch):
    from backend.inpaint.sttn import auto_sttn

    query = torch.randn(1, 4097, 4)
    key = torch.randn(1, 2048, 4)
    value = torch.randn_like(key)
    attention = auto_sttn.Attention()
    expected = attention(query, key, value)
    limit = Mock(return_value=1024)
    monkeypatch.setattr(auto_sttn, 'memory_limited_batch', limit)
    actual = attention.eval()(query, key, value)
    limit.assert_called_once()
    torch.testing.assert_close(actual, expected)
