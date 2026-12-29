from unittest.mock import Mock

import pytest
import torch

import api
from backend.inpaint import model_cache as cache
from backend.inpaint.propainter_inpaint import PropainterInpaint
from backend.inpaint.utils.sttn_utils import STTNInference
from backend.tools import hardware_accelerator as hardware


@pytest.fixture(autouse=True)
def memory(monkeypatch):
    cache.clear()
    available = Mock(return_value=8 << 30)
    monkeypatch.setattr(hardware, 'available_memory', available)
    yield available
    cache.clear()


def test_api_reuses_eval_weights_only_for_unchanged_model_and_device(tmp_path, monkeypatch):
    weights = tmp_path/'sttn.pth'
    torch.save({'netG': {}}, weights)
    build = Mock(side_effect=lambda init_weights: torch.nn.Identity())
    models = []

    def remove(*args):
        models.append(STTNInference('cpu', weights, build))

    monkeypatch.setattr(api, '_run_glyph_remover', remove)
    options = {'mask_strategy': 'glyph'}
    api._run_subtitle_remover(None, None, options)
    models[0].neighbor_stride = models[0].ref_length = -1
    api._run_subtitle_remover(None, None, options)
    assert models[0].model is models[1].model
    assert not models[1].model.training
    assert models[1].neighbor_stride > 0 and models[1].ref_length > 0
    assert STTNInference('cpu', weights, build).model is not models[0].model
    replacement = tmp_path/'other.pth'
    torch.save({'netG': {}}, replacement)
    replacement.replace(weights)
    api._run_subtitle_remover(None, None, options)
    assert models[-1].model is not models[0].model
    with cache.model_session():
        assert cache.load_weights('cuda:0', build, [weights], object) is not models[-1].model


def test_propainter_precision_isolated_and_dilation_is_request_local(tmp_path, monkeypatch):
    for name in ('raft-things.pth', 'recurrent_flow_completion.pth', 'ProPainter.pth'):
        (tmp_path/name).touch()
    for method in ('init_raft_model', 'init_fix_flow_model', 'init_inpaint_model'):
        monkeypatch.setattr(PropainterInpaint, method, lambda self: object())
    with cache.model_session():
        glyph = PropainterInpaint(torch.device('cuda:0'), tmp_path, use_fp16=False)
        glyph.mask_dilation = 0
    with cache.model_session():
        second = PropainterInpaint(torch.device('cuda:0'), tmp_path, use_fp16=False)
        assert second.model is glyph.model and second.mask_dilation == 4
        half = PropainterInpaint(torch.device('cuda:0'), tmp_path, use_fp16=True)
        assert half.model is not glyph.model


@pytest.mark.parametrize('available', [None, 1 << 30])
def test_cache_eviction_and_retry(tmp_path, memory, available):
    def weights():
        return cache.load_weights('cpu', 'test', [tmp_path], object)

    with cache.model_session():
        first = weights()
        memory.return_value = available
    memory.return_value = 8 << 30
    with pytest.raises(RuntimeError, match='failed'), cache.model_session():
        second = weights()
        assert second is not first
        raise RuntimeError('failed')
    with cache.model_session():
        third = weights()
        assert third is not second
        cache.clear()
        assert weights() is not third
