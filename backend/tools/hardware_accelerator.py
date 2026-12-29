import traceback
import importlib.util
import sys
from pathlib import Path

import psutil
import torch

from .common_tools import cpu_thread_limit


def available_memory(device):
    """Usable bytes on the selected device, or None if the driver cannot report it."""
    device = torch.device(device)
    try:
        if device.type == 'cuda':
            free, _ = torch.cuda.mem_get_info(device)
            # PyTorch can reuse its own free blocks even when the driver reports little space.
            return free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        if device.type not in ('cpu', 'mps'):
            return None
        free = psutil.virtual_memory().available
        if sys.platform == 'linux':
            # A container may see the host's RAM but only have a fraction of it.
            try:
                limit = int(Path('/sys/fs/cgroup/memory.max').read_text())
                used = int(Path('/sys/fs/cgroup/memory.current').read_text())
                free = min(free, max(0, limit - used))
            except (OSError, ValueError):
                pass
        if device.type == 'mps':
            free = min(free, torch.mps.recommended_max_memory() - torch.mps.current_allocated_memory())
        return max(0, free)
    except (AttributeError, OSError, RuntimeError, psutil.Error):
        return None


def memory_limited_batch(device, maximum, bytes_per_item):
    """Reserve most headroom for weights, temporal context, and other pipeline stages."""
    free = available_memory(device)
    budget = free // 4 if free is not None else 256 << 20
    return max(1, min(maximum, budget // bytes_per_item))


def prefetch_limit(shape, batch_size):
    height, width = shape
    # Keep queued BGR frames below 1/32 of host headroom, including on GPU runs.
    return memory_limited_batch('cpu', min(batch_size, 10), height * width * 3 * 8)


class HardwareAccelerator:

    # 类变量，用于存储单例实例
    _instance = None

    @classmethod
    def instance(cls):
        """获取单例实例"""
        if cls._instance is None:
            cls._instance = HardwareAccelerator()
            cls._instance.initialize()
        return cls._instance

    def __init__(self):
        self.__cuda = False
        self.__dml = False
        self.__mps = False
        self.__onnx_providers = []
        self.__enabled = True
        self.__device = None

    def initialize(self):
        limit = cpu_thread_limit()
        if torch.get_num_threads() > limit:
            torch.set_num_threads(limit)
        self.check_directml_available()
        self.check_cuda_available()
        self.check_mps_available()
        self.load_onnx_providers()

    def check_directml_available(self):
        self.__dml = importlib.util.find_spec("torch_directml")

    def check_cuda_available(self):
        self.__cuda = torch.cuda.is_available()

    def check_mps_available(self):
        self.__mps = torch.backends.mps.is_available() and torch.backends.mps.is_built()

    def load_onnx_providers(self):
        try:
            import onnxruntime as ort
            available_providers = ort.get_available_providers()
            for provider in available_providers:
                if provider in [
                    "CPUExecutionProvider"
                ]:
                    continue
                if provider not in [
                    "DmlExecutionProvider",         # DirectML，适用于 Windows GPU
                    "ROCMExecutionProvider",        # AMD ROCm
                    "MIGraphXExecutionProvider",    # AMD MIGraphX
                    "VitisAIExecutionProvider",     # AMD VitisAI，适用于 RyzenAI & Windows, 实测和DirectML性能似乎差不多
                    "OpenVINOExecutionProvider",    # Intel GPU
                    "MetalExecutionProvider",       # Apple macOS
                    "CoreMLExecutionProvider",      # Apple macOS
                    "CUDAExecutionProvider",        # Nvidia GPU
                ]:
                    print(f'ONNX 执行提供程序: {provider} 不支持，已跳过。')
                    continue
                print(f'检测到 ONNX 执行提供程序: {provider}')
                self.__onnx_providers.append(provider)
        except ModuleNotFoundError:
            print('ONNX 运行环境未安装，已跳过。')

    def has_accelerator(self):
        if not self.__enabled:
            return False
        return self.__cuda or self.__dml or self.__mps or len(self.__onnx_providers) > 0

    @property
    def accelerator_name(self):
        if not self.__enabled:
            return "CPU"
        if self.__cuda:
            return "GPU"
        if self.__mps:
            return "MPS"
        if self.__dml:
            return "DirectML"
        elif len(self.__onnx_providers) > 0:
            return ", ".join(self.__onnx_providers)
        else:
            return "CPU"

    @property
    def onnx_providers(self):
        if not self.__enabled:
            return ["CPUExecutionProvider"]
        return self.__onnx_providers

    def has_cuda(self):
        if not self.__enabled:
            return False
        return self.__cuda
    
    def has_mps(self):
        if not self.__enabled:
            return False
        return self.__mps

    def set_enabled(self, enable):
        self.__enabled = enable

    def get_available_vram_mb(self):
        """获取可用 GPU 显存（MB），无 GPU 返回 0"""
        if self.has_cuda() or self.has_mps():
            return (available_memory(self.device) or 0) / (1024 * 1024)
        return 0

    @property
    def device(self):
        """
        onnxruntime-directml 1.21.1-1.22.0(往上未测试) 和 torch-directml 不能同时初始化, 会相互影响
        提示site-packages/onnxruntime/capi/onnxruntime_inference_collection.py", line 266, in run
                return self._sess.run(output_names, input_feed, run_options)
                    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
            UnicodeDecodeError: 'utf-8' codec can't decode byte 0xb2 in position 344: invalid start bn 344: invalid start byte
        onnxruntime-directml 1.21.1 则正常, 但Win10跑不起来, Win11正常
        为了避免冲突以及避免重写一个QPT智能部署流程, 这里采用延迟初始化的方式+继续使用onnxruntime-directml 1.20.1
        当然SubtitleDetect放到一个独立进程去操作也是可以的
        """
        if self.__enabled:
            if self.__cuda:
                return torch.device("cuda:0")
            if self.__mps:
                return torch.device("mps")
            if self.__dml:
                try:
                    import torch_directml
                    return torch_directml.device(torch_directml.default_device())
                except:
                    traceback.print_exc()
                    self.__dml = False
        return torch.device("cpu")
