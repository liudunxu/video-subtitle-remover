from backend.config import config
from backend.model_store import ensure
from backend.tools.constant import SubtitleDetectMode

_DETECTORS = {
    SubtitleDetectMode.PP_OCRv5_MOBILE: ("ocr-fast", "PP-OCRv5_mobile_det"),
    SubtitleDetectMode.PP_OCRv5_SERVER: ("ocr", "PP-OCRv5_server_det"),
}


class ModelConfig:
    def __init__(self):
        mode = config.subtitleDetectMode.value
        if mode not in _DETECTORS:
            raise ValueError(f"Invalid subtitle detect mode: {mode}")
        self._detector, self.DET_MODEL_NAME = _DETECTORS[mode]

    @property
    def DET_MODEL_DIR(self):
        return str(ensure(self._detector))

    @property
    def STTN_AUTO_MODEL_PATH(self):
        return str(ensure('sttn-auto') / 'infer_model.pth')

    @property
    def STTN_DET_MODEL_PATH(self):
        return str(ensure('sttn') / 'sttn.pth')

    @property
    def LAMA_MODEL_DIR(self):
        return str(ensure('lama'))

    @property
    def PROPAINTER_MODEL_DIR(self):
        return str(ensure('propainter'))
