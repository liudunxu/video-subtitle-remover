"""Detection-driven STTN uses the same network with a different patch grid."""
from .auto_sttn import InpaintGenerator as STTNGenerator


class InpaintGenerator(STTNGenerator):
    # The checkpoint masks pixels before encoding. Attention uses the full context.
    patchsize = [(108, 60), (36, 20), (18, 10), (9, 5)]
