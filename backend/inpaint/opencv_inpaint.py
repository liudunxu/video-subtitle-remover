import cv2

class OpenCVInpaint:

    def inpaint(self, frame, mask):
        return cv2.inpaint(frame, mask, 3, cv2.INPAINT_TELEA)

    def __call__(self, frames, mask):
        return [self.inpaint(frame, mask) for frame in frames]
