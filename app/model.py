from pix2tex.cli import LatexOCR

class InferenceModel:
    def __init__(self):
        self.model = LatexOCR()

    def infer(self, img):
        return self.model(img)


