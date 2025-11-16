from pix2tex.cli import LatexOCR
from texteller import load_model, load_tokenizer, img2latex

class InferenceModel:
    def __init__(self):
        self.modelPix2tex = LatexOCR()

        self.modelTexteller = load_model(use_onnx=False)
        self.tokenizerTexteller = load_tokenizer()

        self.img2latex = img2latex

    def inferPix2tex(self, img):
        return self.modelPix2tex(img)

    def inferTexteller(self, img):
        return self.img2latex(self.modelTexteller, self.tokenizerTexteller, img)[0]