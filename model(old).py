"""
Интерфейс модели. Mode "mock" возвращает простую строку LaTeX для теста.
Mode "pytorch" — заглушка, где нужно подключить pix2tex/вашу модель.
"""
import time
from typing import Tuple
from pix2tex.cli import LatexOCR

class InferenceModel:
    def __init__(self, mode: str = "mock"):
        self.mode = mode
        if self.mode == "pytorch":
            self._load_pytorch_model()

    def _load_pytorch_model(self):
        # Здесь примерно:
        # import torch
        # self.model = torch.load("model.pt")  # либо логика загрузки pix2tex
        # self.model.eval()
        # Для pix2tex возможно придётся следить за зависимостями и tokenizer'ами.
        # Оставляем заглушку — замените на реальную загрузку.
        self.model = LatexOCR()
        print("Pytorch model loader: replace with real loader (pix2tex etc.)")

    def infer(self, img) -> Tuple[str, float]:
        """
        Принимает изображение (PIL или numpy), возвращает (latex_str, confidence)
        """
        if self.mode == "mock":
            # Простой демонстрационный LaTeX (1) x^2 + 3x = 0
            time.sleep(0.2)  # имитируем задержку
            return r"x^2 + 3x = 0", 0.95
        elif self.mode == "pytorch":
            # Здесь будет код инференса с моделью pytorch/pix2tex
            # Например: out = self.model(img_tensor); latex = decode(out)

            out = self.model(img)
            latex = decode(out)

            latex = r"\frac{1}{2}x^2 + 3x = 0"
            conf = 0.87
            return latex, conf
        else:
            raise ValueError("Unknown model mode: " + str(self.mode))