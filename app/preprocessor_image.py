from io import BytesIO
from typing import Tuple, Optional, List, Any, Dict
import re
from PIL import Image, ImageOps

def preprocess_image_bytes(image_bytes: bytes, max_size: Tuple[int,int]=(1600,1600)) -> Image.Image:
    """
    Базовая предобработка изображения перед передачей в pix2tex:
    - поворот по EXIF
    - автоконтраст
    - thumbnail (ограничение размера)
    """
    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    img = ImageOps.exif_transpose(img)
    img = ImageOps.autocontrast(img)
    img.thumbnail(max_size, Image.LANCZOS)
    return img