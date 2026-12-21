"""
We are going to build the OCR (Optical Character Reader using the PyTesseract library)
Note that on a noisy image PyTesseract does not work, so we need to remove the noise first then extract the text
"""

import cv2
import numpy as np
import pytesseract
from PIL import Image

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


def _to_grayscale_array(image) -> np.ndarray:
    """
    Accepts either a PIL.Image or a numpy array (grayscale or BGR/RGB) and
    returns a single-channel grayscale numpy array, ready for OpenCV ops.
    Does NOT touch disk — this is for in-memory pipeline images, not file paths.
    """
    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            return image
        # Assume BGR, since that's what earlier cv2 steps in this pipeline produce
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if isinstance(image, Image.Image):
        return cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2GRAY)

    raise TypeError(f"Unsupported image type for edge detection: {type(image)}")


async def ocr(image):

    # 1. Load image
    # img = cv2.imread(image, cv2.IMREAD_GRAYSCALE)
    img = _to_grayscale_array(image)

    # denoise the image
    denoising = cv2.medianBlur(img, 5)

    text = pytesseract.image_to_string(img)
    return {"image": image, "meta": {"tool": "ocr", "extracted_text": text}}
    # return text


