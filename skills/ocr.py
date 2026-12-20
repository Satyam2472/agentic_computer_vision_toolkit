"""
We are going to build the OCR (Optical Character Reader using the PyTesseract library)
Note that on a noisy image PyTesseract does not work, so we need to remove the noise first then extract the text
"""

import cv2
import numpy as np
import pytesseract

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


def ocr(image):

    # 1. Load image
    img = cv2.imread(image, cv2.IMREAD_GRAYSCALE)

    # denoise the image
    denoising = cv2.medianBlur(img, 5)

    text = pytesseract.image_to_string(img)
    return {"image": image, "meta": {"tool": "ocr", "extracted_text": text}}
    # return text


