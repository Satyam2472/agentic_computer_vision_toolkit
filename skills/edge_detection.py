	
# import the library
import cv2
import pandas as pd
from PIL import Image
import numpy as np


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

"""
Always take the image and convert it into grayscale as edge detection is very difficut to perform on colored images
After converting the image into grayscale, we can apply various edge detection techniques such as Canny, Sobel, and Laplacian to detect edges in the image.
"""
# img = cv2.imread("data/exampleimage.jpg", cv2.IMREAD_GRAYSCALE)

"""
Sobel filter - It measures the change in the intensity in X and Y direction
"""


async def edge_by_sobel(image):

    # this need on disk path
    # img = cv2.imread(image, cv2.IMREAD_GRAYSCALE)

    # this works with in-memory
    img = _to_grayscale_array(image)

    # apply sobel edge detection
    sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)

    # compute the magnitude of the gradient
    grad_magnitude = cv2.magnitude(sobelx, sobely)

    # convert to uint8
    grad_magnitude = cv2.convertScaleAbs(grad_magnitude)

    # display processed image
    # cv2.imshow("Sobel edge detection", grad_magnitude)

    return {"image": grad_magnitude, "meta": {"tool": "edge_by_sobel"}}


    # return grad_magnitude
   
"""
Laplacian Operator - unlike Sobel filter, it measures the change in intensity in all direction
to detect areas where the intensity changes rapidly in any direction—these areas correspond to edges.
and it uses second order differential 

"""

async def edge_by_laplacian(image):
    
    # img = cv2.imread(image, cv2.IMREAD_GRAYSCALE)
    img = _to_grayscale_array(image)

    laplacian = cv2.Laplacian(img, cv2.CV_64F)

    laplacian_abs = cv2.convertScaleAbs(laplacian)

    return {"image": laplacian_abs, "meta": {"tool": "edge_by_laplacian"}}

    # return laplacian_abs


"""
Canny Edge Detection - it is still one of the most reliable edge detection algorithms.
Canny Edge Detection is one of the most popular edge-detection methods in use today because it is so robust and flexible.

Steps in Canny edge detection-
1. Noise Reduction
2. Calculating the Intensity Gradient of the Image
3. Suppression of False Edges
4. Hysteresis Thresholding

"""
async def edge_by_canny(image):

    # img = cv2.imread(image, cv2.IMREAD_GRAYSCALE)
    img = _to_grayscale_array(image)
    # gaussian blur
    blur = cv2.GaussianBlur(img, (7, 7), 1.2)

    # apply the Canny edge detection
    edges = cv2.Canny(blur, threshold1=20, threshold2=60)

    return {"image": edges, "meta": {"tool": "edge_by_canny"}}

    # return edges



# processed_img = edge_by_canny("data/exampleimage.jpg")
# cv2.imshow("edge detection", processed_img)
# cv2.waitKey(0)
# cv2.destroyAllWindows()


