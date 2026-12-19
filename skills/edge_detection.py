	
# import the library
import cv2
import pandas as pd

"""
Always take the image and convert it into grayscale as edge detection is very difficut to perform on colored images
After converting the image into grayscale, we can apply various edge detection techniques such as Canny, Sobel, and Laplacian to detect edges in the image.
"""
# img = cv2.imread("data/exampleimage.jpg", cv2.IMREAD_GRAYSCALE)


def edge_by_sobel(image):

    img = cv2.imread(image, cv2.IMREAD_GRAYSCALE)
    # apply sobel edge detection
    sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)

    # compute the magnitude of the gradient
    grad_magnitude = cv2.magnitude(sobelx, sobely)

    # convert to uint8
    grad_magnitude = cv2.convertScaleAbs(grad_magnitude)

    # display processed image
    # cv2.imshow("Sobel edge detection", grad_magnitude)

    return grad_magnitude
   

# processed_img = edge_by_sobel("data/exampleimage.jpg")
# cv2.imshow("Sobel edge detection", processed_img)
# cv2.waitKey(0)
# cv2.destroyAllWindows()


# next is Laplacian Operator
