import cv2
import numpy as np

def harris_corners(image):
    #convert to grayscale
    gray_img = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    #float32
    gray_img_float = np.float32(gray_img)
    #harris corner detection
    # 3 is the size of the neighborhood - block size
    # 3 is the size of the kernel - aperture size for the Sobel operator
    # 0.04 is the k value - free parameter in the equation used to calculate window score (R)
    corners_img = cv2.cornerHarris(gray_img_float, 3,3,0.04) #outputs a score map of the same size as the image
    #mark corners in green
    image[corners_img > 0.01 * corners_img.max()] = [0, 255, 0]
    return image
