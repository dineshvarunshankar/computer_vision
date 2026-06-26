import cv2
import numpy as np

def shi_tomasi(image):
    gray_img = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray_img_float = np.float32(gray_img) #not strictly required to be in float compared to harris detector
    #max_corners=1000
    #quality_level=0.01
    #min_distance=10
    corners = cv2.goodFeaturesToTrack(gray_img_float, 1000, 0.01, 10) #outputs a list of corners
    #since it returns coordinates as floats, we need to convert them to integers
    corners = np.intp(corners)
    #mark corners in green
    for i in corners:
        x, y = i.ravel() #ravel() flattens the array into a 1D array
        cv2.circle(image, (x, y), 3, (0, 255, 0), -1)
    return image