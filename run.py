import cv2
import numpy as np
import argparse
from algorithms.harris_detector import harris_corners
from algorithms.shi_tomasi_corners import shi_tomasi

##parse arguments
parser = argparse.ArgumentParser()
parser.add_argument('--image_path', '-i', type=str, required=True, help='path to the image')
parser.add_argument('--algorithm', '-a', type=str, required=True, choices=['harris', 'shi_tomasi'], help='algorithm to use')
args = parser.parse_args()

#load image
image = cv2.imread(args.image_path)

#run algorithm
if args.algorithm == 'harris':
    image = harris_corners(image)
elif args.algorithm == 'shi_tomasi':
    image = shi_tomasi(image)

#show result
cv2.imshow('Result', image)
cv2.waitKey(0)
cv2.destroyAllWindows()