import numpy as np
import cv2
import random
import scipy.ndimage

def add_depth_image_noise(depth):
    if np.random.random() < 0.25:
        src = np.array((depth/np.max(depth))*255,np.uint8)
        kernel = np.ones((5, 5), np.uint8)
        # edge = cv2.Canny(src, 60, 80)
        edge = cv2.Canny(src, 10, 20)
        for _ in range(0,random.randint(0,1)):
            edge = cv2.dilate(edge,kernel)
        # cv2.imshow("edge", edge)
        # cv2.waitKey(50)
        # edge = 5000.0*(np.array(edge/255,np.float64))
        edge = (np.float64(edge)*200.0*(np.random.random()-0.5) )
        depth = depth + edge

    if np.random.random() < 0.25:
        number_of_iterations = 6 
        row,col = depth.shape
        circle_image = np.zeros((row,col),np.uint8)
        for _ in range(number_of_iterations):
            x = np.random.randint(0,col)
            y = np.random.randint(0,row)
            circle_image = cv2.circle(circle_image, (x,y), np.random.randint(5,50), (1,), -1)
        depth = depth + (np.float64(circle_image)*200.0*(np.random.random()-0.5) )


    if np.random.random() < 0.25:
        filter_size = int(np.random.randint(0,4)*2 + 3)
        depth = scipy.ndimage.median_filter(depth, size=(filter_size,filter_size))


    if np.random.random() < 0.25:
        row,col = depth.shape
        gaussian_noise = np.random.random()*2
        gauss = np.random.randn(row,col)*gaussian_noise
        depth = depth + np.array(gauss,np.float32)


    return depth
