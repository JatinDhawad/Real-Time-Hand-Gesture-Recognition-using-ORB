import cv2

orb = cv2.ORB_create(nfeatures=1000)

def extract_orb(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    keypoints, descriptors = orb.detectAndCompute(gray, None)
    return descriptors
