import cv2
print(cv2.__version__)
try:
    import cv2.sfm
    print("cv2.sfm is available")
except Exception as e:
    print("cv2.sfm is not available:", e)
