import cv2

# 依次替换 0,1,2,3
test_idx = 3
cap_droid = cv2.VideoCapture(test_idx, cv2.CAP_MSMF)
cap_droid.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if cap_droid.isOpened():
    print(f"MSMF idx={test_idx} opened")
else:
    print(f"MSMF idx={test_idx} open failed")

while True:
    ret, frame = cap_droid.read()
    if ret:
        cv2.imshow(f"DroidCam MSMF idx={test_idx}", frame)
    k = cv2.waitKey(1) & 0xFF
    if k == ord('q'):
        break

cap_droid.release()
cv2.destroyAllWindows()
