import cv2

cap_obs = cv2.VideoCapture(4, cv2.CAP_DSHOW)
cap_obs.set(cv2.CAP_PROP_BUFFERSIZE, 1)
# 可选：固定分辨率和帧率，和OBS虚拟相机输出对齐
cap_obs.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap_obs.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap_obs.isOpened():
    print("❌ idx=4 DSHOW打开失败")
else:
    print("✅ idx=4 DSHOW 打开成功，等待画面...")

while True:
    ret, frame = cap_obs.read()
    if ret:
        cv2.imshow("OBS-Camera DSHOW idx=4", frame)
    k = cv2.waitKey(1) & 0xFF
    if k == ord('q'):
        break

cap_obs.release()
cv2.destroyAllWindows()
