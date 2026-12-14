import cv2
import threading
import time

class ThreadedCapture:
    def __init__(self, idx, backend, win_name):
        self.idx = idx
        self.backend = backend
        self.win_name = win_name
        self.cap = cv2.VideoCapture(self.idx, self.backend)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.latest_frame = None
        self.running = False
        self.thread = None

    def start(self):
        if not self.cap.isOpened():
            print(f"❌ {self.win_name} 打开失败！idx={self.idx}")
            return False
        print(f"✅ {self.win_name} 启动成功 idx={self.idx}")
        self.running = True
        self.thread = threading.Thread(target=self._read_loop, daemon=True)
        self.thread.start()
        return True

    def _read_loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                self.latest_frame = frame.copy()
            else:
                time.sleep(0.005)

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join()
        self.cap.release()

if __name__ == "__main__":
    # 初始化两路
    stream_obs = ThreadedCapture(idx=4, backend=cv2.CAP_DSHOW, win_name="OBS-Camera")
    stream_droid = ThreadedCapture(idx=3, backend=cv2.CAP_MSMF, win_name="DroidCam-Video")

    ok1 = stream_obs.start()
    ok2 = stream_droid.start()
    if not (ok1 and ok2):
        stream_obs.stop()
        stream_droid.stop()
        exit()

    # 主线程：合并两路画面，单窗口预览
    while True:
        f1 = stream_obs.latest_frame
        f2 = stream_droid.latest_frame

        if f1 is not None and f2 is not None:
            # 保证高度一致，防止 hconcat 报错（分辨率不一样时自动缩放右图对齐左图高度）
            h1, w1 = f1.shape[:2]
            h2, w2 = f2.shape[:2]
            if h1 != h2:
                f2 = cv2.resize(f2, (int(w2 * h1 / h2), h1))
            combined = cv2.hconcat([f1, f2])
            cv2.imshow("Combined Left(OBS) | Right(DroidCam)", combined)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    stream_obs.stop()
    stream_droid.stop()
    cv2.destroyAllWindows()
