import cv2
import os

# 输入视频
input_video = "data/640x480/RealAction.mp4"

# 输出视频
left_output = "data/640x480/left_eye.mp4"
right_output = "data/640x480/right_eye.mp4"

cap = cv2.VideoCapture(input_video)

if not cap.isOpened():
    raise RuntimeError("无法打开输入视频")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# 假设原视频为左右并排的双目视频
half_width = width // 2

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

left_writer = cv2.VideoWriter(
    left_output, fourcc, fps, (half_width, height)
)

right_writer = cv2.VideoWriter(
    right_output, fourcc, fps, (width - half_width, height)
)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # 左目
    left_frame = frame[:, :half_width]

    # 右目
    right_frame = frame[:, half_width:]

    left_writer.write(left_frame)
    right_writer.write(right_frame)

cap.release()
left_writer.release()
right_writer.release()

print("拆分完成！")
print("左目视频:", left_output)
print("右目视频:", right_output)