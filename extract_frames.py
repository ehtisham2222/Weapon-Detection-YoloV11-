import cv2
import os

video_path = "gun_video.mp4"
output_dir = "dataset/images/train"

os.makedirs(output_dir, exist_ok=True)

cap = cv2.VideoCapture(video_path)
count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if count % 10 == 0:  # save every 10th frame
        cv2.imwrite(f"{output_dir}/frame_{count}.jpg", frame)

    count += 1

cap.release()
print("Frames extracted successfully!")
