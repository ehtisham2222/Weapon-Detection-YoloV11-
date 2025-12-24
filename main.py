import cv2
import cvzone
import math
import os
from ultralytics import YOLO

# =====================
# LOAD MODEL (ONCE)
# =====================
model = YOLO("model.pt")
classnames = ['Weapon']
CONF_THRESHOLD = 15

image_extensions = ['.jpg', '.jpeg', '.png']
video_extensions = ['.mp4', '.avi', '.mov', '.mkv']

# =====================
# MAIN LOOP
# =====================
while True:

    file_path = input(
        "\nEnter image or video file name (or press q to quit): "
    ).strip()

    if file_path.lower() == 'q':
        print("👋 Exiting program...")
        break

    ext = os.path.splitext(file_path)[1].lower()

    # =====================
    # IMAGE DETECTION
    # =====================
    if ext in image_extensions:
        frame = cv2.imread(file_path)

        if frame is None:
            print("❌ Image not found!")
            continue

        frame = cv2.resize(frame, (640, 480))
        results = model(frame)

        for info in results:
            for box in info.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confidence = math.ceil(box.conf[0] * 100)

                if confidence > CONF_THRESHOLD:
                    cv2.rectangle(frame, (x1, y1), (x2, y2),
                                  (0, 255, 0), 2)
                    cvzone.putTextRect(
                        frame,
                        f'Weapon {confidence}%',
                        (x1, y1 - 10),
                        scale=1,
                        thickness=2
                    )

        cv2.imshow("Weapon Detection - Image", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    # =====================
    # VIDEO DETECTION
    # =====================
    elif ext in video_extensions:
        cap = cv2.VideoCapture(file_path)

        if not cap.isOpened():
            print("❌ Video not found!")
            continue

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.resize(frame, (640, 480))
            results = model(frame)

            for info in results:
                for box in info.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    confidence = math.ceil(box.conf[0] * 100)

                    if confidence > CONF_THRESHOLD:
                        cv2.rectangle(frame, (x1, y1), (x2, y2),
                                      (0, 255, 0), 2)
                        cvzone.putTextRect(
                            frame,
                            f'Weapon {confidence}%',
                            (x1, y1 - 10),
                            scale=1,
                            thickness=2
                        )

            cv2.imshow("Weapon Detection - Video", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

    # =====================
    # INVALID FILE
    # =====================
    else:
        print("❌ Unsupported file format!")
