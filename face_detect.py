import cv2
import cvzone
from ultralytics import YOLO

# Load the video file
video = cv2.VideoCapture("walking.mp4")

# Load YOLOv8 model
detector = YOLO("yolov8l.pt")

# We're only interested in detecting people
targetClass = ["person"]

# Conversion factor from pixels to meters (approximation)
PIXEL_TO_METER = 50

while True:
    ret, frame = video.read()
    if not ret:
        break

    # Run detection
    detections = detector(frame, stream=True)

    for result in detections:
        for obj in result.boxes:
            # Get bounding box coordinates
            xA, yA, xB, yB = map(int, obj.xyxy[0])
            width, height = xB - xA, yB - yA
            centerX, centerY = xA + width // 2, yA + height // 2

            # Extract confidence and class ID
            confidence = float(obj.conf[0])
            class_id = int(obj.cls[0])

            if class_id == 0:  # person class in COCO dataset
                # Draw box and estimate distance
                cvzone.cornerRect(frame, (xA, yA, width, height), l=8)

                estimated_distance = round(height / PIXEL_TO_METER, 2)

                cvzone.putTextRect(
                    frame, f'Person: {estimated_distance} m',
                    (max(0, xA), max(30, yA)),
                    scale=0.7, thickness=1, offset=3
                )

    # Show output
    cv2.imshow("YOLOv8 People Distance", frame)

    # Press ESC to close
    if cv2.waitKey(20) & 0xFF == 27:
        break

video.release()
cv2.destroyAllWindows()
