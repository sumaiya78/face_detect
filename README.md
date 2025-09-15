YOLOv8 People Detection
This project detects people in a video using the YOLOv8 model and OpenCV.
Bounding boxes are drawn around detected persons, and the estimated distance is displayed.
The output video is saved in 720p resolution.

Features
🎥 Detects people (class_id = 0) in any video.

📏 Approximates distance using bounding box height.

💾 Saves the processed video as output_720p.avi.

🖼️ Displays results in real-time with bounding boxes and labels.


Requirements
Install the following Python packages before running the script:
----pip install opencv-python cvzone ultralytics----


How to Run
Place your input video (e.g., face_1.mp4) in the same folder as the script.
Download YOLOv8 pretrained weights (COCO dataset):
yolo download yolov8l.pt
or download from Ultralytics GitHub
.
Run the Python script:
python detect_people.py
Press ESC to stop the preview window.

Output
The program will create a new file named output_720p.avi with detections.
Example (bounding boxes + distance):
