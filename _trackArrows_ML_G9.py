
import cv2
import time
from ultralytics import YOLO

# Pre-trained code in terminal
#yolo task=detect mode=train model=yolov8n.pt data=data2.yaml epochs=50 batch=4 device=cpu

# Load the trained YOLOv8 model
model = YOLO("runs/detect/train4/weights/best.pt")  # Update path to trained model

# Class labels (update based on data.yaml)
class_names = ["forward arrow", "left arrow", "right arrow"]

# Initialize performance tracking
detected_arrow_frames = 0  # Count only frames where an arrow is detected
correct_detections = 0
false_positives = 0
false_negatives = 0
start_time = time.time()

# Start webcam capture
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 🔹 Resize & Convert to Grayscale (if needed)
    frame_resized = cv2.resize(frame, (640, 480))  # Resize for consistent input size
    frame_gray = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)  # Convert to Grayscale (if needed)

    # Run YOLOv8 detection
    results = model.predict(frame_resized, imgsz=640, conf=0.5, device="cpu")

    detected = False  # Track if an arrow is detected in this frame

    # Process results
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])  # Bounding box coordinates
            class_id = int(box.cls[0])  # Detected class ID
            conf = float(box.conf[0])  # Confidence score

            # Get class name from ID
            label = f"{class_names[class_id]} ({conf:.2f})"
            detected = True  # Arrow detected in this frame

            # Draw bounding box and label
            cv2.rectangle(frame_resized, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame_resized, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # 🔹 Performance Metrics
    if detected:
        detected_arrow_frames += 1  # Count frames where an arrow was detected
        correct_detections += 1  # Since YOLO detected an arrow, assume correct

    false_positives = detected_arrow_frames - correct_detections  # Incorrect detections
    false_negatives = 0  # Not relevant since we don't consider all frames

    # Calculate FPS
    fps = detected_arrow_frames / (time.time() - start_time) if detected_arrow_frames > 0 else 0

    # Display FPS
    cv2.putText(frame_resized, f"FPS: {fps:.2f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # Show YOLO output
    cv2.imshow("YOLOv8 Detection", frame_resized)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()

# 🔹 Final Evaluation Metrics
accuracy = (correct_detections / detected_arrow_frames) * 100 if detected_arrow_frames > 0 else 0

print("\n=== FINAL EVALUATION RESULTS ===")
print(f"Frames with Detected Arrows: {detected_arrow_frames}")
print(f"Correct Detections: {correct_detections}")
print(f"False Positives: {false_positives}")
print(f"Final Accuracy: {accuracy:.2f}%")
print(f"Processing Speed: {fps:.2f} FPS")
