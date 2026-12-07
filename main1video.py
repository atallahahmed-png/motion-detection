import cv2
import os
from tracker import *


#in conclusion : MOG2 failed on low quality videos 
try:
    tracker = EuclideanDistTracker()
    print("Tracker imported successfully")
except Exception as e:
    print(f"Error importing tracker: {e}")
    exit()

# 1. Open the video file - CHANGE THIS TO YOUR VIDEO PATH
video_path = "test/1.mp4"  # <--- CHANGE THIS!

if not os.path.exists(video_path):
    print(f"Error: Video file '{video_path}' not found!")
    exit()

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print(f"Error: Could not open video file '{video_path}'")
    exit()

# Get video properties
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"Video: {video_path}")
print(f"Size: {width}x{height}, FPS: {fps}, Total frames: {total_frames}")

# Create output video writer
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter('tracked_result.avi', fourcc, fps, (width, height))

frame_count = 0
prev_gray = None

print("Processing video using frame differencing... Press 'q' to quit")

while True:
    ret, frame = cap.read()
    
    if not ret:
        print(f"End of video. Processed {frame_count} frames.")
        break
    
    frame_count += 1
    display_frame = frame.copy()
    
    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Apply Gaussian blur to reduce noise
    gray = cv2.GaussianBlur(gray, (21, 21), 0)
    
    # If this is the first frame, store it and continue
    if prev_gray is None:
        prev_gray = gray
        continue
    
    # --- METHOD 1: Frame differencing (detects ANY movement) ---
    diff = cv2.absdiff(prev_gray, gray)
    _, mask = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
    
    # Update previous frame
    prev_gray = gray
    
    # Clean up the mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    detections = []
    min_area = 50  # Adjust this based on your video
    
    # Debug: Print info every 30 frames
    if frame_count % 30 == 0:
        print(f"Frame {frame_count}: Found {len(contours)} contours")
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > min_area:
            x, y, w, h = cv2.boundingRect(cnt)
            # Add some padding to the bounding box
            padding = 5
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = min(width - x, w + 2 * padding)
            h = min(height - y, h + 2 * padding)
            detections.append([x, y, w, h])
    
    # Update tracker
    if len(detections) > 0:
        boxes_ids = tracker.update(detections)
    else:
        boxes_ids = []
    
    # Draw results
    for box_id in boxes_ids:
        x, y, w, h, id = box_id
        thickness = 2
        cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 255, 0), thickness)
        cv2.putText(display_frame, f"ID {id}", (x, y - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # Display info
    cv2.putText(display_frame, f"Frame: {frame_count}", (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(display_frame, f"Objects: {len(boxes_ids)}", (10, 60), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Show the mask for debugging
    mask_display = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    cv2.imshow("Movement Mask (Debug)", mask_display)
    
    # Show the frame
    cv2.imshow("Vehicle Tracking", display_frame)
    
    out.write(display_frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('p'):  # Press 'p' to pause
        cv2.waitKey(0)

cap.release()
out.release()
cv2.destroyAllWindows()

print(f"Finished processing {frame_count} frames!")