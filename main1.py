import cv2
from tracker import * 

# 1. Initialize tracker and background model
tracker = EuclideanDistTracker()
object_detector = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=500)

# 2. Load your two physical images (from the current script folder)
frame1 = cv2.imread("test/frame_1.10s.webp")  
frame2 = cv2.imread("test/frame_1.15s.webp")  

# Safety Check: Did the images load?
if frame1 is None or frame2 is None:
    print("Error: Could not load your images. Make sure 'car1.jpg' and 'car2.jpg' are in the same folder as this script!")
    exit()

# If your custom images are different sizes, resize frame2 to match frame1
if frame1.shape != frame2.shape:
    frame2 = cv2.resize(frame2, (frame1.shape[1], frame1.shape[0]))

# --- STEP 3: HEIGHT & WIDTH CHECK FOR ROI ---
height, width, _ = frame1.shape
if height >= 720 and width >= 800:
    roi1 = frame1[340: 720, 500: 800]
    roi2 = frame2[340: 720, 500: 800]
    print("Applying cropped ROI [340:720, 500:800]...")
else:
    roi1 = frame1
    roi2 = frame2
    print(f"Images are {width}x{height}. Processing the full image instead of cropping.")


# --- STEP 4: FORCE MOG2 TO LEARN THE FIRST IMAGE ---
# learningRate=1.0 forces MOG2 to immediately set roi1 as the static background
_ = object_detector.apply(roi1, learningRate=1.0) 


# --- STEP 5: DETECT CHANGES ON THE SECOND IMAGE ---
# learningRate=0 prevents MOG2 from adapting; it only compares roi2 to roi1
mask = object_detector.apply(roi2, learningRate=0)

# Clean up shadows using Thresholding
_, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)


# --- STEP 6: CONTOUR DETECTION ---
contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
image_area=roi1.shape[0]*roi1.shape[1]
min_area=max(10,image_area*0.01)
detections = []
for cnt in contours:
    area = cv2.contourArea(cnt)       
    if area > min_area:       
        x, y, w, h = cv2.boundingRect(cnt)               
        detections.append([x, y, w, h])               


# --- STEP 7: TRACKING ---
# Pass detections to tracker
boxes_ids = tracker.update(detections)
for box_id in boxes_ids:
    x, y, w, h, id = box_id
    font_scale=max(0.5,min(1.5,width/400))
    if width<100:
        thickness=1
    else:
        thickness=max(1,int(width/300))
    # Draw tracking ID and bounding box on the second frame's ROI
    cv2.putText(roi2, f"ID: {id}", (x, y - 5), cv2.FONT_HERSHEY_PLAIN, 1.5, (255, 0, 0), 2)
    cv2.rectangle(roi2, (x, y), (x + w, y + h), (0, 255, 0), thickness)


# --- STEP 8: SAVE & DISPLAY RESULT ---
# Save the final annotated second image
cv2.imwrite("tracked_result_2_images.jpg", frame2)
print("Finished! Saved output as 'tracked_result_2_images.jpg'")



# Show the windows
display_width = max(300, width)
display_height = max(300, height)
if width < 50 or height < 50:
    # Resize for display if very small
    display_roi = cv2.resize(roi2, (max(300, roi2.shape[1]*3), max(300, roi2.shape[0]*3)))
    display_mask = cv2.resize(mask, (max(300, mask.shape[1]*3), max(300, mask.shape[0]*3)))
    cv2.imshow("Detected & Tracked Result (Image 2)", display_roi)
    cv2.imshow("MOG2 Difference Mask", display_mask)
else:
    cv2.imshow("Detected & Tracked Result (Image 2)", roi2)
    cv2.imshow("MOG2 Difference Mask", mask)

# Freeze the windows open until you press any key
cv2.waitKey(0)
cv2.destroyAllWindows()