import cv2
import numpy as np
import matplotlib.pyplot as plt 
frame1 =cv2.imread('frame1.png')
frame2=cv2.imread('frame2.png')
if frame1 is None or frame2 is None:
    print("Error: Could not load one or both images. Check your file paths!")
    exit()

if frame1.shape != frame2.shape:
    frame2 = cv2.resize(frame2, (frame1.shape[1], frame1.shape[0]))

print(frame1.shape)


diff = cv2.absdiff(frame1, frame2)        

gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)        

blur = cv2.GaussianBlur(gray, (5,5), 0)        

_, thresh = cv2.threshold(blur, 20, 255, cv2.THRESH_BINARY)        

dilated = cv2.dilate(thresh, None, iterations=3)        

contours, _ = cv2.findContours(dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)        



for contour in contours:        
    (x, y, w, h) =  cv2.boundingRect(contour)             
    if  not (cv2.contourArea(contour) >5000 and cv2.contourArea(contour)<10000):             
        continue     
    motion_detected=True       
    cv2.rectangle(frame1, (x, y), (x+w, y+h), (0, 255, 0), 2)   
    cv2.rectangle(frame2, (x, y), (x+w, y+h), (0, 255, 0), 2)           

if motion_detected:
    cv2.putText(frame1, "Status: Movement", (10, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

cv2.imwrite("detected_motion_result.jpg", frame1)

# 6. Display the images on your screen
plt.figure(figsize=(10,10))
plt.subplot(1,2,1)
#cv2.imshow("Detected Motion (Output)", frame1)
plt.imshow( frame1)
#cv2.imshow("Difference Map (What changed)", dilated)

plt.subplot(1,2,2)
#cv2.imshow("Detected Motion (Output)", frame2)
plt.imshow(frame2)
# Wait indefinitely until you press any key to close the windows
cv2.waitKey(0)  
cv2.destroyAllWindows()
plt.show()