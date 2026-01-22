#!/usr/bin/env python
# coding: utf-8

# In[1]:


import cv2
import numpy as np
import mediapipe as mp

mp_face = mp.solutions.face_detection
face_detector = mp_face.FaceDetection(0.7)

cap = cv2.VideoCapture(0)

while True:
    success, frame = cap.read()
    if not success:
        break

    H, W, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_detector.process(rgb)

    if result.detections:
        for detection in result.detections:

            box = detection.location_data.relative_bounding_box
            x = int(box.xmin * W)
            y = int(box.ymin * H)
            w = int(box.width * W)
            h = int(box.height * H)

            face = frame[y:y+h, x:x+w]
            gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)

            # ---------- BRIGHTNESS ----------
            brightness = np.mean(gray)
            bright_ok = brightness > 90
            bright_color = (0,255,0) if bright_ok else (0,0,255)

            # ---------- BLUR ----------
            blur = cv2.Laplacian(gray, cv2.CV_64F).var()
            blur_ok = blur > 1
            blur_color = (0,255,0) if blur_ok else (0,0,255)

            # ---------- DISTANCE ----------
            distance_ok = 120 < w < 220
            dist_color = (0,255,0) if distance_ok else (0,0,255)

            # ---------- HAIR ----------
            forehead = gray[0:int(h*0.25), :]
            hair_ok = np.mean(forehead) > 80
            hair_color = (0,255,0) if hair_ok else (0,0,255)

            # ---------- GROOMING SCORE ----------
            score = sum([bright_ok, blur_ok, distance_ok, hair_ok]) * 25

            if score >= 75:
                status = "Meeting Ready"
                status_color = (0,255,0)
            elif score >= 50:
                status = "Average"
                status_color = (0,255,255)
            else:
                status = "Improve Grooming"
                status_color = (0,0,255)

            # Face box
            cv2.rectangle(frame, (x,y), (x+w,y+h), status_color, 2)

            # ---------- DISPLAY ----------
            cv2.putText(frame, f"Brightness: {int(brightness)}",
                        (20,40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, bright_color, 2)

            cv2.putText(frame, f"Blur Level: {blur:.2f}",
                        (20,70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, blur_color, 2)

            cv2.putText(frame, f"Hair: {'OK' if hair_ok else 'Covering'}",
                        (20,100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, hair_color, 2)

            cv2.putText(frame, f"Distance: {'OK' if distance_ok else 'Adjust'}",
                        (20,130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, dist_color, 2)

            cv2.putText(frame, f"Grooming Score: {score}%",
                        (20,170), cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 3)

            cv2.putText(frame, f"Status: {status}",
                        (20,210), cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 3)

    cv2.imshow("Grooming Assistant", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()


# In[ ]:




