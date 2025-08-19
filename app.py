import cv2
import csv 
import numpy as np 
from datetime import datetime
import os

# instanciate facecascade 
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# instanciate video capture
video_capture = cv2.VideoCapture(0)

# condition for logging
last_logged_time = datetime.now()
log_interval = 5

# func to log face count with timestamp 
def log_face_count(count,timestamp):
    with open('log_file.csv','a', newline='') as file:
        csv_writer = csv.writer(file)
        if not os.path.exists('log_file.csv'):
            # write header
            csv_writer.writerow(["Timestamp","Face Count"])
        else:
            csv_writer.writerow([timestamp,count])

while True:
    # read the frame 
    ret, frame = video_capture.read()
    
    # check if, video_capture is able to read frame 
    if not ret:
        print("error detecting frame")
        
    # convert frame to grayscale
    grayscale = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    
    # get all the faces in the frame 
    faces = face_cascade.detectMultiScale(grayscale,scaleFactor=1.3)
    
    no_of_face_in_frame = len(faces)
    face_count_text = f"There are {no_of_face_in_frame} face in the frame."
    
    # draw rectangel around face
    for (x,y,w,h) in faces:
        cv2.rectangle(frame, (x,y), (x+w, y+h), (0,0,255),3)
        
        # draw circle at the center of face
        center_x = x+w // 2 
        center_y = y+h // 2 
        cv2.circle(frame, (center_x,center_y), 5, (0,255,0), 3)
        
    # get frame direction 
    height, width = frame.shape[:2] 
    # print("the height and width is ; ", height, width)
    
    # add text 
    cv2.putText(frame,face_count_text, (10,height-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 1)
    
    # display timestamp in top right 
    current_time = datetime.now().strftime("%H:%M:%S")
    time_text = f"Current Timestamp is : {current_time}"
    (time_width,time_height), baseLine = cv2.getTextSize(time_text,cv2.FONT_HERSHEY_SIMPLEX,.5,1)
    cv2.putText(frame, time_text, (width-time_width-10,30), cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,255),1)
    
    # autolog face count with timestamp every 5 seconds
    current_time_1 = datetime.now()
    time_difference = (current_time_1 - last_logged_time).total_seconds()
    if time_difference > log_interval:
        log_face_count(no_of_face_in_frame, current_time_1.strftime("%Y-%m-%d %H:%M:%S"))
        last_logged_time = current_time_1
    
    # display the frame
    cv2.imshow("Face Count : ", frame)
    
    # break condition 
    key = cv2.waitKey(1)
    if key == ord('q'):
        break 
    elif key == ord('s'):
        current_timestamp = datetime.now().strftime("%H-%m-%d %H:%M:%S")
        log_face_count(no_of_face_in_frame,current_timestamp)
        
    
# clean up 
video_capture.release()
cv2.destroyAllWindows()
        