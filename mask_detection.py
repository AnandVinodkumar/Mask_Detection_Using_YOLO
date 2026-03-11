import streamlit
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image

streamlit.title("Mask Detection")

model = YOLO('best (3).pt')

choice = streamlit.radio("Choose Input Type",["Upload an Image","Webcam"])

if choice == "Upload an Image":
    
    uploaded_file = streamlit.file_uploader("Upload an image: ",type=["jpg","jpeg","png"])
    
    if uploaded_file is not None:
        
        image = Image.open(uploaded_file)
        img = np.array(image)
        
        img_rgb = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
        
        results = model(img_rgb,conf=0.6)[0]
        
        for box in results.boxes:
            
            x1,y1,x2,y2 = map(int,box.xyxy[0])
            class_id = int(box.cls[0])
            label = results.names[class_id]
            
            cv2.rectangle(img_rgb,(x1,y1),(x2,y2),(255,0,0),3)
            cv2.putText(img_rgb,label,(x1,y1),cv2.FONT_HERSHEY_COMPLEX,3,(0,0,255),2)
        
        streamlit.image(img_rgb,caption="Predicted Image",channels="BGR")
        
        
elif choice == "Webcam":
    
    run = streamlit.checkbox("Start Webcam")
    frame_window = streamlit.image([])
    video = cv2.VideoCapture(0)
    frame_count = 0
    while run:
        suc,img = video.read()
        if img is None:
            continue
        frame_count += 1
        img = cv2.resize(img, (640,480))
        if frame_count % 3 == 0:   # detect every 3rd frame
            results = model(img,conf=0.6)[0]
            for box in results.boxes:
                x1,y1,x2,y2 = map(int,box.xyxy[0])
                class_id = int(box.cls[0])
                label = results.names[class_id]
        
                cv2.rectangle(img,(x1,y1),(x2,y2),(255,0,0),3)
                cv2.putText(img,label,(x1,y1),cv2.FONT_HERSHEY_COMPLEX,1,(0,0,255),2)
        
            frame_window.image(img, channels="BGR")
    video.release()
    cv2.destroyAllWindows()
        
        