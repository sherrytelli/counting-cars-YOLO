import cv2 as cv
from ultralytics import YOLO

#variables
model = YOLO("yolo11s.pt")
cars_crossed = list()
annotated_frames = list()
count = 0

#defining class id to use
CLASS_ID = 2 #cars

#defining line constants
LINE_COORDS = [(0, 900), (1000, 900)]
LINE_COLOR = (0, 0, 255)
LINE_THICKNESS = 5

#defining video paths
VIDEO_PATH = "traffic.mp4"
OUTPUT_VIDEO = "counting cars.mp4"

#capturing video and error checking
cap = cv.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("failed to open video")
    exit(0)

#defining video constants
VIDEO_FPS = int(cap.get(cv.CAP_PROP_FPS))
VIDEO_WIDTH = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
VIDEO_HEIGHT = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))

#defining constants for boundingboxes
BOX_COLOR = (255, 255, 255)
BOX_THICKNESS = 5

#defining constants for text
TEXT_COLOR = (255, 0, 0)
TEXT_FONTFACE = cv.FONT_HERSHEY_PLAIN
TEXT_SCALE = 4
TEXT_THICKNESS = 4

#defining count label text box thickness
TEXT_BOX_THICKNESS = -1

#defining count text constants
COUNT_TEXT_SCALE = 7
COUNT_TEXT_THICKNESS = 5

#defining constants for detection centers
CIRCLE_RADIUS = 10
CIRCLE_COLOR = (0, 255, 0)
CIRCLE_THICKNESS = -1

#defining count box coordinates
COUNT_BOX = [0, 0, 100] #[x1, y1, y2]

#defining add_label function
def add_label(frame, label, x1, y1):
    #adding text box
    (w, h), _ = cv.getTextSize(label, TEXT_FONTFACE, TEXT_SCALE, TEXT_THICKNESS)
    frame = cv.rectangle(frame, (int(x1), int(y1-60)), (int(x1+w), int(y1)), BOX_COLOR, TEXT_BOX_THICKNESS)
    
    #adding text
    frame = cv.putText(frame, label, (int(x1),int(y1-5)), TEXT_FONTFACE, TEXT_SCALE, TEXT_COLOR, TEXT_THICKNESS)
    
    #returning frame
    return frame

#defining add_count_label
def add_count_label(frame, label):
    #adding text box
    (w, h), _ = cv.getTextSize(label, TEXT_FONTFACE, COUNT_TEXT_SCALE, COUNT_TEXT_THICKNESS)
    frame = cv.rectangle(frame, (COUNT_BOX[0], COUNT_BOX[1]), (COUNT_BOX[0]+w, COUNT_BOX[2]), BOX_COLOR, TEXT_BOX_THICKNESS)
    
    #adding text
    frame = cv.putText(frame, label, (COUNT_BOX[0], COUNT_BOX[1]+90), TEXT_FONTFACE, COUNT_TEXT_SCALE, TEXT_COLOR, COUNT_TEXT_THICKNESS)
    
    #returning frame
    return frame
    
#loop to read frames
while True:
    #reading frames
    ret, frame = cap.read()
    
    #breaking loop if no frame is read
    if frame is None:
        break
    
    #getting information from model
    detections = model.track(frame, persist=True, classes=CLASS_ID, conf=0.3, tracker="bytetrack.yaml")[0].boxes
    
    #adding line to frame
    frame = cv.line(frame, LINE_COORDS[0], LINE_COORDS[1], LINE_COLOR, LINE_THICKNESS)
    
    #loop to do computation on detections
    for detection in detections:
        #extracting top-left, bottom-right coordinates of detection
        x1, y1, x2, y2 = detection.xyxy[0].tolist()
        
        #calculating midpoint of detection 
        midx, midy = int((x1 + x2)/2), int((y1 + y2)/2)
        
        #performing computation on detection if confidence >= 0.3
        if(detection.conf > 0.3):
            #plotting bounding-box of detection on frame
            frame = cv.rectangle(frame, (int(x1),int(y1)), (int(x2),int(y2)), BOX_COLOR, BOX_THICKNESS)
            
            #plotting label on frame
            frame = add_label(frame, f"{int(detection.id[0])} {model.names[CLASS_ID]}", x1, y1)
            
            #plotting vehicle center
            frame = cv.circle(frame, (midx, midy), CIRCLE_RADIUS, CIRCLE_COLOR, CIRCLE_THICKNESS)
            
            #condition to increment counter
            if midy >= LINE_COORDS[1][1] and midx <= LINE_COORDS[1][0] and detection.id[0] not in cars_crossed:
                count += 1
                cars_crossed.append(detection.id[0]) #keeping track of cars already crossed
    
    #adding the count label in the frame
    frame = add_count_label(frame, f"COUNT: {count}")
    
    #converting RGB format to BGR format
    if frame.shape[2] == 3:
        frame = cv.cvtColor(frame, cv.COLOR_RGB2BGR)
        
    #adding annotated frame to list
    annotated_frames.append(frame)
    
#creating video fourcc object
fourcc = cv.VideoWriter_fourcc(*"mp4v")
#creating video writer object
out = cv.VideoWriter(OUTPUT_VIDEO, fourcc, VIDEO_FPS, (VIDEO_WIDTH, VIDEO_HEIGHT))

#looping over annotated frames to save them
for frame in annotated_frames:
    out.write(frame)
    
#releasing capture object            
cap.release()

#releasing writer object
out.release()

print("------------")
print("video processing complete")
print("------------")