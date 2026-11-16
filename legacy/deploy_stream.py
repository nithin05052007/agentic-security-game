import cv2
import numpy as np
from ultralytics import YOLO
from advanced_game_solver import solve_stackelberg_lp  # Your LP solver script

# Initialize YOLO26 vision model on CUDA GPU
model = YOLO('models/yolo26_thermal.pt')
RTSP_URL = "rtsp://192.168.1.100:554/live/thermal"  # Thermal drone stream URL

grid_risk = np.zeros((5, 5))
gamma = 0.85
class_weights = {0: 1.0, 1: 0.4, 2: 0.3}  # human, lion, elephant

cap = cv2.VideoCapture(RTSP_URL)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        continue

    # 1. Run Object Detection
    results = model.predict(frame, conf=0.25, verbose=False)[0]
    
    # 2. Decay previous risk matrix
    grid_risk *= gamma

    # 3. Process Detections
    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        
        # Bounding box center -> Normalized 5x5 Grid index
        x_c, y_c, w, h = box.xywhn[0].tolist()
        grid_x = min(int(x_c * 5), 4)
        grid_y = min(int(y_c * 5), 4)
        
        w_cls = class_weights.get(cls_id, 0.2)
        grid_risk[grid_y, grid_x] = min(1.0, grid_risk[grid_y, grid_x] + conf * w_cls)

    # 4. Solve Stackelberg Game for updated patrol strategy
    patrol_allocation, defender_utility = solve_stackelberg_lp(grid_risk)
    
    # Send patrol_allocation array to field dispatch dashboard...