import os
import numpy as np
import pulp
from ultralytics import YOLO

# Grid & Image Dimensions
GRID_SIZE = 5
NUM_ZONES = GRID_SIZE * GRID_SIZE
IMG_WIDTH = 640
IMG_HEIGHT = 480

def solve_stackelberg_game(risk_vector):
    prob = pulp.LpProblem("Patrol_Replanning", pulp.LpMaximize)
    x = [pulp.LpVariable(f"x_{i}", lowBound=0, upBound=1) for i in range(NUM_ZONES)]
    U = pulp.LpVariable("Defender_Utility")

    prob += U
    prob += pulp.lpSum(x) == 1.0

    for i in range(NUM_ZONES):
        prob += U <= x[i] * (1.0 - risk_vector[i]) - (1.0 - x[i]) * risk_vector[i]

    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    return np.array([pulp.value(x[i]) for i in range(NUM_ZONES)]).reshape((GRID_SIZE, GRID_SIZE))

def bbox_to_grid_cell(bbox, img_w=640, img_h=480, grid_size=5):
    xmin, ymin, xmax, ymax = bbox
    center_x = (xmin + xmax) / 2.0
    center_y = (ymin + ymax) / 2.0

    col = int(min(grid_size - 1, max(0, (center_x / img_w) * grid_size)))
    row = int(min(grid_size - 1, max(0, (center_y / img_h) * grid_size)))
    
    zone_index = row * grid_size + col
    return row, col, zone_index

def run_pipeline(image_path, model):
    print("=" * 65)
    print(f"PROCESSING IMAGE: {os.path.basename(image_path)}")
    
    results = model(image_path, conf=0.15, verbose=False)
    risk_vector = np.full(NUM_ZONES, 0.1)
    
    detections_found = False
    for r in results:
        for box in r.boxes:
            detections_found = True
            cls_name = model.names[int(box.cls[0])]
            conf = float(box.conf[0])
            bbox = box.xyxy[0].tolist()
            
            row, col, zone_idx = bbox_to_grid_cell(bbox, IMG_WIDTH, IMG_HEIGHT, GRID_SIZE)
            risk_vector[zone_idx] = min(1.0, risk_vector[zone_idx] + conf)
            print(f"  [Perception] {cls_name:<8} (Conf: {conf:.4f}) -> Grid Cell ({row}, {col}) | Zone Index: {zone_idx}")

    if not detections_found:
        print("  [Perception] No targets detected in frame. Using baseline risk.")

    optimal_patrol = solve_stackelberg_game(risk_vector)
    
    print("\nOPTIMAL RANGER PATROL ALLOCATION MATRIX (5x5 Grid):")
    print(np.round(optimal_patrol, 3))
    print("=" * 65 + "\n")

if __name__ == '__main__':
    model_path = r'runs/detect/yolo26_birdsai/weights/best.pt'
    if not os.path.exists(model_path):
        print("Trained model weights missing.")
        exit()

    model = YOLO(model_path)
    valid_dir = r'dataset/valid/images'
    test_imgs = [f for f in os.listdir(valid_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]

    for sample_img in test_imgs[:3]:
        full_path = os.path.join(valid_dir, sample_img)
        run_pipeline(full_path, model)