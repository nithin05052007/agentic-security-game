import os
import numpy as np
import pulp
from ultralytics import YOLO

GRID_SIZE = 5
NUM_ZONES = GRID_SIZE * GRID_SIZE
GAMMA = 0.85  # Temporal decay parameter

def solve_game(risk_vector):
    prob = pulp.LpProblem("Temporal_Patrol", pulp.LpMaximize)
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
    cx, cy = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0
    col = int(min(grid_size - 1, max(0, (cx / img_w) * grid_size)))
    row = int(min(grid_size - 1, max(0, (cy / img_h) * grid_size)))
    return row * grid_size + col

def run_temporal_simulation():
    model = YOLO(r'runs/detect/yolo26_birdsai/weights/best.pt')
    valid_dir = r'dataset/valid/images'
    test_imgs = [f for f in os.listdir(valid_dir) if f.endswith(('.jpg', '.png', '.jpeg'))][:8]

    persistent_risk = np.full(NUM_ZONES, 0.05)

    print("======================================================================")
    print("STARTING REAL-TIME TEMPORAL SIMULATION (8 DRONE TIME-STEPS)")
    print("======================================================================\n")

    for t, img_name in enumerate(test_imgs):
        img_path = os.path.join(valid_dir, img_name)
        results = model(img_path, conf=0.15, verbose=False)
        
        # Apply temporal decay to previous belief state
        persistent_risk *= GAMMA
        
        new_detections = 0
        for r in results:
            for box in r.boxes:
                new_detections += 1
                conf = float(box.conf[0])
                bbox = box.xyxy[0].tolist()
                zone_idx = bbox_to_grid_cell(bbox)
                persistent_risk[zone_idx] = min(1.0, persistent_risk[zone_idx] + conf)

        patrol_matrix = solve_game(persistent_risk)
        
        print(f"[TIME STEP t={t+1}] Image: {img_name[:25]}... | Detections: {new_detections}")
        print(f"Max Persistent Risk: {np.max(persistent_risk):.3f}")
        print("Updated Ranger Allocation Matrix:")
        print(np.round(patrol_matrix, 3))
        print("-" * 70)

if __name__ == '__main__':
    run_temporal_simulation()