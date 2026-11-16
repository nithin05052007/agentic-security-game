import os
import numpy as np
import pulp
from ultralytics import YOLO

# Configuration
GRID_SIZE = 5
NUM_ZONES = GRID_SIZE * GRID_SIZE
IMG_WIDTH = 640
IMG_HEIGHT = 480

# Threat Weights per class (Crucial for paper novelty)
CLASS_THREAT_WEIGHTS = {
    'human': 1.0,     # High threat (Poacher / Intruder)
    'lion': 0.4,      # Medium priority (Wildlife monitoring)
    'elephant': 0.3,  # Medium priority
    'dog': 0.2,       # Low priority
    'giraffe': 0.2    # Low priority
}

def solve_uncertainty_game(risk_vector, uncertainty_vector):
    """
    Piecewise/Uncertainty-weighted Stackelberg Game Solver.
    Adjusts defender utility bounds based on detection uncertainty.
    """
    prob = pulp.LpProblem("Advanced_Patrol_Optimization", pulp.LpMaximize)
    x = [pulp.LpVariable(f"x_{i}", lowBound=0, upBound=1) for i in range(NUM_ZONES)]
    U = pulp.LpVariable("Defender_Utility")

    prob += U
    prob += pulp.lpSum(x) == 1.0

    for i in range(NUM_ZONES):
        # Incorporate uncertainty-adjusted risk impact
        effective_risk = risk_vector[i] * (1.0 - 0.5 * uncertainty_vector[i])
        prob += U <= x[i] * (1.0 - effective_risk) - (1.0 - x[i]) * effective_risk

    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    return np.array([pulp.value(x[i]) for i in range(NUM_ZONES)]).reshape((GRID_SIZE, GRID_SIZE))

def bbox_to_grid_cell(bbox, img_w=640, img_h=480, grid_size=5):
    xmin, ymin, xmax, ymax = bbox
    center_x = (xmin + xmax) / 2.0
    center_y = (ymin + ymax) / 2.0

    col = int(min(grid_size - 1, max(0, (center_x / img_w) * grid_size)))
    row = int(min(grid_size - 1, max(0, (center_y / img_h) * grid_size)))
    return row, col, row * grid_size + col

def run_advanced_pipeline(image_path, model):
    print("=" * 70)
    print(f"PROCESSING: {os.path.basename(image_path)}")
    
    results = model(image_path, conf=0.15, verbose=False)
    
    risk_vector = np.full(NUM_ZONES, 0.05)       # Baseline prior risk
    uncertainty_vector = np.zeros(NUM_ZONES)     # Baseline uncertainty
    
    detections_found = False
    for r in results:
        for box in r.boxes:
            detections_found = True
            cls_name = model.names[int(box.cls[0])]
            conf = float(box.conf[0])
            bbox = box.xyxy[0].tolist()
            
            row, col, zone_idx = bbox_to_grid_cell(bbox, IMG_WIDTH, IMG_HEIGHT, GRID_SIZE)
            
            # 1. Class-weighted threat calculation
            class_weight = CLASS_THREAT_WEIGHTS.get(cls_name, 0.2)
            threat_impact = conf * class_weight
            
            # 2. Uncertainty estimation: (1 - conf)
            uncertainty = 1.0 - conf
            
            risk_vector[zone_idx] = min(1.0, risk_vector[zone_idx] + threat_impact)
            uncertainty_vector[zone_idx] = max(uncertainty_vector[zone_idx], uncertainty)
            
            print(f"  [Detections] Class: {cls_name:<8} | Conf: {conf:.3f} | Grid: ({row},{col}) | Threat Impact: {threat_impact:.3f}")

    if not detections_found:
        print("  [Perception] No targets detected. Uniform baseline deployed.")

    optimal_patrol = solve_uncertainty_game(risk_vector, uncertainty_vector)
    
    print("\nUNCERTAINTY-WEIGHTED PATROL ALLOCATION (5x5 Grid):")
    print(np.round(optimal_patrol, 3))
    print("=" * 70 + "\n")

if __name__ == '__main__':
    model_path = r'runs/detect/yolo26_birdsai/weights/best.pt'
    model = YOLO(model_path)
    valid_dir = r'dataset/valid/images'
    test_imgs = [f for f in os.listdir(valid_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]

    # Test on validation images
    for sample_img in test_imgs[:10]:
        run_advanced_pipeline(os.path.join(valid_dir, sample_img), model)