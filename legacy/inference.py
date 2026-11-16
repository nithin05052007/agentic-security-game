import os
from ultralytics import YOLO

model_path = r'runs/detect/yolo26_birdsai/weights/best.pt'
if not os.path.exists(model_path):
    print(f"Error: Trained weights not found at {model_path}.")
    exit()

model = YOLO(model_path)
valid_dir = r'dataset/valid/images'
test_imgs = [f for f in os.listdir(valid_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]

print(f"Scanning validation images for detections...\n")

found_detections = False
for img_name in test_imgs[:30]:  # Scan up to 30 frames
    sample_path = os.path.join(valid_dir, img_name)
    results = model(sample_path, conf=0.15, verbose=False)
    
    for r in results:
        if len(r.boxes) > 0:
            found_detections = True
            print(f"Image: {img_name}")
            for box in r.boxes:
                cls_name = model.names[int(box.cls[0])]
                conf = float(box.conf[0])
                bbox = [round(c, 1) for c in box.xyxy[0].tolist()]
                print(f"  -> Class: {cls_name:<10} | Confidence: {conf:.4f} | BBox: {bbox}")
            print("-" * 60)

if not found_detections:
    print("No detections found in the first 30 validation frames.")