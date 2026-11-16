from ultralytics import YOLO
import numpy as np

weights = 'results/expanded_detector_training/20261026T151054050625Z/fit/weights/best.pt'
model = YOLO(weights)
data_yaml = 'results/expanded_detector_training/20261026T151054050625Z/dataset/data.yaml'

print("Running validation at operational threshold conf=0.25...")
res = model.val(data=data_yaml, split='val', imgsz=960, batch=16, device='cpu', plots=True, conf=0.25)
matrix = res.confusion_matrix.matrix
names = list(model.names.values()) + ['background']

print("\n=== CONFUSION MATRIX AT CONF=0.25 (True Rows vs Pred Columns) ===")
diag_title = "True \\ Pred"
header = f"{diag_title:<14}" + "".join([f"{n:<12}" for n in names])
print(header)
print("-" * len(header))
for i, row in enumerate(matrix):
    row_str = f"{names[i]:<14}" + "".join([f"{int(val):<12}" for val in row])
    print(row_str)

# Calculate precision and recall per class
print("\n=== CLASSIFICATION METRICS PER CLASS ===")
for i in range(len(names) - 1):
    tp = matrix[i, i]
    fn = sum(matrix[i, j] for j in range(len(names)) if j != i)
    fp = sum(matrix[j, i] for j in range(len(names)) if j != i)
    p = tp / (tp + fp) if (tp + fp) > 0 else 0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
    print(f"{names[i]:<12}: TP={int(tp):<4} FP={int(fp):<4} FN={int(fn):<4} | Precision={p*100:.1f}% Recall={r*100:.1f}% F1={f1*100:.1f}%")
