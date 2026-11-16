import torch
import ultralytics
import pulp

print("--- Environment Sanity Check ---")
print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Available (GPU): {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU Model: {torch.cuda.get_device_name(0)}")
print(f"Ultralytics Version: {ultralytics.__version__}")
print(f"PuLP Version: {pulp.__version__}")
print("--- Environment check complete! ---")