from ultralytics import YOLO

if __name__ == '__main__':
    # Load pre-trained nano YOLO26 model
    model = YOLO('yolo26n.pt')

    # Train on the extracted BIRDSAI dataset
    results = model.train(
        data='dataset/data.yaml',
        epochs=15,            # 15 epochs for rapid CPU fine-tuning
        imgsz=640,
        batch=8,
        name='yolo26_birdsai'
    )

    print("\n--- Phase 2 Complete! ---")
    print("Model saved to: runs/detect/yolo26_birdsai/weights/best.pt")