from ultralytics import YOLO

FRUIT_CLASSES = ("apple", "banana", "pear", "orange")

class FruitDetector:
    def __init__(self, weights):
        self.model = YOLO(weights)

    def detect(self, image, confidence=0.25, class_names=FRUIT_CLASSES):
        result = self.model.predict(
            source=image,
            conf=confidence,
            imgsz=416,
            device="cpu",
            verbose=False
        )[0]

        detections = []

        for box in result.boxes:
            class_id = int(box.cls.item())
            class_name = result.names[class_id]

            if class_name in class_names:
                detections.append({
                    "class_name": class_name,
                    "confidence": box.conf.item(),
                    "bbox_xyxy": box.xyxy[0].tolist(),
                })
        return detections
