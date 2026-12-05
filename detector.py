from PIL import ImageStat
from ultralytics import YOLO

FRUIT_CLASSES = ("apple", "banana", "pear", "orange")
DARK_PHOTO_THRESHOLD = 68
BRIGHTENING_GAMMA = 0.67
NEAR_DUPLICATE_IOU = 0.95
BRIGHTENING_LUT = [round(255 * (value / 255) ** BRIGHTENING_GAMMA) for value in range(256)] * 3


def bbox_iou(first, second):
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0, right - left) * max(0, bottom - top)

    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0


def remove_near_duplicates(detections):
    kept = []
    for detection in sorted(detections, key=lambda item: item["confidence"], reverse=True):
        box = detection["bbox_xyxy"]
        if all(bbox_iou(box, item["bbox_xyxy"]) < NEAR_DUPLICATE_IOU for item in kept):
            kept.append(detection)
    return kept


class FruitDetector:
    def __init__(self, weights):
        self.model = YOLO(weights)

    def detect_photo(self, image, confidence=0.25, class_names=FRUIT_CLASSES):
        if image.mode != "RGB":
            image = image.convert("RGB")
        if ImageStat.Stat(image.convert("L")).mean[0] < DARK_PHOTO_THRESHOLD:
            image = image.point(BRIGHTENING_LUT)

        return remove_near_duplicates(self.detect(image, confidence=confidence, class_names=class_names))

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
