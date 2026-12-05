"""Обнаруживает фрукты на кадрах видео и сохраняет MP4 с рамками."""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory


FRUIT_CLASSES = {"apple", "banana", "pear", "orange"}


def annotate_video(model, source, output, confidence, class_ids):
    import cv2

    capture = cv2.VideoCapture(str(source))
    writer = None
    try:
        if not capture.isOpened():
            raise ValueError(f"Не удалось открыть видео {source}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Не удалось определить частоту кадров видео {source}")
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"В видео {source} нет читаемых кадров")

        height, width = frame.shape[:2]
        writer = cv2.VideoWriter(
            str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        if not writer.isOpened():
            raise ValueError(f"Не удалось начать запись MP4 в {output}")

        frame_count = 0
        frames_with_detections = 0
        while ok:
            result = model.predict(
                frame,
                conf=confidence,
                classes=class_ids,
                imgsz=416,
                device="cpu",
                verbose=False,
            )[0]
            writer.write(result.plot())
            frame_count += 1
            frames_with_detections += bool(len(result.boxes))
            ok, frame = capture.read()
        return frame_count, frames_with_detections
    finally:
        if writer is not None:
            writer.release()
        capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Исходное видео")
    parser.add_argument("--weights", type=Path, required=True, help="Локальный файл весов YOLO (.pt)")
    parser.add_argument("--output", type=Path, required=True, help="Выходной MP4 без звука")
    parser.add_argument("--conf", type=float, default=0.25, help="Порог уверенности от 0 до 1")
    args = parser.parse_args()

    if not args.video.is_file():
        parser.error(f"Видео не найдено: {args.video}")
    if not args.weights.is_file() or args.weights.suffix.lower() != ".pt":
        parser.error(f"Нужен существующий файл весов .pt: {args.weights}")
    if args.output.suffix.lower() != ".mp4" or args.output.resolve() == args.video.resolve():
        parser.error("Укажи отдельный выходной файл с расширением .mp4")
    if not 0 < args.conf <= 1:
        parser.error("Порог должен быть больше 0 и не больше 1")

    from ultralytics import YOLO

    model = YOLO(str(args.weights), task="detect")
    class_ids = [class_id for class_id, name in model.names.items() if name in FRUIT_CLASSES]
    missing_classes = FRUIT_CLASSES - set(model.names.values())
    if missing_classes:
        parser.error(f"В весах нет следующих классов: {', '.join(sorted(missing_classes))}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with TemporaryDirectory(dir=args.output.parent) as temporary:
            rendered = Path(temporary) / "annotated.mp4"
            frame_count, detected = annotate_video(model, args.video, rendered, args.conf, class_ids)
            rendered.replace(args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Обработано кадров: {frame_count}. Кадров с детекциями: {detected}. Видео: {args.output}")


if __name__ == "__main__":
    main()
