"""Отслеживает фрукты между кадрами и сохраняет MP4 с рамками и ID."""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from annotations import render_detections
from video_tracking import TrackMemory


FRUIT_CLASSES = {"apple", "banana", "pear", "orange"}


def filter_unconfirmed_tracks(result, confirmed_ids, threshold):
    if result.boxes.id is None:
        return result[:0]

    track_ids = result.boxes.id.int().cpu().tolist()
    scores = result.boxes.conf.cpu().tolist()
    confirmed_ids.update(track_id for track_id, score in zip(track_ids, scores) if score >= threshold)
    return result[[index for index, track_id in enumerate(track_ids) if track_id in confirmed_ids]]


def detections_from_result(result):
    detections = []
    for x1, y1, x2, y2, *track, confidence, class_id in result.boxes.data.cpu().tolist():
        item = {
            "class_name": result.names[int(class_id)],
            "confidence": confidence,
            "bbox_xyxy": (x1, y1, x2, y2),
        }
        if track:
            item["track_id"] = int(track[0])
        detections.append(item)
    return detections


def annotate_video(
    model, source, output, confidence, class_ids, confirm_confidence=None,
    *, on_detections=None,
):
    import cv2
    import numpy as np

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

        memory = TrackMemory(fps)
        frame_count = 0
        frames_with_detections = 0
        track_ids = set()
        confirmed_ids = set()
        while ok:
            result = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=confidence,
                classes=class_ids,
                imgsz=416,
                device="cpu",
                verbose=False,
            )[0]
            if confirm_confidence is not None:
                result = filter_unconfirmed_tracks(result, confirmed_ids, confirm_confidence)
            detections = memory.update(frame, detections_from_result(result), frame_count)
            if detections:
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                annotated = render_detections(image, detections)
                writer.write(cv2.cvtColor(np.asarray(annotated), cv2.COLOR_RGB2BGR))
            else:
                writer.write(frame)
            if on_detections is not None:
                on_detections(detections)
            frame_count += 1
            frames_with_detections += bool(detections)
            track_ids.update(item["track_id"] for item in detections if "track_id" in item)
            ok, frame = capture.read()
        return frame_count, frames_with_detections, len(track_ids), fps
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
    parser.add_argument(
        "--confirm-conf",
        type=float,
        help="Минимальная уверенность для первого показа трека",
    )
    args = parser.parse_args()

    if not args.video.is_file():
        parser.error(f"Видео не найдено: {args.video}")
    if not args.weights.is_file() or args.weights.suffix.lower() != ".pt":
        parser.error(f"Нужен существующий файл весов .pt: {args.weights}")
    if args.output.suffix.lower() != ".mp4" or args.output.resolve() == args.video.resolve():
        parser.error("Укажи отдельный выходной файл с расширением .mp4")
    if not 0 < args.conf <= 1:
        parser.error("Порог должен быть больше 0 и не больше 1")
    if args.confirm_conf is not None and not args.conf <= args.confirm_conf <= 1:
        parser.error("--confirm-conf должен быть не ниже --conf и не больше 1")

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
            frame_count, detected, tracks, _ = annotate_video(
                model, args.video, rendered, args.conf, class_ids, args.confirm_conf
            )
            rendered.replace(args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(
        f"Обработано кадров: {frame_count}. Кадров с детекциями: {detected}. "
        f"ID треков за ролик: {tracks}. Видео: {args.output}"
    )


if __name__ == "__main__":
    main()
