import argparse
import json
import sqlite3
from pathlib import Path


DATABASE_PATH = Path(__file__).resolve().parent / "data" / "app" / "scenes.sqlite3"

detections =[]


def save_scene(image_bytes, source_type, source_name, detections, video_time_ms=None):
    if not DATABASE_PATH.is_file():
        raise FileNotFoundError("Сначала запусти python init_db.py")

    connection = sqlite3.connect(DATABASE_PATH)

    try:
        cursor = connection.execute(
            """
            INSERT INTO scenes (
                source_type, source_name, video_time_ms, image_bytes, detections_json
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                source_type,
                source_name,
                video_time_ms,
                image_bytes,
                json.dumps(detections, ensure_ascii=False),
            ),
        )
        connection.commit()
        return cursor.lastrowid
    finally:
        connection.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("photo", type=Path, help="Путь к фотографии JPEG или PNG")
    args = parser.parse_args()

    scene_id = save_scene(
        image_bytes=args.photo.read_bytes(),
        source_type="photo",
        source_name=args.photo.name,
        detections=detections,
    )

    print(f"Сцена сохранена. Номер записи: {scene_id}")
