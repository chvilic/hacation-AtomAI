import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path


DATABASE_PATH = Path(__file__).resolve().parent / "data" / "app" / "scenes.sqlite3"

detections =[]


def open_writable_database():
    if not DATABASE_PATH.is_file():
        raise FileNotFoundError("Сначала запусти python init_db.py")
    connection = sqlite3.connect(DATABASE_PATH)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def insert_scene(connection, owner_id, image_bytes, source_type, source_name, detections, video_time_ms=None):
    cursor = connection.execute(
        """
        INSERT INTO scenes (
            source_type, source_name, video_time_ms, image_bytes, detections_json
        )
        VALUES (?, ?, ?, ?, ?)
        """,
        (source_type, source_name, video_time_ms, image_bytes, json.dumps(detections, ensure_ascii=False)),
    )
    scene_id = cursor.lastrowid
    connection.execute("INSERT INTO scene_owners (scene_id, user_id) VALUES (?, ?)", (scene_id, owner_id))
    return scene_id


def save_scene(image_bytes, source_type, source_name, detections, video_time_ms=None, *, owner_id):
    with closing(open_writable_database()) as connection, connection:
        return insert_scene(connection, owner_id, image_bytes, source_type, source_name, detections, video_time_ms)


def save_video(source_name, video_bytes, summary, *, owner_id):
    if not video_bytes:
        raise ValueError("Видео пустое.")
    with closing(open_writable_database()) as connection, connection:
        scene_id = insert_scene(connection, owner_id, b"", "video", source_name, [])
        connection.execute(
            "INSERT INTO scene_videos (scene_id, video_bytes, summary_json) VALUES (?, ?, ?)",
            (scene_id, video_bytes, json.dumps(summary, ensure_ascii=False)),
        )
        return scene_id


if __name__ == "__main__":
    from accounts import find_user
    from init_db import init_database

    parser = argparse.ArgumentParser()
    parser.add_argument("photo", type=Path, help="Путь к фотографии JPEG или PNG")
    parser.add_argument("--user", required=True, help="Логин владельца записи")
    args = parser.parse_args()
    init_database()
    user = find_user(args.user)
    if user is None:
        parser.error("Аккаунт не найден.")

    scene_id = save_scene(
        image_bytes=args.photo.read_bytes(),
        source_type="photo",
        source_name=args.photo.name,
        detections=detections,
        owner_id=user.id,
    )

    print(f"Сцена сохранена. Номер записи: {scene_id}")
