import argparse
import json
import sqlite3
from contextlib import closing

from save_scene import DATABASE_PATH


def open_database():
    connection = sqlite3.connect(
        DATABASE_PATH.as_uri() + "?mode=ro",
        uri=True,
    )
    connection.row_factory = sqlite3.Row
    return connection


def list_scenes(owner_id):
    with closing(open_database()) as connection:
        return connection.execute("""
            SELECT s.id, s.created_at, s.source_type, s.source_name, s.video_time_ms,
                   v.scene_id IS NOT NULL AS is_full_video
            FROM scenes AS s
            JOIN scene_owners AS ownership ON ownership.scene_id = s.id
            LEFT JOIN scene_videos AS v ON v.scene_id = s.id
            WHERE ownership.user_id = ?
            ORDER BY s.id DESC
        """, (owner_id,)).fetchall()


def get_scene(scene_id, owner_id, *, include_media=True):
    media = "s.image_bytes, v.video_bytes," if include_media else ""
    with closing(open_database()) as connection:
        row = connection.execute(
            f"""
            SELECT s.id, s.created_at, s.source_type, s.source_name, s.video_time_ms,
                   s.detections_json, {media} v.summary_json,
                   v.scene_id IS NOT NULL AS is_full_video
            FROM scenes AS s
            JOIN scene_owners AS ownership ON ownership.scene_id = s.id
            LEFT JOIN scene_videos AS v ON v.scene_id = s.id
            WHERE s.id = ? AND ownership.user_id = ?
            """,
            (scene_id, owner_id),
        ).fetchone()

    if row is None:
        return None

    scene = dict(row)
    scene["detections"] = json.loads(scene.pop("detections_json"))
    summary = scene.pop("summary_json")
    if scene["is_full_video"]:
        scene["video_summary"] = json.loads(summary)
    elif include_media:
        scene.pop("video_bytes")
    return scene


if __name__ == "__main__":
    from accounts import find_user
    from init_db import init_database

    parser = argparse.ArgumentParser()
    parser.add_argument("id", type=int, nargs="?", help="Номер записи")
    parser.add_argument("--user", required=True, help="Логин владельца истории")
    args = parser.parse_args()
    init_database()
    user = find_user(args.user)
    if user is None:
        parser.error("Аккаунт не найден.")

    if args.id is None:
        scenes = list_scenes(user.id)
        if not scenes:
            print("Сохранённых сцен пока нет.")

        for scene in scenes:
            kind = "Видео" if scene["is_full_video"] else ("Кадр" if scene["source_type"] == "video" else "Фото")
            print(
                f"№{scene['id']} | {scene['created_at']} | "
                f"{kind} | {scene['source_name']}"
            )
    else:
        scene = get_scene(args.id, user.id)
        if scene is None:
            print(f"Запись №{args.id} не найдена.")
        elif "video_bytes" in scene:
            scene.pop("image_bytes")
            video_path = DATABASE_PATH.parent / f"video_{scene['id']}.mp4"
            video_path.write_bytes(scene.pop("video_bytes"))
            print(json.dumps(scene, ensure_ascii=False, indent=2))
            print(f"Сохранённое видео: {video_path}")
        else:
            image_bytes = scene.pop("image_bytes")
            suffix = ".png" if image_bytes.startswith(b"\x89PNG\r\n\x1a\n") else ".jpg"
            preview_path = DATABASE_PATH.parent / f"preview_{scene['id']}{suffix}"
            preview_path.write_bytes(image_bytes)

            print(json.dumps(scene, ensure_ascii=False, indent=2))
            print(f"Изображение для просмотра: {preview_path}")