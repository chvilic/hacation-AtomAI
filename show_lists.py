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


def list_scenes():
    with closing(open_database()) as connection:
        return connection.execute("""
            SELECT id, created_at, source_type, source_name, video_time_ms
            FROM scenes
            ORDER BY id DESC
        """).fetchall()


def get_scene(scene_id):
    with closing(open_database()) as connection:
        row = connection.execute(
            "SELECT * FROM scenes WHERE id = ?",
            (scene_id,),
        ).fetchone()

    if row is None:
        return None

    scene = dict(row)
    scene["detections"] = json.loads(scene.pop("detections_json"))
    return scene


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("id", type=int, nargs="?", help="Номер записи")
    args = parser.parse_args()

    if args.id is None:
        scenes = list_scenes()
        if not scenes:
            print("Сохранённых сцен пока нет.")

        for scene in scenes:
            print(
                f"№{scene['id']} | {scene['created_at']} | "
                f"{scene['source_type']} | {scene['source_name']}"
            )
    else:
        scene = get_scene(args.id)
        if scene is None:
            print(f"Запись №{args.id} не найдена.")
        else:
            image_bytes = scene.pop("image_bytes")
            suffix = ".png" if image_bytes.startswith(b"\x89PNG\r\n\x1a\n") else ".jpg"
            preview_path = DATABASE_PATH.parent / f"preview_{scene['id']}{suffix}"
            preview_path.write_bytes(image_bytes)

            print(json.dumps(scene, ensure_ascii=False, indent=2))
            print(f"Изображение для просмотра: {preview_path}")