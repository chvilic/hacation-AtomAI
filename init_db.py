import sqlite3

from save_scene import DATABASE_PATH


def init_database():
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH)

    try:
        connection.execute("""
        CREATE TABLE IF NOT EXISTS scenes (
                id INTEGER PRIMARY KEY,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                source_type TEXT NOT NULL CHECK (source_type IN ('photo', 'video')),
                source_name TEXT NOT NULL,
                video_time_ms INTEGER,
                image_bytes BLOB NOT NULL,
                detections_json TEXT NOT NULL
            )
        """)
        connection.commit()
    finally:
        connection.close()


if __name__ == "__main__":
    init_database()
    print(f"База готова {DATABASE_PATH}")
