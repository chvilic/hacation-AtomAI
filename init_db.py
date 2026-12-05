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
        connection.execute("""
            CREATE TABLE IF NOT EXISTS scene_videos (
                scene_id INTEGER PRIMARY KEY REFERENCES scenes(id) ON DELETE CASCADE,
                video_bytes BLOB NOT NULL,
                summary_json TEXT NOT NULL
            )
        """)
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY,
                username TEXT UNIQUE NOT NULL,
                password_salt BLOB NOT NULL,
                password_hash BLOB NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash BLOB PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                expires_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS scene_owners (
                scene_id INTEGER PRIMARY KEY REFERENCES scenes(id) ON DELETE CASCADE,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE RESTRICT
            );
            CREATE INDEX IF NOT EXISTS scene_owners_user_index ON scene_owners (user_id, scene_id);
        """)
        connection.commit()
    finally:
        connection.close()


if __name__ == "__main__":
    init_database()
    print(f"База готова {DATABASE_PATH}")
