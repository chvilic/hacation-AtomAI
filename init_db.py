import sqlite3
from pathlib import Path

database_path = Path(__file__).resolve().parent / "data" / "app" / "scenes.sqlite3"
database_path.parent.mkdir(parents=True, exist_ok=True)

connection = sqlite3.connect(database_path)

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

print(f"База готова {database_path}")