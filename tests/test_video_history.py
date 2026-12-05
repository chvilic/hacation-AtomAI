import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from starlette.testclient import TestClient

import account_web
import accounts
import init_db
import save_scene
import show_lists
from serve_local import create_app


class VideoHistoryTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.database = Path(directory) / "scenes.sqlite3"
        for module in (account_web, init_db, save_scene, show_lists):
            self.enterContext(patch.object(module, "DATABASE_PATH", self.database))

    def test_new_schema_keeps_legacy_rows_private_until_assigned(self):
        init_db.init_database()
        with closing(sqlite3.connect(self.database)) as connection, connection:
            connection.execute("INSERT INTO scenes (source_type, source_name, image_bytes, detections_json) "
                               "VALUES ('photo', 'before.jpg', ?, '[]')", (b"photo",))
        init_db.init_database()

        owner = accounts.register_user("owner", "owner-test-password")
        other = accounts.register_user("other", "other-test-password")
        self.assertEqual(show_lists.list_scenes(owner.id), [])
        self.assertEqual(show_lists.list_scenes(other.id), [])
        self.assertIsNone(show_lists.get_scene(1, owner.id))
        self.assertEqual(accounts.claim_legacy_history(owner.id), 1)
        self.assertEqual(accounts.claim_legacy_history(other.id), 0)
        self.assertEqual(show_lists.get_scene(1, owner.id)["image_bytes"], b"photo")
        self.assertIsNone(show_lists.get_scene(1, other.id))

    def test_failed_video_insert_rolls_back_scene_and_owner(self):
        init_db.init_database()
        owner = accounts.register_user("owner", "owner-test-password")
        with closing(sqlite3.connect(self.database)) as connection, connection:
            connection.execute("DROP TABLE scene_videos")
        with self.assertRaises(sqlite3.OperationalError):
            save_scene.save_video("apple.mp4", b"annotated MP4", {}, owner_id=owner.id)
        with closing(sqlite3.connect(self.database)) as connection:
            self.assertEqual(connection.execute("SELECT count(*) FROM scenes").fetchone()[0], 0)
            self.assertEqual(connection.execute("SELECT count(*) FROM scene_owners").fetchone()[0], 0)

    def test_accounts_cannot_read_each_others_history_or_direct_links(self):
        origin = "https://testserver"
        form_headers = {"Origin": origin}
        with TestClient(create_app(), base_url=origin, follow_redirects=False) as client:
            self.assertEqual(client.get("/").headers["location"], "/account")
            self.assertEqual(client.get("/account").status_code, 200)
            self.assertEqual(client.post("/account", headers={"Origin": "https://unrelated.example"},
                                         data={"action": "register", "username": "owner", "password": "owner-test-password"}).status_code, 403)
            login = client.post("/account", headers=form_headers,
                                data={"action": "register", "username": "owner", "password": "owner-test-password"})
            self.assertEqual(login.status_code, 303)
            self.assertIn("HttpOnly", login.headers["set-cookie"])
            self.assertIn("Secure", login.headers["set-cookie"])
            first_token = client.cookies.get(accounts.SESSION_COOKIE)
            owner = accounts.session_user(first_token)
            self.assertEqual(client.get("/").status_code, 200)

            photo = save_scene.save_scene(b"photo", "photo", "apple.jpg", [], owner_id=owner.id)
            frame = save_scene.save_scene(b"frame", "video", "clip.mp4", [], 0, owner_id=owner.id)
            summary = {"class_counts": {"apple": 2}, "browser_playback": True}
            video = save_scene.save_video("clip.mp4", b"annotated MP4", summary, owner_id=owner.id)
            self.assertEqual([entry["id"] for entry in show_lists.list_scenes(owner.id)], [video, frame, photo])
            self.assertEqual(show_lists.get_scene(frame, owner.id)["video_time_ms"], 0)
            self.assertEqual(client.get(f"/account/history/{video}/record").json()["video_summary"], summary)
            owner_video = client.get(f"/account/history/{video}/video", headers={"Range": "bytes=0-3"})
            self.assertEqual((owner_video.status_code, owner_video.content), (206, b"anno"))
            self.assertEqual(client.get(f"/account/history/{video}/download").content, b"annotated MP4")

            client.cookies.clear()
            self.assertEqual(client.get(f"/account/history/{video}/video").status_code, 401)
            other_login = client.post("/account", headers=form_headers,
                                      data={"action": "register", "username": "other", "password": "other-test-password"})
            self.assertEqual(other_login.status_code, 303)
            other = accounts.session_user(client.cookies.get(accounts.SESSION_COOKIE))
            self.assertEqual(show_lists.list_scenes(other.id), [])
            self.assertIsNone(show_lists.get_scene(video, other.id))
            for record_id, asset in ((video, "record"), (video, "video"), (video, "download"), (photo, "preview")):
                self.assertEqual(client.get(f"/account/history/{record_id}/{asset}").status_code, 404)

            client.cookies.set(accounts.SESSION_COOKIE, first_token)
            self.assertEqual(client.post("/account/sign-out", headers=form_headers).status_code, 303)
            self.assertIsNone(accounts.session_user(first_token))
            self.assertEqual(client.get(f"/account/history/{video}/video").status_code, 401)
            client.cookies.clear()
            self.assertEqual(client.post("/account", headers=form_headers,
                                         data={"action": "login", "username": "OWNER", "password": "wrong-password"}).status_code, 400)
            self.assertEqual(client.post("/account", headers=form_headers,
                                         data={"action": "login", "username": "OWNER", "password": "owner-test-password"}).status_code, 303)
            self.assertEqual(client.get(f"/account/history/{video}/video").status_code, 200)
