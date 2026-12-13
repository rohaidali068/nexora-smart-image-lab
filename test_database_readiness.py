"""SQLite history and storage-safety regression tests for Phase 6.4."""

import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import config
import database


class DatabaseReadinessTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.db_path = root / "nexora_test.db"
        self.upload_dir = root / "uploads"
        self.output_dir = root / "outputs"
        self.upload_dir.mkdir()
        self.output_dir.mkdir()
        self.patches = [
            patch.object(config, "DB_PATH", self.db_path),
            patch.object(config, "UPLOAD_DIR", self.upload_dir),
            patch.object(config, "OUTPUT_DIR", self.output_dir),
        ]
        for item in self.patches:
            item.start()
        database.init_db()

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temp_dir.cleanup()

    def test_connection_context_closes_database_handle(self):
        conn = database.get_connection()
        with conn:
            self.assertEqual(conn.execute("SELECT 1").fetchone()[0], 1)

        with self.assertRaises(sqlite3.ProgrammingError):
            conn.execute("SELECT 1")

    def test_health_check_reports_valid_schema_and_integrity(self):
        health = database.health_check()
        self.assertTrue(health["ok"])
        self.assertEqual(health["integrity"], "ok")
        self.assertEqual(health["missing_tables"], [])

    def test_history_fails_closed_without_owner(self):
        self.assertEqual(database.get_history(), [])

    def test_delete_fails_closed_without_owner(self):
        original = self.upload_dir / "unscoped_original.jpg"
        enhanced = self.output_dir / "unscoped_result.jpg"
        original.write_bytes(b"original")
        enhanced.write_bytes(b"enhanced")
        record_id = database.add_record(
            "unscoped.jpg", "HD Enhancement", 1,
            str(original), str(enhanced), owner="owner-a",
        )

        self.assertFalse(database.delete_record(record_id))
        self.assertTrue(original.exists())
        self.assertTrue(enhanced.exists())
        self.assertEqual(len(database.get_history(owner="owner-a")), 1)

    def test_history_is_scoped_to_requested_owner(self):
        original = self.upload_dir / "one.jpg"
        enhanced = self.output_dir / "one.jpg"
        original.write_bytes(b"original")
        enhanced.write_bytes(b"enhanced")
        database.add_record(
            "one.jpg", "Professional Enhancement", 2,
            str(original), str(enhanced), owner="person-a",
            output_width=800, output_height=600,
        )
        self.assertEqual(len(database.get_history(owner="person-a")), 1)
        self.assertEqual(len(database.get_history(owner="person-b")), 0)

    def test_expired_history_removes_managed_files_and_record(self):
        original = self.upload_dir / "expired_original.jpg"
        enhanced = self.output_dir / "expired_result.jpg"
        original.write_bytes(b"original")
        enhanced.write_bytes(b"enhanced")
        record_id = database.add_record(
            "expired.jpg", "HD Enhancement", 1,
            str(original), str(enhanced), owner="person-a",
        )
        expired = (datetime.now() - timedelta(hours=1)).isoformat(timespec="seconds")
        with database.get_connection() as conn:
            conn.execute(
                "UPDATE history SET expires_at = ? WHERE id = ?",
                (expired, record_id),
            )

        self.assertEqual(database.cleanup_expired(), 1)
        self.assertFalse(original.exists())
        self.assertFalse(enhanced.exists())
        self.assertEqual(database.get_history(owner="person-a"), [])

    def test_cleanup_refuses_to_delete_files_outside_managed_directories(self):
        outside = Path(self.temp_dir.name) / "do_not_delete.txt"
        outside.write_text("keep me", encoding="utf-8")

        database._delete_files(str(outside))

        self.assertTrue(outside.exists())
        self.assertEqual(outside.read_text(encoding="utf-8"), "keep me")

    def test_delete_record_removes_owned_history_and_managed_images(self):
        original = self.upload_dir / "owned_original.jpg"
        enhanced = self.output_dir / "owned_result.jpg"
        original.write_bytes(b"original")
        enhanced.write_bytes(b"enhanced")
        record_id = database.add_record(
            "owned.jpg", "HD Enhancement", 1,
            str(original), str(enhanced), owner="owner-a",
        )

        self.assertTrue(database.delete_record(record_id, owner="owner-a"))
        self.assertFalse(original.exists())
        self.assertFalse(enhanced.exists())
        self.assertEqual(database.get_history(owner="owner-a"), [])

    def test_delete_record_checks_owner_before_removing_files(self):
        original = self.upload_dir / "private_original.jpg"
        enhanced = self.output_dir / "private_result.jpg"
        original.write_bytes(b"original")
        enhanced.write_bytes(b"enhanced")
        record_id = database.add_record(
            "private.jpg", "HD Enhancement", 1,
            str(original), str(enhanced), owner="owner-a",
        )

        database.delete_record(record_id, owner="owner-b")

        self.assertTrue(original.exists())
        self.assertTrue(enhanced.exists())
        self.assertEqual(len(database.get_history(owner="owner-a")), 1)


if __name__ == "__main__":
    unittest.main()
