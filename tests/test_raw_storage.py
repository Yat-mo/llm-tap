import json
import os
import sqlite3
import tempfile
import unittest
from datetime import datetime
from unittest.mock import AsyncMock, patch

from raw_storage import (
    RawCallWriter,
    _write_json_sync,
    init_calls_table,
    save_raw_call,
)


def _call_kwargs(call_id, response_body):
    return {
        "call_id": call_id,
        "protocol": "openai-chat",
        "request_path": "/api.example.com/v1/chat/completions",
        "request_body": b'{"model":"test","messages":[]}',
        "request_headers": [],
        "upstream_provider": "api.example.com",
        "upstream_model": "test",
        "client_model_alias": "test",
        "started_at": datetime(2026, 7, 20, 12, 0, 0),
        "upstream_status": 200,
        "response_body": response_body,
    }


class AtomicCaptureTests(unittest.TestCase):
    def test_failed_serialization_does_not_destroy_existing_capture(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "capture.json")
            with open(path, "w", encoding="utf-8") as capture:
                json.dump({"answer": "original"}, capture)

            with patch("raw_storage.json.dump", side_effect=TypeError("not serializable")):
                with self.assertRaises(TypeError):
                    _write_json_sync(path, {"answer": object()})

            with open(path, "r", encoding="utf-8") as capture:
                self.assertEqual(json.load(capture), {"answer": "original"})
            self.assertEqual(os.listdir(temp_dir), ["capture.json"])


class RawCallWriterTests(unittest.IsolatedAsyncioTestCase):
    async def test_health_snapshot_reports_state_and_loss_counters(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = os.path.join(temp_dir, "calls.db")
            writer = RawCallWriter(db_path, max_queue=7, batch_size=3)
            self.assertEqual(writer.health_snapshot(), {
                "status": "stopped",
                "queued": 0,
                "queue_capacity": 7,
                "batch_size": 3,
                "dropped": 0,
                "failed": 0,
            })

            await writer.start()
            writer.dropped = 2
            writer.failed = 1
            snapshot = writer.health_snapshot()
            self.assertEqual(snapshot["status"], "running")
            self.assertEqual(snapshot["dropped"], 2)
            self.assertEqual(snapshot["failed"], 1)
            await writer.stop(drain=True)
            self.assertEqual(writer.health_snapshot()["status"], "stopped")

    async def test_initialization_creates_filter_and_sort_indexes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = os.path.join(temp_dir, "calls.db")
            await init_calls_table(db_path)

            conn = sqlite3.connect(db_path)
            try:
                index_names = {
                    row[1] for row in conn.execute("PRAGMA index_list(calls)")
                }
                provider_columns = [
                    row[2]
                    for row in conn.execute("PRAGMA index_info(idx_calls_provider_started)")
                ]
            finally:
                conn.close()

            self.assertTrue({
                "idx_calls_started_call",
                "idx_calls_provider_started",
                "idx_calls_model_started",
                "idx_calls_status_started",
                "idx_calls_protocol_started",
            }.issubset(index_names))
            self.assertEqual(provider_columns, ["upstream_provider", "started_at", "call_id"])

    async def test_one_bad_item_does_not_rollback_or_overwrite_good_captures(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = os.path.join(temp_dir, "calls.db")
            data_root = os.path.join(temp_dir, "data", "calls")
            with patch("raw_storage.DATA_ROOT", data_root):
                await init_calls_table(db_path)
                existing_path = await save_raw_call(
                    db_path,
                    **_call_kwargs("existing", {"answer": "original"}),
                )

                writer = RawCallWriter(db_path, max_queue=10, batch_size=10)
                await writer.start()
                self.assertTrue(writer.enqueue(**_call_kwargs("good-a", {"answer": "a"})))
                self.assertTrue(writer.enqueue(**_call_kwargs("existing", {"answer": "overwritten"})))
                self.assertTrue(writer.enqueue(**_call_kwargs("good-b", {"answer": "b"})))
                with self.assertLogs("raw_storage", level="ERROR"):
                    await writer.stop(drain=True)

            conn = sqlite3.connect(db_path)
            try:
                call_ids = {
                    row[0]
                    for row in conn.execute("SELECT call_id FROM calls ORDER BY call_id")
                }
            finally:
                conn.close()

            self.assertEqual(call_ids, {"existing", "good-a", "good-b"})
            self.assertEqual(writer.failed, 1)
            with open(existing_path, "r", encoding="utf-8") as capture:
                self.assertEqual(json.load(capture)["response"], {"answer": "original"})

    async def test_commit_failure_removes_uncommitted_capture_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = os.path.join(temp_dir, "calls.db")
            data_root = os.path.join(temp_dir, "data", "calls")
            with patch("raw_storage.DATA_ROOT", data_root):
                await init_calls_table(db_path)
                writer = RawCallWriter(db_path, max_queue=10, batch_size=10)
                await writer.start()
                writer.conn.commit = AsyncMock(side_effect=sqlite3.OperationalError("disk full"))

                with self.assertLogs("raw_storage", level="ERROR"):
                    await writer._persist_batch([
                        _call_kwargs("uncommitted", {"answer": "lost"}),
                    ])
                await writer.stop(drain=True)

            conn = sqlite3.connect(db_path)
            try:
                count = conn.execute(
                    "SELECT COUNT(*) FROM calls WHERE call_id = 'uncommitted'"
                ).fetchone()[0]
            finally:
                conn.close()
            capture_files = [
                name
                for _root, _dirs, files in os.walk(data_root)
                for name in files
            ]
            self.assertEqual(count, 0)
            self.assertEqual(capture_files, [])
            self.assertEqual(writer.failed, 1)


if __name__ == "__main__":
    unittest.main()
