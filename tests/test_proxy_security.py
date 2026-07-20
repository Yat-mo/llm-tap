import json
import os
import sqlite3
import socket
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from aiohttp.test_utils import make_mocked_request

from proxy_oneapi import (
    ProxyServer,
    SafeUpstreamResolver,
    _call_filter_clause,
    _delete_call_record,
    _managed_capture_path,
    _pagination_params,
    normalize_upstream_host,
    upstream_host_allowed,
    verify_auth,
    load_config,
    _stream_event_has_output_token,
)
from raw_storage import (
    _sanitize_headers,
    _sanitize_request_path,
    _write_json_sync,
    init_calls_table,
)


class UpstreamHostTests(unittest.TestCase):
    def test_normalizes_dns_and_ipv4_hosts(self):
        self.assertEqual(normalize_upstream_host("API.OpenAI.com."), "api.openai.com")
        self.assertEqual(normalize_upstream_host("127.0.0.1"), "127.0.0.1")

    def test_rejects_ambiguous_or_path_like_hosts(self):
        for host in ("localhost", "example", "user@example.com", "example.com:443", "../tmp", "::1"):
            with self.subTest(host=host):
                self.assertIsNone(normalize_upstream_host(host))

    def test_allowlist_supports_exact_and_subdomain_patterns(self):
        allowlist = ["api.openai.com", "*.example.com"]
        self.assertTrue(upstream_host_allowed("api.openai.com", allowlist))
        self.assertTrue(upstream_host_allowed("llm.example.com", allowlist))
        self.assertFalse(upstream_host_allowed("example.com", allowlist))
        self.assertFalse(upstream_host_allowed("notexample.com", allowlist))

    def test_private_ip_requires_an_explicit_allowlist_entry(self):
        self.assertFalse(upstream_host_allowed("127.0.0.1", []))
        self.assertFalse(upstream_host_allowed("192.168.1.10", ["api.example.com"]))
        self.assertTrue(upstream_host_allowed("192.168.1.10", ["192.168.1.10"]))


class CallFilterTests(unittest.TestCase):
    def test_uses_exact_distinct_fields_and_inclusive_time_range(self):
        where, params = _call_filter_clause({
            "host": "api.example.com",
            "model": "model-a",
            "start_time": "2026-07-18T12:00:00",
            "end_time": "2026-07-18T13:30:59.999999",
        })
        self.assertIn("upstream_provider = ?", where)
        self.assertIn("upstream_model = ?", where)
        self.assertIn("started_at >= ?", where)
        self.assertIn("started_at <= ?", where)
        self.assertEqual(params, [
            "api.example.com", "model-a",
            "2026-07-18T12:00:00", "2026-07-18T13:30:59.999999",
        ])

    def test_rejects_invalid_or_reversed_time_range(self):
        with self.assertRaisesRegex(ValueError, "invalid start_time"):
            _call_filter_clause({"start_time": "not-a-time"})
        with self.assertRaisesRegex(ValueError, "must not be after"):
            _call_filter_clause({
                "start_time": "2026-07-18T14:00:00",
                "end_time": "2026-07-18T13:00:00",
            })

    def test_pagination_is_positive_and_bounded(self):
        self.assertEqual(_pagination_params({}), (1, 20, 0))
        self.assertEqual(_pagination_params({"page": "2", "page_size": "50"}), (2, 50, 50))
        for query in (
            {"page": "0"},
            {"page": "not-a-number"},
            {"page_size": "0"},
            {"page_size": "201"},
        ):
            with self.subTest(query=query), self.assertRaises(ValueError):
                _pagination_params(query)


class ResolverTests(unittest.IsolatedAsyncioTestCase):
    class Resolver:
        def __init__(self, address):
            self.address = address
            self.closed = False

        async def resolve(self, host, port=0, family=socket.AF_INET):
            return [{
                "hostname": host,
                "host": self.address,
                "port": port,
                "family": family,
                "proto": 0,
                "flags": 0,
            }]

        async def close(self):
            self.closed = True

    async def test_blocks_dns_resolution_to_private_address(self):
        resolver = SafeUpstreamResolver([], delegate=self.Resolver("127.0.0.1"))
        with self.assertRaisesRegex(OSError, "non-public"):
            await resolver.resolve("api.example.com", 443)

    async def test_explicit_allowlist_permits_private_resolution(self):
        delegate = self.Resolver("10.0.0.2")
        resolver = SafeUpstreamResolver(["api.example.com"], delegate=delegate)
        result = await resolver.resolve("api.example.com", 443)
        self.assertEqual(result[0]["host"], "10.0.0.2")
        await resolver.close()
        self.assertTrue(delegate.closed)

    async def test_allows_public_resolution(self):
        resolver = SafeUpstreamResolver([], delegate=self.Resolver("93.184.216.34"))
        result = await resolver.resolve("example.com", 443)
        self.assertEqual(result[0]["host"], "93.184.216.34")


class BindPolicyTests(unittest.TestCase):
    def _config_file(self, config):
        temp = tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False)
        json.dump(config, temp)
        temp.close()
        self.addCleanup(lambda: os.unlink(temp.name))
        return temp.name

    def test_loopback_is_the_default_and_applies_request_limit(self):
        server = ProxyServer(self._config_file({"request_max_bytes": 2_000_000}))
        self.assertEqual(server.bind, "127.0.0.1")
        self.assertEqual(server.app._client_max_size, 2_000_000)

    def test_remote_bind_requires_dedicated_token_and_allowlist(self):
        with self.assertRaisesRegex(ValueError, "proxy_tokens"):
            ProxyServer(self._config_file({}), bind="0.0.0.0")
        with self.assertRaisesRegex(ValueError, "proxy_tokens"):
            ProxyServer(self._config_file({"proxy_tokens": [""]}), bind="0.0.0.0")
        with self.assertRaisesRegex(ValueError, "upstream_allowlist"):
            ProxyServer(self._config_file({"proxy_tokens": ["secret"]}), bind="0.0.0.0")

    def test_remote_bind_accepts_complete_policy(self):
        server = ProxyServer(self._config_file({
            "proxy_tokens": ["secret"],
            "upstream_allowlist": ["api.openai.com"],
        }), bind="0.0.0.0")
        self.assertEqual(server.bind, "0.0.0.0")

    def test_memory_and_queue_limits_must_be_positive(self):
        for name in (
            "capture_max_bytes",
            "stream_capture_max_bytes",
            "save_queue_max",
            "save_batch_size",
        ):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                ProxyServer(self._config_file({name: 0}))


class ProxyTokenTests(unittest.TestCase):
    class Request:
        def __init__(self, headers):
            self.headers = headers

    class Session:
        def __init__(self):
            self.call = None

        def request(self, method, url, **kwargs):
            self.call = (method, url, kwargs)
            return "request-context"

    def test_dedicated_token_does_not_reuse_provider_credentials(self):
        config = {"proxy_tokens": ["proxy-secret"]}
        self.assertTrue(verify_auth(self.Request({
            "X-LLM-Tap-Token": "proxy-secret",
            "Authorization": "Bearer provider-secret",
        }), config))
        self.assertFalse(verify_auth(self.Request({
            "Authorization": "Bearer proxy-secret",
        }), config))

    def test_dedicated_token_is_redacted_from_capture(self):
        headers = _sanitize_headers({"X-LLM-Tap-Token": "proxy-secret", "X-Test": "ok"})
        self.assertEqual(headers["X-LLM-Tap-Token"], "<redacted:len=12>")
        self.assertEqual(headers["X-Test"], "ok")

    def test_provider_specific_credentials_are_redacted(self):
        headers = _sanitize_headers({
            "api-key": "azure-secret",
            "X-Auth-Token": "custom-secret",
            "X-Client-Secret": "client-secret",
            "Token": "generic-secret",
            "X-Test": "ok",
        })
        self.assertEqual(headers["api-key"], "<redacted:len=12>")
        self.assertEqual(headers["X-Auth-Token"], "<redacted:len=13>")
        self.assertEqual(headers["X-Client-Secret"], "<redacted:len=13>")
        self.assertEqual(headers["Token"], "<redacted:len=14>")
        self.assertEqual(headers["X-Test"], "ok")

    def test_query_credentials_are_redacted_from_stored_path(self):
        sanitized = _sanitize_request_path(
            "/generativelanguage.googleapis.com/v1/models?key=gemini-secret&alt=sse&access_token=abc"
        )
        self.assertNotIn("gemini-secret", sanitized)
        self.assertNotIn("access_token=abc", sanitized)
        self.assertIn("alt=sse", sanitized)
        self.assertIn("redacted", sanitized)

    @unittest.skipIf(os.name == "nt", "POSIX permission bits are not enforced on Windows")
    def test_capture_files_are_private(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "capture.json")
            _write_json_sync(path, {"secret": "value"})
            self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)

    @unittest.skipIf(os.name == "nt", "POSIX permission bits are not enforced on Windows")
    def test_config_file_is_made_private_when_loaded(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "config.json")
            with open(path, "w", encoding="utf-8") as config_file:
                json.dump({"proxy_tokens": ["secret"]}, config_file)
            os.chmod(path, 0o644)

            self.assertEqual(load_config(path)["proxy_tokens"], ["secret"])
            self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)

    def test_dedicated_token_is_not_forwarded_upstream(self):
        server = ProxyServer("/path/that/does/not/exist")
        request = self.Request({
            "X-LLM-Tap-Token": "proxy-secret",
            "Authorization": "Bearer provider-secret",
        })
        request.can_read_body = True
        headers = server._build_upstream_headers(request)
        self.assertNotIn("X-LLM-Tap-Token", headers)
        self.assertEqual(headers["Authorization"], "Bearer provider-secret")

    def test_upstream_redirects_are_never_followed_implicitly(self):
        session = self.Session()
        result = ProxyServer._upstream_request(
            session,
            "POST",
            "https://api.example.com/v1/messages",
            allow_redirects=True,
        )
        self.assertEqual(result, "request-context")
        self.assertEqual(session.call[0], "POST")
        self.assertFalse(session.call[2]["allow_redirects"])


class MethodForwardingTests(unittest.IsolatedAsyncioTestCase):
    class Logger:
        async def info(self, _message):
            pass

        async def error(self, _message):
            pass

    class Session:
        class Context:
            async def __aenter__(self):
                return SimpleNamespace(status=200)

            async def __aexit__(self, exc_type, exc, tb):
                return False

        def __init__(self):
            self.method = None

        def request(self, method, _url, **_kwargs):
            self.method = method
            return self.Context()

    async def test_non_get_method_is_forwarded_without_becoming_post(self):
        server = ProxyServer("/path/that/does/not/exist")
        server.session = self.Session()
        server.async_logger = self.Logger()
        expected = web_response = object()
        server._handle_non_stream = AsyncMock(return_value=web_response)
        request = SimpleNamespace(
            path="/api.example.com/v1/resource",
            method="PATCH",
            headers={},
            rel_url=SimpleNamespace(query_string=""),
            can_read_body=True,
            raw_path="/api.example.com/v1/resource",
            transport=SimpleNamespace(is_closing=lambda: False),
            read=AsyncMock(return_value=b'{"model":"test"}'),
        )

        result = await server.handle_proxy(request)

        self.assertIs(result, expected)
        self.assertEqual(server.session.method, "PATCH")


class CaptureDeletionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.db_path = os.path.join(self.temp_dir.name, "calls.db")
        self.capture_dir = os.path.join(self.temp_dir.name, "data", "calls")
        os.makedirs(self.capture_dir)
        self.capture_path = os.path.join(self.capture_dir, "call-test.json")
        with open(self.capture_path, "w", encoding="utf-8") as capture:
            json.dump({"ok": True}, capture)
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute("CREATE TABLE calls (call_id TEXT PRIMARY KEY, raw_path TEXT)")
            conn.execute(
                "INSERT INTO calls VALUES (?, ?)",
                ("call-test", os.path.relpath(self.capture_path, self.temp_dir.name)),
            )
            conn.commit()
        finally:
            conn.close()

    def _row_exists(self):
        conn = sqlite3.connect(self.db_path)
        try:
            return conn.execute(
                "SELECT COUNT(*) FROM calls WHERE call_id = 'call-test'"
            ).fetchone()[0] == 1
        finally:
            conn.close()

    def test_capture_path_cannot_escape_managed_data_directory(self):
        self.assertEqual(
            _managed_capture_path(
                self.db_path,
                os.path.relpath(self.capture_path, self.temp_dir.name),
            ),
            os.path.realpath(self.capture_path),
        )
        self.assertIsNone(_managed_capture_path(self.db_path, "../outside.json"))

    async def test_file_delete_failure_keeps_database_row_for_retry(self):
        with patch("proxy_oneapi._remove_capture_file", side_effect=PermissionError("denied")):
            with self.assertRaises(PermissionError):
                await _delete_call_record(self.db_path, "call-test")

        self.assertTrue(self._row_exists())

    async def test_successful_delete_removes_file_and_database_row(self):
        result = await _delete_call_record(self.db_path, "call-test")

        self.assertEqual(result, os.path.realpath(self.capture_path))
        self.assertFalse(os.path.exists(self.capture_path))
        self.assertFalse(self._row_exists())


class StatsHealthTests(unittest.IsolatedAsyncioTestCase):
    async def test_stats_include_capture_writer_health(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = os.path.join(temp_dir, "config.json")
            with open(config_path, "w", encoding="utf-8") as config_file:
                json.dump({"ui_tokens": ["ui-secret"]}, config_file)
            db_path = os.path.join(temp_dir, "calls.db")
            await init_calls_table(db_path)

            server = ProxyServer(config_path)
            server.db_path = db_path
            server.raw_writer = SimpleNamespace(
                health_snapshot=lambda: {
                    "status": "running",
                    "queued": 4,
                    "queue_capacity": 100,
                    "batch_size": 20,
                    "dropped": 2,
                    "failed": 1,
                }
            )
            request = make_mocked_request(
                "GET",
                "/api/stats",
                headers={"Authorization": "Bearer ui-secret"},
            )

            response = await server.handle_api_stats(request)
            payload = json.loads(response.text)

            self.assertEqual(response.status, 200)
            self.assertEqual(payload["capture_writer"]["queued"], 4)
            self.assertEqual(payload["capture_writer"]["dropped"], 2)
            self.assertEqual(payload["capture_writer"]["failed"], 1)


class StreamTimingTests(unittest.TestCase):
    def test_openai_chat_ignores_role_chunk_and_detects_content(self):
        self.assertFalse(_stream_event_has_output_token(
            "openai-chat",
            'data: {"choices":[{"delta":{"role":"assistant"}}]}',
        ))
        self.assertTrue(_stream_event_has_output_token(
            "openai-chat",
            'data: {"choices":[{"delta":{"content":"H"}}]}',
        ))
        self.assertFalse(_stream_event_has_output_token(
            "openai-chat",
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call-1"}]}}]}',
        ))

    def test_anthropic_ignores_lifecycle_events_and_detects_delta(self):
        self.assertFalse(_stream_event_has_output_token(
            "anthropic-messages",
            'data: {"type":"message_start","message":{"role":"assistant"}}',
        ))
        self.assertTrue(_stream_event_has_output_token(
            "anthropic-messages",
            'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"H"}}',
        ))

    def test_responses_ignores_created_event_and_detects_text_delta(self):
        self.assertFalse(_stream_event_has_output_token(
            "openai-responses",
            'data: {"type":"response.created","response":{"status":"in_progress"}}',
        ))
        self.assertTrue(_stream_event_has_output_token(
            "openai-responses",
            'data: {"type":"response.output_text.delta","delta":"H"}',
        ))
        self.assertFalse(_stream_event_has_output_token(
            "openai-responses",
            'data: {"type":"response.output_item.added","item":{"type":"message","content":[]}}',
        ))


if __name__ == "__main__":
    unittest.main()
