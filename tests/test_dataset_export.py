import unittest

from export_harness_dataset import (
    constrained_format_from_episode,
    convert_anthropic_messages,
    convert_openai_chat,
    convert_openai_responses,
    estimate_context_item_units,
    estimate_openai_messages_units,
    openai_from_episode,
    openai_windowed_from_episode,
    training_sample_fingerprint,
)


class OpenAIExportTests(unittest.TestCase):
    def _tool_episode(self):
        return {
            "id": "episode-tools",
            "source": {"protocol": "openai-responses", "model": "m"},
            "harness": {"mode": "Default"},
            "labels": {"requires_tools": True},
            "stats": {},
            "tools": [{
                "type": "function",
                "name": "lookup",
                "description": "Look up a value",
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
            }],
            "messages": [
                {"type": "message", "role": "system", "content": "Use tools carefully."},
                {"type": "message", "role": "user", "content": "First"},
                {"type": "tool_call", "role": "assistant", "tool_calls": [{
                    "id": "call-1", "function": {"name": "lookup", "arguments": {"q": "first"}},
                }]},
                {"type": "tool_result", "role": "tool", "tool_call_id": "call-1", "content": "x" * 900},
                {"type": "message", "role": "assistant", "content": "First answer"},
                {"type": "message", "role": "user", "content": "Second"},
                {"type": "message", "role": "assistant", "content": "Second answer"},
            ],
        }

    def test_preserves_reasoning_and_structured_tool_trajectory(self):
        episode = {
            "id": "episode-1",
            "messages": [
                {"type": "message", "role": "developer", "content": "Use tools."},
                {"type": "message", "role": "user", "content": "Look it up."},
                {"type": "reasoning", "summary": "Need a lookup."},
                {"type": "tool_call", "tool_calls": [{
                    "id": "call-1",
                    "function": {"name": "lookup", "arguments": {"q": "x"}},
                }]},
                {"type": "tool_result", "role": "tool", "tool_call_id": "call-1", "content": "result"},
                {"type": "message", "role": "assistant", "content": "Finished."},
            ],
        }

        item = openai_from_episode(episode)
        self.assertIsNotNone(item)
        messages = item["messages"]
        self.assertEqual(messages[0], {"role": "system", "content": "Use tools."})
        self.assertIn("<think>\nNeed a lookup.\n</think>", messages[2]["content"])
        self.assertEqual(messages[2]["tool_calls"][0]["function"]["arguments"], '{"q":"x"}')
        self.assertEqual(messages[3]["tool_call_id"], "call-1")
        self.assertEqual(messages[-1], {"role": "assistant", "content": "Finished."})

    def test_responses_string_input_is_preserved_as_user_message(self):
        episode = convert_openai_responses(
            {
                "call_id": "responses-string",
                "protocol": "openai-responses",
                "upstream_status": 200,
            },
            {
                "request": {"input": "Hello from a string input"},
                "response": {
                    "id": "resp-1",
                    "status": "completed",
                    "output": [{
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Hi"}],
                    }],
                },
            },
            "/tmp/responses-string.json",
        )

        self.assertEqual(
            [(message.get("role"), message.get("content")) for message in episode["messages"]],
            [("user", "Hello from a string input"), ("assistant", "Hi")],
        )

    def test_anthropic_tool_use_and_result_are_structured(self):
        episode = convert_anthropic_messages(
            {
                "call_id": "anthropic-tools",
                "protocol": "anthropic-messages",
                "upstream_status": 200,
            },
            {
                "request": {
                    "tools": [{
                        "name": "lookup",
                        "description": "Look up a value",
                        "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}},
                    }],
                    "messages": [
                        {"role": "user", "content": [{"type": "text", "text": "Find x"}]},
                        {"role": "assistant", "content": [{
                            "type": "tool_use", "id": "toolu-1", "name": "lookup", "input": {"q": "x"},
                        }]},
                        {"role": "user", "content": [{
                            "type": "tool_result", "tool_use_id": "toolu-1", "content": "result-x",
                        }]},
                    ],
                },
                "response": {
                    "content": [{"type": "text", "text": "Done"}],
                    "stop_reason": "end_turn",
                },
            },
            "/tmp/anthropic-tools.json",
        )

        self.assertEqual(episode["stats"]["tool_call_count"], 1)
        self.assertEqual(episode["stats"]["tool_result_count"], 1)
        tool_call = next(message for message in episode["messages"] if message["type"] == "tool_call")
        tool_result = next(message for message in episode["messages"] if message["type"] == "tool_result")
        self.assertEqual(tool_call["tool_calls"][0]["id"], "toolu-1")
        self.assertEqual(tool_call["tool_calls"][0]["function"]["arguments"], {"q": "x"})
        self.assertEqual(tool_result["tool_call_id"], "toolu-1")
        self.assertEqual(tool_result["content"], "result-x")
        self.assertEqual(episode["tools"][0]["parameters"]["type"], "object")

    def test_truncated_capture_is_skipped_by_default(self):
        episode = convert_openai_chat(
            {
                "call_id": "truncated",
                "protocol": "openai-chat",
                "upstream_status": 200,
            },
            {
                "request": {"messages": [{"role": "user", "content": "Hello"}]},
                "response": {
                    "choices": [{"message": {"role": "assistant", "content": "partial"}}],
                    "_llm_tap_truncated": True,
                },
            },
            "/tmp/truncated.json",
        )

        self.assertTrue(episode["quality"]["skip"])
        self.assertEqual(episode["quality"]["skip_reason"], "capture_truncated")

    def test_failed_responses_capture_is_skipped(self):
        episode = convert_openai_responses(
            {
                "call_id": "failed-response",
                "protocol": "openai-responses",
                "upstream_status": 200,
            },
            {
                "request": {"input": "Hello"},
                "response": {
                    "id": "resp-failed",
                    "status": "failed",
                    "error": {"message": "provider failed"},
                },
            },
            "/tmp/failed-response.json",
        )

        self.assertTrue(episode["quality"]["skip"])
        self.assertEqual(episode["quality"]["skip_reason"], "provider_error")
        self.assertFalse(episode["labels"]["success"])

    def test_http_200_provider_error_code_is_skipped(self):
        episode = convert_openai_chat(
            {
                "call_id": "provider-error-code",
                "protocol": "openai-chat",
                "upstream_status": 200,
            },
            {
                "request": {"messages": [{"role": "user", "content": "Hello"}]},
                "response": {"code": "429", "message": "rate limited"},
            },
            "/tmp/provider-error-code.json",
        )

        self.assertTrue(episode["quality"]["skip"])
        self.assertEqual(episode["quality"]["skip_reason"], "provider_error")

    def test_windowed_sample_targets_only_the_latest_assistant_for_legacy_episodes(self):
        episode = {
            "id": "episode-2",
            "messages": [
                {"type": "message", "role": "system", "content": "Be concise."},
                {"type": "message", "role": "user", "content": "First"},
                {"type": "message", "role": "assistant", "content": "One"},
                {"type": "message", "role": "user", "content": "Second"},
                {"type": "message", "role": "assistant", "content": "Two"},
            ],
        }

        windows, skipped = openai_windowed_from_episode(
            episode,
            max_seq_len=64,
            chars_per_token=4.0,
        )
        self.assertEqual(len(windows), 1)
        self.assertFalse(skipped)
        messages = windows[0]["messages"]
        self.assertEqual(messages[-1], {"role": "assistant", "content": "Two"})
        self.assertLessEqual(estimate_openai_messages_units(messages, 4.0), 64)

    def test_windowed_sample_targets_the_captured_response_not_request_history(self):
        episode = convert_openai_chat(
            {
                "call_id": "current-response",
                "protocol": "openai-chat",
                "upstream_status": 200,
            },
            {
                "request": {
                    "messages": [
                        {"role": "user", "content": "Earlier question"},
                        {"role": "assistant", "content": "Earlier answer"},
                        {"role": "user", "content": "Current question"},
                    ],
                },
                "response": {
                    "choices": [{
                        "message": {"role": "assistant", "content": "Current answer"},
                        "finish_reason": "stop",
                    }],
                },
            },
            "/tmp/current-response.json",
        )

        windows, skipped = openai_windowed_from_episode(episode, max_seq_len=256)

        self.assertEqual(len(windows), 1, skipped)
        self.assertEqual(windows[0]["messages"][-1]["content"], "Current answer")

    def test_dedup_fingerprint_ignores_provider_tool_call_ids(self):
        def item(call_id):
            return {
                "messages": [
                    {"role": "user", "content": "Look it up"},
                    {"role": "assistant", "content": "", "tool_calls": [{
                        "id": call_id,
                        "type": "function",
                        "function": {"name": "lookup", "arguments": '{"q":"x"}'},
                    }]},
                    {"role": "tool", "tool_call_id": call_id, "content": "result"},
                    {"role": "assistant", "content": "Done"},
                ],
            }

        self.assertEqual(
            training_sample_fingerprint(item("call-provider-a")),
            training_sample_fingerprint(item("call-provider-b")),
        )

    def test_context_limit_supports_all_primary_formats(self):
        episode = self._tool_episode()
        for export_format in ("canonical", "tool_sft", "openai", "sharegpt"):
            with self.subTest(export_format=export_format):
                items, skipped = constrained_format_from_episode(
                    episode,
                    export_format,
                    max_seq_len=180,
                    chars_per_token=4.0,
                    include_metadata=True,
                )
                self.assertTrue(items, skipped)
                for item in items:
                    self.assertLessEqual(
                        estimate_context_item_units(item, export_format, 4.0),
                        180,
                    )

    def test_tool_sft_history_keeps_tool_call_and_result_together(self):
        items, skipped = constrained_format_from_episode(
            self._tool_episode(),
            "tool_sft",
            max_seq_len=360,
            chars_per_token=4.0,
        )
        self.assertTrue(items, skipped)
        window = items[-1]
        messages = window["messages"]
        self.assertEqual(messages[-1]["role"], "assistant")
        tool_results = [message for message in messages if message.get("role") == "tool"]
        for result in tool_results:
            call_id = result.get("tool_call_id")
            matching_calls = [
                tool_call
                for message in messages
                for tool_call in message.get("tool_calls") or []
                if tool_call.get("id") == call_id
            ]
            self.assertTrue(matching_calls)

    def test_canonical_windows_record_constraint_metadata(self):
        items, skipped = constrained_format_from_episode(
            self._tool_episode(),
            "canonical",
            max_seq_len=256,
            chars_per_token=4.0,
        )
        self.assertTrue(items, skipped)
        for item in items:
            self.assertEqual(item["schema"], "llm-tap.harness_trajectory.v1")
            self.assertLessEqual(item["window"]["estimated_units"], 256)
            self.assertEqual(item["window"]["max_seq_len"], 256)

    def test_sharegpt_window_uses_reasoning_tags(self):
        episode = self._tool_episode()
        episode["messages"][-1]["reasoning"] = "Need a concise final answer."
        items, skipped = constrained_format_from_episode(
            episode,
            "sharegpt",
            max_seq_len=256,
            chars_per_token=4.0,
        )
        self.assertTrue(items, skipped)
        values = [turn["value"] for turn in items[-1]["conversations"]]
        self.assertTrue(any("<reasoning>" in value for value in values))
        self.assertFalse(any("<think>" in value for value in values))


if __name__ == "__main__":
    unittest.main()
