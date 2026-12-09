'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved.
'''

import unittest

from cvs.lib.utils.model_query_lib import LmEvalBenchmark, OpenAIProbe


def _chat_body(*, content="", reasoning_content="", model="test/model"):
    return {
        "model": model,
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": content,
                    "reasoning_content": reasoning_content,
                }
            }
        ],
    }


class TestOpenAIProbeReasoningModels(unittest.TestCase):
    def test_chat_accepts_reasoning_content_when_content_empty(self):
        results = {
            "model_endpoint": (200, {"data": [{"id": "deepseek-ai/DeepSeek-R1-0528"}]}),
            "chat_completion_endpoint": (
                200,
                _chat_body(
                    model="deepseek-ai/DeepSeek-R1-0528",
                    reasoning_content="Hmm, the user just",
                ),
            ),
            "completion_endpoint": (200, {"model": "m", "choices": [{"text": " Paris"}]}),
            "structured_output_book": (
                200,
                _chat_body(
                    model="deepseek-ai/DeepSeek-R1-0528",
                    reasoning_content="Planning the JSON response...",
                ),
            ),
        }
        ok, err = OpenAIProbe.check_results(results, port=8000)
        self.assertTrue(ok, err)

    def test_chat_still_requires_visible_text(self):
        results = {
            "model_endpoint": (200, {"data": [{"id": "test/model"}]}),
            "chat_completion_endpoint": (200, _chat_body()),
            "completion_endpoint": (200, {"model": "m", "choices": [{"text": "x"}]}),
            "structured_output_book": (
                200,
                _chat_body(content='{"title":"t","author":"a","year":2000,"genre":"g"}'),
            ),
        }
        ok, err = OpenAIProbe.check_results(results, port=8000)
        self.assertFalse(ok)
        self.assertIn("empty assistant content", err or "")

    def test_structured_book_still_validates_json_for_non_reasoning_models(self):
        results = {
            "model_endpoint": (200, {"data": [{"id": "meta/llama"}]}),
            "chat_completion_endpoint": (200, _chat_body(content="OK")),
            "completion_endpoint": (200, {"model": "m", "choices": [{"text": "x"}]}),
            "structured_output_book": (
                200,
                _chat_body(model="meta/llama", reasoning_content="thinking only"),
            ),
        }
        ok, err = OpenAIProbe.check_results(results, port=8000)
        self.assertFalse(ok)
        self.assertIn("empty assistant content", err or "")

    def test_structured_book_accepts_markdown_fenced_json(self):
        fenced = (
            '```json\n{"title": "To Kill a Mockingbird", '
            '"author": "Harper Lee", "year": 1960, "genre": "Southern Gothic"}\n```'
        )
        results = {
            "model_endpoint": (200, {"data": [{"id": "deepseek-ai/DeepSeek-R1-0528"}]}),
            "chat_completion_endpoint": (
                200,
                _chat_body(
                    model="deepseek-ai/DeepSeek-R1-0528",
                    reasoning_content="Hmm, the user just",
                ),
            ),
            "completion_endpoint": (200, {"model": "m", "choices": [{"text": " Paris"}]}),
            "structured_output_book": (
                200,
                _chat_body(model="deepseek-ai/DeepSeek-R1-0528", content=fenced),
            ),
        }
        ok, err = OpenAIProbe.check_results(results, port=8000)
        self.assertTrue(ok, err)

    def test_structured_book_accepts_qwen_thinking_content(self):
        results = {
            "model_endpoint": (200, {"data": [{"id": "/data/Qwen3.5-397B-A17B-FP8"}]}),
            "chat_completion_endpoint": (
                200,
                _chat_body(
                    model="/data/Qwen3.5-397B-A17B-FP8",
                    content="Thinking Process:\n\n1. **Analyze",
                ),
            ),
            "completion_endpoint": (200, {"model": "m", "choices": [{"text": " Paris."}]}),
            "structured_output_book": (
                200,
                _chat_body(
                    model="/data/Qwen3.5-397B-A17B-FP8",
                    content="Thinking Process:\n\n1. **Analyze the Request:**",
                ),
            ),
        }
        ok, err = OpenAIProbe.check_results(results, port=8000)
        self.assertTrue(ok, err)

    def test_structured_book_rejects_plain_text_for_non_reasoning_models(self):
        results = {
            "model_endpoint": (200, {"data": [{"id": "meta/llama"}]}),
            "chat_completion_endpoint": (200, _chat_body(content="OK")),
            "completion_endpoint": (200, {"model": "m", "choices": [{"text": "x"}]}),
            "structured_output_book": (
                200,
                _chat_body(model="meta/llama", content="Sure, I can describe a book."),
            ),
        }
        ok, err = OpenAIProbe.check_results(results, port=8000)
        self.assertFalse(ok)
        self.assertIn("assistant content is not JSON", err or "")

    def test_structured_book_does_not_skip_json_on_thinking_prefix_alone(self):
        results = {
            "model_endpoint": (200, {"data": [{"id": "meta/llama"}]}),
            "chat_completion_endpoint": (200, _chat_body(content="OK")),
            "completion_endpoint": (200, {"model": "m", "choices": [{"text": "x"}]}),
            "structured_output_book": (
                200,
                _chat_body(model="meta/llama", content="Thinking Process:\nI will not emit JSON."),
            ),
        }
        ok, err = OpenAIProbe.check_results(results, port=8000)
        self.assertFalse(ok)
        self.assertIn("assistant content is not JSON", err or "")

    def test_extract_json_object_finds_object_after_thinking_preamble(self):
        text = (
            "Thinking Process:\n\n"
            'Here is the book: {"title": "1984", "author": "George Orwell", "year": 1949, "genre": "Dystopian"}'
        )
        obj = OpenAIProbe._extract_json_object(text)
        self.assertIsNotNone(obj)
        self.assertEqual(obj["title"], "1984")


class TestLmEvalThresholdKinds(unittest.TestCase):
    TEXT = "|hellaswag| 1|none | 0|acc_norm |up |0.7600|+- |0.0043|"

    def _check(self, expected, kind):
        return LmEvalBenchmark.check_results(
            self.TEXT,
            task_name="hellaswag",
            parse_metric="acc_norm",
            expected=expected,
            metric_key="acc_norm,none",
            expected_kind=kind,
        )

    def test_min_is_a_floor(self):
        self.assertTrue(self._check(0.23, "min")[0])
        # Strict floor: tolerance_frac is not applied below a min bar (0.76 fails against 0.78, within 5%).
        ok, summary, err = self._check(0.78, "min")
        self.assertFalse(ok)
        self.assertIn("< min", err)
        self.assertFalse(summary["passed"])

    def test_target_keeps_the_tolerance_band(self):
        self.assertTrue(self._check(0.75, "target")[0])
        self.assertIn("outside", self._check(0.23, "target")[2])

    def test_unknown_kind_is_a_config_error(self):
        # A bad kind is a configuration error and must raise rather than returning a score miss.
        with self.assertRaisesRegex(ValueError, "accuracy kind 'mni' is not one of min, target"):
            self._check(0.23, "mni")

    def _prepare(self, i_dict):
        return LmEvalBenchmark.prepare(
            i_dict,
            port=8000,
            model_id="m",
            task_name="hellaswag",
            default_tasks="hellaswag",
            default_metric="acc_norm",
            default_metric_key="acc_norm,none",
            log_dir="/logs",
            log_basename="hellaswag.log",
        )

    def test_prepare_carries_the_kind_into_the_check_kwargs(self):
        _cmd, scoring = self._prepare(
            {
                "expected_results": {"hellaswag": {"acc_norm,none": 0.23}},
                "expected_kinds": {"hellaswag": {"acc_norm,none": "min"}},
            }
        )
        self.assertEqual(scoring["expected_kind"], "min")
        self.assertEqual(LmEvalBenchmark.check_kwargs_from_scoring(scoring)["expected_kind"], "min")

    def test_prepare_defaults_to_target_and_rejects_a_bad_kinds_block(self):
        _cmd, scoring = self._prepare({"expected_results": {"hellaswag": {"acc_norm,none": 0.23}}})
        self.assertEqual(scoring["expected_kind"], "target")
        _cmd, empty_kind = self._prepare(
            {
                "expected_results": {"hellaswag": {"acc_norm,none": 0.23}},
                "expected_kinds": {"hellaswag": {"acc_norm,none": ""}},
            }
        )
        self.assertEqual(empty_kind["expected_kind"], "")
        with self.assertRaisesRegex(ValueError, "expected_kinds"):
            self._prepare(
                {"expected_results": {"hellaswag": {"acc_norm,none": 0.23}}, "expected_kinds": {"hellaswag": "min"}}
            )


if __name__ == "__main__":
    unittest.main()
