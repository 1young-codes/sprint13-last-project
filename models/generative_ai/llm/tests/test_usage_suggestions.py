import json
import unicodedata
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from openai import OpenAIError

from models.generative_ai.llm.usage_suggestions import (
    generate_usage_suggestions,
    generate_usage_suggestions_with_reasons,
)


class UsageSuggestionsTest(unittest.TestCase):
    def setUp(self):
        module = "models.generative_ai.llm.usage_suggestions"
        openai_patch = patch(f"{module}.OpenAI")
        self.openai = openai_patch.start()
        self.addCleanup(openai_patch.stop)
        self.create = self.openai.return_value.__enter__.return_value.responses.create
        self.create.return_value.status = "completed"

    @patch("models.generative_ai.llm.usage_suggestions.monotonic", side_effect=[10.0, 10.125] * 2)
    def test_logs_one_metric_per_call_for_both_entry_points(self, clock):
        self.create.return_value.output_text = json.dumps(
            {"suggestions": [{"name": "참도미 조림", "reason": "저녁 식사에 어울립니다."}]}
        )
        self.create.return_value.usage = SimpleNamespace(
            input_tokens=120,
            output_tokens=80,
            output_tokens_details=SimpleNamespace(reasoning_tokens=0),
        )
        for suggest in (generate_usage_suggestions, generate_usage_suggestions_with_reasons):
            with self.subTest(function=suggest.__name__):
                self.create.reset_mock()
                with self.assertLogs("models.generative_ai.llm.usage_suggestions", "INFO") as logs:
                    self.assertTrue(suggest("참도미"))
                self.create.assert_called_once()
                self.assertEqual([record.getMessage() for record in logs.records], [
                    "usage_suggestions_openai elapsed_ms=125.0 input_tokens=120 output_tokens=80 reasoning_tokens=0"
                ])

    @patch("models.generative_ai.llm.usage_suggestions.monotonic", side_effect=[10.0, 10.125] * 3)
    def test_omits_missing_token_fields_and_preserves_result(self, clock):
        expected = [{"name": "참도미 조림", "reason": "저녁 식사에 어울립니다."}]
        self.create.return_value.output_text = json.dumps({"suggestions": expected})
        for usage, token_fields in (
            (None, ""),
            (SimpleNamespace(input_tokens=120), " input_tokens=120"),
            (SimpleNamespace(output_tokens_details=SimpleNamespace(reasoning_tokens=20)), " reasoning_tokens=20"),
        ):
            with self.subTest(usage=usage):
                self.create.return_value.usage = usage
                with self.assertLogs("models.generative_ai.llm.usage_suggestions", "INFO") as logs:
                    self.assertEqual(generate_usage_suggestions_with_reasons("참도미"), expected)
                self.assertEqual([record.getMessage() for record in logs.records], [
                    "usage_suggestions_openai elapsed_ms=125.0" + token_fields
                ])

    def test_recommends_for_product_name_only(self):
        expected = ["회", "소금구이", "맑은탕"]
        self.create.return_value.output_text = json.dumps(
            {"suggestions": [{"name": name, "reason": "저녁 식사에 어울립니다."} for name in expected]}
        )

        self.assertEqual(generate_usage_suggestions(" 참도미 "), expected)

        self.openai.assert_called_once_with(max_retries=0)
        self.create.assert_called_once()
        request = self.create.call_args.kwargs
        self.assertEqual(request["model"], "gpt-5-mini")
        self.assertEqual(json.loads(request["input"]), {"product_name": "참도미"})
        prompt = Path(__file__).resolve().parents[1] / "prompts" / "usage_suggestions.md"
        self.assertEqual(request["instructions"], prompt.read_text(encoding="utf-8"))

    def test_returns_individual_dishes_with_reasons_in_one_request(self):
        expected = [
            {"name": "참도미 조림", "reason": "밥과 함께 차리는 저녁 식사에 어울립니다."},
            {"name": "참도미 매운탕", "reason": "따뜻한 국물이 필요한 저녁 식사에 어울립니다."},
            {"name": "참도미 소금구이", "reason": "간단한 한 상의 메인 요리로 어울립니다."},
        ]
        self.create.return_value.output_text = json.dumps({"suggestions": expected})

        self.assertEqual(generate_usage_suggestions_with_reasons("참도미"), expected)
        self.create.assert_called_once()
        schema = self.create.call_args.kwargs["text"]["format"]["schema"]
        self.assertEqual(schema["properties"]["suggestions"]["items"]["required"], ["name", "reason"])

    def test_cleans_deduplicates_and_limits_suggestions(self):
        self.create.return_value.output_text = json.dumps(
            {"suggestions": [
                {"name": "  ", "reason": "제외할 후보"},
                {"name": " 참도미 소금구이 ", "reason": " 저녁  한 상에 어울립니다. "},
                {"name": "참도미  소금구이", "reason": "중복 후보"},
                {"name": "참도미 회"},
                {"name": "참도미 맑은탕", "reason": "  "},
                {"name": "참도미 찜", "reason": "네 번째 후보"},
            ]}
        )

        self.assertEqual(generate_usage_suggestions_with_reasons("참도미"), [
            {"name": "참도미 소금구이", "reason": "저녁 한 상에 어울립니다."},
            {"name": "참도미 회", "reason": ""},
            {"name": "참도미 맑은탕", "reason": ""},
        ])

    def test_deduplicates_spacing_unicode_and_case_variants_keeping_first(self):
        self.create.return_value.output_text = json.dumps(
            {"suggestions": [
                {"name": "새우 튀김", "reason": "바삭한 안주로 좋습니다."},
                {"name": "새우튀김", "reason": "공백만 다른 중복"},
                {"name": unicodedata.normalize("NFD", "새우 튀김"), "reason": "유니코드 정규화 중복"},
                {"name": "새우 BBQ", "reason": "캠핑 구이로 어울립니다."},
                {"name": "새우bbq", "reason": "대소문자·공백 중복"},
            ]}
        )

        self.assertEqual(generate_usage_suggestions_with_reasons("새우"), [
            {"name": "새우 튀김", "reason": "바삭한 안주로 좋습니다."},
            {"name": "새우 BBQ", "reason": "캠핑 구이로 어울립니다."},
        ])

    def test_skips_model_for_empty_name(self):
        for suggest in (generate_usage_suggestions, generate_usage_suggestions_with_reasons):
            for name in ("", " \t\n"):
                with self.subTest(function=suggest.__name__, name=name):
                    self.assertEqual(suggest(name), [])
        self.openai.assert_not_called()

    def test_request_failure_returns_empty_without_logging_error_contents(self):
        self.create.side_effect = OpenAIError("secret-in-error-message")

        with self.assertLogs("models.generative_ai.llm.usage_suggestions", "INFO") as logs:
            self.assertEqual(generate_usage_suggestions_with_reasons("참도미"), [])
        metrics = [record.getMessage() for record in logs.records if record.levelname == "INFO"]
        self.assertEqual(len(metrics), 1)
        self.assertRegex(metrics[0], r"^usage_suggestions_openai elapsed_ms=\d+\.\d$")
        self.assertIn("OpenAIError", logs.output[-1])
        self.assertNotIn("secret-in-error-message", "\n".join(logs.output))

    def test_rejects_invalid_responses(self):
        for status, output in (
            ("incomplete", '{"suggestions": ["회"]}'),
            ("completed", ""),
            ("completed", "not JSON"),
            ("completed", '["회"]'),
            ("completed", "{}"),
            ("completed", '{"suggestions": "회"}'),
            ("completed", '{"suggestions": ["회", 3]}'),
            ("completed", '{"suggestions": [{"reason": "이름 누락"}]}'),
            ("completed", '{"suggestions": [{"name": 3}]}'),
        ):
            with self.subTest(status=status, output=output), self.assertLogs():
                self.create.return_value.status = status
                self.create.return_value.output_text = output
                self.assertEqual(generate_usage_suggestions_with_reasons("참도미"), [])
