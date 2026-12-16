import json
import unittest
from unittest.mock import patch

from openai import OpenAIError

from models.generative_ai.llm.store_bios import MAX_BIO_LENGTH, generate_store_bios


class StoreBiosTest(unittest.TestCase):
    def setUp(self):
        openai_patch = patch("models.generative_ai.llm.store_bios.OpenAI")
        self.openai = openai_patch.start()
        self.addCleanup(openai_patch.stop)
        self.create = self.openai.return_value.__enter__.return_value.responses.create
        self.create.return_value.status = "completed"

    def set_bios(self, bios):
        self.create.return_value.output_text = json.dumps({"bios": bios}, ensure_ascii=False)

    def test_sends_only_filled_fields_and_returns_cleaned_bios(self):
        self.set_bios(["  매일 새벽 들여오는\n동네 수산입니다.  ", "바다수산입니다."])
        bios = generate_store_bios(" 바다수산 ", category="수산물 가게", mood="", note="  ")
        self.assertEqual(bios, ["매일 새벽 들여오는 동네 수산입니다.", "바다수산입니다."])
        self.create.assert_called_once()
        self.assertEqual(self.create.call_args.kwargs["model"], "gpt-6-luna")
        sent = json.loads(self.create.call_args.kwargs["input"])
        self.assertEqual(sent, {"store_name": "바다수산", "category": "수산물 가게"})  # 비운 칸은 보내지 않는다

    def test_drops_too_long_duplicate_and_empty_bios_and_keeps_three(self):
        exact = "가" * MAX_BIO_LENGTH
        self.set_bios(["가" * (MAX_BIO_LENGTH + 1), exact, "소개 하나", "소개  하나", "", "소개 둘", "소개 셋"])
        self.assertEqual(generate_store_bios("바다수산", category="수산물 가게"), [exact, "소개 하나", "소개 둘"])

    def test_skips_owner_draft_with_only_store_name_or_punctuation_added(self):
        original = "생선 파는 가게입니다."
        rewritten = "오늘 저녁은 생선 어때요? 바다수산"
        self.set_bios([original, "바다수산은 생선 파는 가게입니다.", "생선 파는 가게입니다 | 바다수산", rewritten])
        self.assertEqual(generate_store_bios("바다수산", note=original), [rewritten])

    def test_name_only_returns_one_bio_without_calling_the_model(self):
        self.assertEqual(generate_store_bios("동네빵집"), ["동네빵집입니다."])
        self.assertEqual(
            generate_store_bios("  동네  빵집  ", category=" ", mood="\t", note="\n "),
            ["동네  빵집입니다."],
        )
        self.openai.assert_not_called()

    def test_name_only_bio_respects_length_limit(self):
        name = "가" * MAX_BIO_LENGTH
        self.assertEqual(generate_store_bios(name), [name])
        self.assertEqual(generate_store_bios(name + "가"), [])
        self.openai.assert_not_called()

    def test_any_supplied_detail_uses_the_model(self):
        self.set_bios(["바다수산입니다."])
        for key, value in (("category", "수산물 가게"), ("mood", "담백하게"), ("note", "매일 아침 문을 엽니다.")):
            with self.subTest(field=key):
                self.create.reset_mock()
                self.assertEqual(generate_store_bios("바다수산", **{key: value}), ["바다수산입니다."])
                self.create.assert_called_once()
                sent = json.loads(self.create.call_args.kwargs["input"])
                self.assertEqual(sent, {"store_name": "바다수산", key: value})

    def test_empty_store_name_does_not_call_the_model(self):
        for name in ("", "   "):
            self.assertEqual(generate_store_bios(name, category="빵집"), [])
        self.openai.assert_not_called()

    def test_failures_return_an_empty_list(self):
        self.create.side_effect = OpenAIError("연결 실패")
        self.assertEqual(generate_store_bios("바다수산", category="수산물 가게"), [])
        self.create.side_effect = None
        for status, text in (("incomplete", '{"bios": ["소개"]}'), ("completed", ""), ("completed", "{깨진"),
                             ("completed", '{"bios": "소개"}'), ("completed", '{"bios": [1]}'), ("completed", "[]")):
            with self.subTest(status=status, text=text):
                self.create.return_value.status = status
                self.create.return_value.output_text = text
                self.assertEqual(generate_store_bios("바다수산", category="수산물 가게"), [])


if __name__ == "__main__":
    unittest.main()
