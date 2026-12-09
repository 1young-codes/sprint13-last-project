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
        sent = json.loads(self.create.call_args.kwargs["input"])
        self.assertEqual(sent, {"store_name": "바다수산", "category": "수산물 가게"})  # 비운 칸은 보내지 않는다

    def test_drops_too_long_duplicate_and_empty_bios_and_keeps_three(self):
        exact = "가" * MAX_BIO_LENGTH
        self.set_bios(["가" * (MAX_BIO_LENGTH + 1), exact, "소개 하나", "소개  하나", "", "소개 둘", "소개 셋"])
        self.assertEqual(generate_store_bios("바다수산"), [exact, "소개 하나", "소개 둘"])

    def test_empty_store_name_does_not_call_the_model(self):
        for name in ("", "   "):
            self.assertEqual(generate_store_bios(name, category="빵집"), [])
        self.create.assert_not_called()

    def test_failures_return_an_empty_list(self):
        self.create.side_effect = OpenAIError("연결 실패")
        self.assertEqual(generate_store_bios("바다수산"), [])
        self.create.side_effect = None
        for status, text in (("incomplete", '{"bios": ["소개"]}'), ("completed", ""), ("completed", "{깨진"),
                             ("completed", '{"bios": "소개"}'), ("completed", '{"bios": [1]}'), ("completed", "[]")):
            with self.subTest(status=status, text=text):
                self.create.return_value.status = status
                self.create.return_value.output_text = text
                self.assertEqual(generate_store_bios("바다수산"), [])


if __name__ == "__main__":
    unittest.main()
