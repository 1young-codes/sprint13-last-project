import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from models.generative_ai.llm.product_captions import generate_product_captions


PRODUCT = "도미입니다. 제철이에요.\n\n당일 조업했습니다. 찜으로 좋아요.\n\n한 접시에 담아 보세요. 나눠 드세요.\n\n손님이 오시나요? 도미찜을 추천해요."


class ProductCaptionsTest(unittest.TestCase):
    @patch.dict(os.environ, clear=True)
    @patch("models.generative_ai.llm.product_captions.OpenAI")
    def test_writes_then_reviews_both_captions_before_adding_price(self, openai):
        inputs = {
            "product_name": "도미",
            "unit": "kg",
            "price_krw": 25000,
            "usage_example": "도미찜",
            "notes": "제철 도미, 당일 조업, 원기 회복, 건강한 한 끼",
        }
        model_captions = {
            "product_caption": PRODUCT,
            "usage_caption": "기운이 빠지는 날, 따뜻한 도미찜에 쪽파를 올려 든든한 저녁을 즐겨 보세요.",
        }
        create = openai.return_value.__enter__.return_value.responses.create
        create.return_value.status = "completed"
        create.return_value.output_text = json.dumps(model_captions, ensure_ascii=False)

        captions = generate_product_captions(**inputs)

        self.assertEqual(
            captions,
            {
                "product_caption": model_captions["product_caption"] + "\n1kg당 25,000원",
                "usage_caption": model_captions["usage_caption"],
            },
        )
        for field in ("product_caption", "usage_caption"):
            self.assertIsInstance(captions[field], str)
            self.assertTrue(captions[field].strip())
        self.assertEqual(create.call_count, 2)
        request, review = (call.kwargs for call in create.call_args_list)
        self.assertEqual(json.loads(review["input"])["draft"], model_captions)
        self.assertIn("최종 교정", review["instructions"])
        self.assertEqual(request["model"], "gpt-6.1-terra")
        self.assertNotIn("reasoning", request)
        prompt = Path(__file__).resolve().parents[1] / "prompts" / "product_captions.md"
        self.assertTrue(request["instructions"].startswith(prompt.read_text(encoding="utf-8")))
        self.assertEqual(json.loads(request["input"]), {k: v for k, v in inputs.items() if k not in ("unit", "price_krw")})
        self.assertNotIn("unit", json.loads(review["input"]))
        self.assertNotIn("price_krw", json.loads(review["input"]))
        self.assertCountEqual(
            request["text"]["format"]["schema"]["required"],
            ["product_caption", "usage_caption"],
        )

    @patch.dict(os.environ, clear=True)
    @patch("models.generative_ai.llm.product_captions.OpenAI")
    def test_forwards_model_and_effort_overrides(self, openai):
        create = openai.return_value.__enter__.return_value.responses.create
        create.return_value.status = "completed"
        create.return_value.output_text = json.dumps(
            {"product_caption": PRODUCT, "usage_caption": "저녁에 도미찜을 즐겨 보세요."}
        )
        for settings, model, effort in (
            ({"OPENAI_CAPTION_MODEL": " custom-caption-model "}, "custom-caption-model", ""),
            ({"OPENAI_CAPTION_REASONING_EFFORT": "low"}, "gpt-6.1-terra", "low"),
            (
                {
                    "OPENAI_CAPTION_MODEL": "gpt-6.1-terra",
                    "OPENAI_CAPTION_REASONING_EFFORT": " none ",
                },
                "gpt-6.1-terra",
                "none",
            ),
        ):
            with self.subTest(settings=settings), patch.dict(os.environ, settings):
                create.reset_mock()
                captions = generate_product_captions("도미", "kg", 25000, "도미찜")
                self.assertEqual(create.call_count, 2)
                request = create.call_args.kwargs
                for call in create.call_args_list:
                    self.assertEqual(call.kwargs["model"], model)
                if effort:
                    self.assertEqual(request["reasoning"], {"effort": effort})
                else:
                    self.assertNotIn("reasoning", request)
                self.assertEqual(set(captions), {"product_caption", "usage_caption"})

    @patch("models.generative_ai.llm.product_captions.OpenAI")
    def test_preserves_free_form_unit_and_allows_omitting_notes(self, openai):
        create = openai.return_value.__enter__.return_value.responses.create
        create.return_value.status = "completed"
        create.return_value.output_text = json.dumps(
            {"product_caption": "버터 스콘입니다.", "usage_caption": "주말 브런치에 곁들여 보세요."}
        )

        captions = generate_product_captions("스콘", "6개입 한 상자", 18000, "주말 브런치", tone="한 줄로")

        self.assertEqual(captions["product_caption"], "버터 스콘입니다.\n6개입 한 상자당 18,000원")
        self.assertEqual(json.loads(create.call_args.kwargs["input"])["notes"], "")

    @patch("models.generative_ai.llm.product_captions.OpenAI")
    def test_rejects_invalid_input_before_opening_client(self, openai):
        inputs = dict(product_name="도미", unit="kg", price_krw=25000, usage_example="도미찜")
        for field, value in (
            ("product_name", " "),
            ("unit", ""),
            ("usage_example", "\t"),
            ("price_krw", 0),
            ("price_krw", -1),
            ("price_krw", True),
            ("price_krw", 25000.0),
            ("price_krw", "25000"),
        ):
            with self.subTest(field=field, value=value):
                with self.assertRaisesRegex(ValueError, field):
                    generate_product_captions(**(inputs | {field: value}))
        openai.assert_not_called()

    @patch("models.generative_ai.llm.product_captions.OpenAI")
    def test_rejects_empty_missing_or_non_string_caption(self, openai):
        create = openai.return_value.__enter__.return_value.responses.create
        create.return_value.status = "completed"
        for payload, field in (
            ({"product_caption": " ", "usage_caption": "활용 예시"}, "product_caption"),
            ({"product_caption": "상품 소개"}, "usage_caption"),
            ({"product_caption": "상품 소개", "usage_caption": 3}, "usage_caption"),
        ):
            with self.subTest(payload=payload):
                create.return_value.output_text = json.dumps(payload)
                with self.assertRaisesRegex(ValueError, field):
                    generate_product_captions("도미", "kg", 25000, "도미찜")
