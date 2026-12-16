import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from openai import OpenAIError

from models.generative_ai.llm.product_captions import generate_product_captions, rewrite_product_captions


PRODUCT = (
    "오늘 저녁은 도미로 어떠세요? 🐟 여럿이 드시기 좋아요.\n\n"
    "지금이 제철입니다. 당일 조업한 도미예요.\n\n"
    "도미찜으로 드셔 보세요. 가운데 놓고 나눠 드세요.\n\n"
    "손님상에도 어울려요. 이번에는 도미로 차려 보세요."
)


class RewriteProductCaptionsTest(unittest.TestCase):
    def setUp(self):
        openai_patch = patch("models.generative_ai.llm.product_captions.OpenAI")
        self.openai = openai_patch.start()
        self.addCleanup(openai_patch.stop)
        self.create = self.openai.return_value.__enter__.return_value.responses.create
        self.create.return_value.status = "completed"
        self.product = ("도미", "kg", 25000, "도미찜", "제철, 당일 조업")

    def set_response(self, **captions):
        self.create.return_value.output_text = json.dumps(captions, ensure_ascii=False)

    def test_regenerates_only_product_for_missing_sentences_or_paragraphs(self):
        for invalid in (PRODUCT.replace("\n\n", "\n"), PRODUCT.replace("여럿이 드시기 좋아요.", "🐟!!!"),
                        PRODUCT.replace("지금이 제철입니다.", "1.5kg")):
            with self.subTest(invalid=invalid):
                self.create.reset_mock()
                bad = {"product_caption": invalid, "usage_caption": "도미찜입니다."}
                corrected = PRODUCT.replace("지금이 제철입니다.", "1.5kg입니다.") if "1.5" in invalid else PRODUCT
                self.create.side_effect = [
                    SimpleNamespace(status="completed", output_text=json.dumps(reply))
                    for reply in (bad, bad, {"product_caption": corrected})
                ]
                out = generate_product_captions(*self.product)
                self.assertEqual(self.create.call_count, 3)
                self.assertEqual(out["product_caption"], corrected + "\n1kg당 25,000원")
                self.assertEqual(out["usage_caption"], bad["usage_caption"])
                self.assertEqual(self.create.call_args.kwargs["text"]["format"]["schema"]["required"], ["product_caption"])

    def test_rejects_short_retry_and_honors_explicit_short_requests(self):
        self.set_response(product_caption="도미입니다.", usage_caption="도미찜입니다.")
        for request in ("", "짧게 말고 길게", "8문장으로"):
            self.create.reset_mock()
            with self.assertRaisesRegex(ValueError, "8문장"):
                rewrite_product_captions(*self.product, target="product_photo", revision_request=request)
            self.assertEqual(self.create.call_count, 3)
        for request in ("더 짧게", "한 줄로", "3문장 이내"):
            out = rewrite_product_captions(*self.product, target="product_photo", revision_request=request)
            self.assertEqual(out["product_caption"], "도미입니다.\n1kg당 25,000원")
        generate_product_captions(*self.product, tone="짧게")
        generate_product_captions(*self.product[:4], notes="두 문장으로")

    def test_tone_reaches_both_requests_and_revision_is_separate(self):
        text = PRODUCT
        self.set_response(product_caption=text + "\n1kg당 25,000원", usage_caption="도미찜을 준비해 보세요!")
        initial = generate_product_captions(*self.product, tone=" 밝고 활기차게 ")
        self.assertEqual(initial["product_caption"], text + "\n1kg당 25,000원")
        self.assertEqual(json.loads(self.create.call_args.kwargs["input"])["tone"], "밝고 활기차게")
        rewrite_product_captions(*self.product, target="both", tone="밝고 활기차게",
                                 revision_request="차분하고 신뢰감 있게", current_captions=initial)
        sent = json.loads(self.create.call_args.kwargs["input"])
        self.assertEqual(sent["tone"], "밝고 활기차게")
        self.assertEqual(sent["revision_request"], "차분하고 신뢰감 있게")
        self.assertEqual(sent["current_captions"]["product_caption"], text)

    def test_review_can_restore_a_missing_selection_and_remove_a_slogan(self):
        self.create.side_effect = [
            SimpleNamespace(status="completed", output_text=json.dumps({
                "product_caption": "오늘의 주인공, 도미입니다.", "usage_caption": "찜으로 드세요."})),
            SimpleNamespace(status="completed", output_text=json.dumps({
                "product_caption": PRODUCT, "usage_caption": "도미찜으로 드세요."})),
        ]
        result = generate_product_captions(*self.product, usage_selections=["도미찜"], tone="단골처럼")
        self.assertEqual(result["product_caption"], PRODUCT + "\n1kg당 25,000원")
        self.assertEqual(result["usage_caption"], "도미찜으로 드세요.")
        for call in self.create.call_args_list:
            self.assertIn("단골에게 말하듯", call.kwargs["instructions"])
            self.assertNotIn("밝고 활기찬 말투", call.kwargs["instructions"])

    def test_review_failure_or_lost_details_preserve_valid_draft(self):
        draft = {"product_caption": PRODUCT, "usage_caption": "도미찜은 10분 익혀요."}
        for outcome in (OpenAIError("연결 실패"), {"product_caption": "도미입니다.", "usage_caption": "도미찜은 10초 익혀요."},
                        {"product_caption": draft["product_caption"], "usage_caption": "찜은 10분 익혀요."},
                        {"product_caption": "오늘의 주인공, 제철 도미입니다.", "usage_caption": draft["usage_caption"]}):
            with self.subTest(outcome=outcome):
                self.create.side_effect = [
                    SimpleNamespace(status="completed", output_text=json.dumps(draft)),
                    outcome if isinstance(outcome, Exception) else
                    SimpleNamespace(status="completed", output_text=json.dumps(outcome)),
                ]
                result = generate_product_captions(*self.product, usage_selections=["도미찜"])
                self.assertEqual(result["usage_caption"], draft["usage_caption"])
                self.assertEqual(result["product_caption"], draft["product_caption"] + "\n1kg당 25,000원")

    def test_revision_tone_overrides_saved_tone_but_length_only_keeps_it(self):
        self.set_response(product_caption=PRODUCT)
        for request, marker in [("신뢰감 있게", "차분하고 신뢰감"), ("더 짧게", "밝고 활기찬 말투")]:
            rewrite_product_captions(*self.product, tone="밝게", revision_request=request, target="product_photo")
            self.assertIn(marker, self.create.call_args.kwargs["instructions"])

    def test_style_uses_only_requested_examples(self):
        self.set_response(product_caption=PRODUCT, usage_caption="도미찜을 권합니다.")
        styles = {"밝고 활기차게": "밝고 활기찬 말투", "단골처럼": "단골에게 말하듯",
                  "차분하게": "차분하고 신뢰감", "간결하게": "담백한 말투", "": "자연스러운 가게 말투"}
        for tone, marker in styles.items():
            self.create.reset_mock()
            generate_product_captions(*self.product, tone=tone)
            self.assertEqual(self.create.call_count, 2)
            for call in self.create.call_args_list:
                instructions = call.kwargs["instructions"]
                self.assertEqual([s for s in styles.values() if s in instructions], [marker])

    def test_rewrites_only_product_without_revision(self):
        self.set_response(product_caption=PRODUCT)
        result = rewrite_product_captions(*self.product, target="product_photo")
        self.assertEqual(result, {"product_caption": PRODUCT + "\n1kg당 25,000원"})
        self.assertEqual(self.create.call_count, 2)
        request = self.create.call_args_list[0].kwargs
        self.assertEqual(request["text"]["format"]["schema"]["required"], ["product_caption"])
        self.assertEqual(json.loads(request["input"])["revision_request"], "")

    def test_shortens_only_usage_with_current_draft_and_confirmed_use(self):
        current = {"usage_caption": "저녁에는 따뜻한 도미찜을 밥과 함께 내어 든든하게 즐겨 보세요."}
        self.set_response(usage_caption="저녁에 따뜻한 도미찜을 내어 보세요.")
        result = rewrite_product_captions(
            *self.product, target="usage_example", revision_request="더 짧게", current_captions=current
        )
        self.assertEqual(result, {"usage_caption": "저녁에 따뜻한 도미찜을 내어 보세요."})
        self.assertEqual(self.create.call_count, 2)
        request = self.create.call_args_list[0].kwargs
        self.assertEqual(request["text"]["format"]["schema"]["required"], ["usage_caption"])
        self.assertIn("# Rewrite Mode", request["instructions"])
        self.assertEqual(json.loads(request["input"]), {
            "product_name": "도미",
            "usage_example": "도미찜",
            "notes": "제철, 당일 조업",
            "target": "usage_example",
            "revision_request": "더 짧게",
            "current_captions": current,
        })

    def test_removes_price_from_draft_and_rewritten_product_caption(self):
        body = PRODUCT
        price = "1kg당 25,000원"
        for model_caption in (body, f"{body}\n{price}", f"{body}\n{price}\n\n{price}\n"):
            with self.subTest(model_caption=model_caption):
                draft = f"{body}\n{price}"
                self.set_response(product_caption=model_caption)

                result = rewrite_product_captions(
                    *self.product, target="product_photo", current_captions={"product_caption": draft}
                )

                self.assertEqual(result, {"product_caption": f"{body}\n{price}"})
                request = json.loads(self.create.call_args.kwargs["input"])
                self.assertEqual(request["current_captions"], {"product_caption": body})

    def test_preserves_drafts_without_exact_trailing_price_line(self):
        for body in (
            "제철 도미입니다.",
            "제철 도미입니다.\n1kg당 25,000원\n당일 조업했습니다.",
            "제철 도미입니다.\n예상 가격은 1kg당 25,000원입니다.",
        ):
            with self.subTest(body=body):
                self.set_response(product_caption=body)

                result = rewrite_product_captions(
                    *self.product, target="product_photo", revision_request="짧게", current_captions={"product_caption": body}
                )

                request = json.loads(self.create.call_args.kwargs["input"])
                self.assertEqual(request["current_captions"], {"product_caption": body})
                self.assertEqual(result["product_caption"], f"{body}\n1kg당 25,000원")

    def test_rewrites_both_with_price_line_only_on_product_caption(self):
        product_body = PRODUCT
        usage_body = "따뜻한 도미찜을 내어 보세요."
        price = "한 마리당 25,000원"
        stored_product = f"{product_body}\r\n{price}"
        current = {"product_caption": stored_product, "usage_caption": usage_body}
        self.set_response(product_caption=stored_product, usage_caption=usage_body)

        result = rewrite_product_captions(
            "도미", "한 마리", 25000, "도미찜", target="both", current_captions=current
        )

        self.assertEqual(result, {"product_caption": f"{product_body}\n{price}", "usage_caption": usage_body})
        request = json.loads(self.create.call_args.kwargs["input"])
        self.assertEqual(request["current_captions"], {"product_caption": product_body, "usage_caption": usage_body})
        self.assertEqual(current["product_caption"], stored_product)

    def test_rejects_product_response_containing_only_price(self):
        self.set_response(product_caption="1kg당 25,000원")

        with self.assertRaisesRegex(ValueError, "product_caption"):
            rewrite_product_captions(*self.product, target="product_photo")

    def test_rewrites_both_with_one_common_revision(self):
        self.set_response(product_caption=PRODUCT, usage_caption="저녁에는 도미찜을 내어 보세요.")
        result = rewrite_product_captions(*self.product, target="both", revision_request="담백한 말투로")
        self.assertEqual(set(result), {"product_caption", "usage_caption"})
        self.assertEqual(self.create.call_count, 2)
        request = self.create.call_args_list[0].kwargs
        self.assertEqual(request["text"]["format"]["schema"]["required"], list(result))
        self.assertEqual(json.loads(request["input"])["revision_request"], "담백한 말투로")

    def test_rejects_invalid_target_before_calling_model(self):
        with self.assertRaisesRegex(ValueError, "target"):
            rewrite_product_captions(*self.product, target="product_caption")
        self.openai.assert_not_called()

    def test_accepts_spacing_differences_without_changing_input_or_output(self):
        for target in ("usage_example", "both"):
            for menu, generated_menu in (("도미찜", "도미 찜"), ("도미 찜", "도미찜")):
                with self.subTest(target=target, menu=menu, generated_menu=generated_menu):
                    caption = f"저녁에는 {generated_menu}을 내어 보세요."
                    response = {"usage_caption": caption}
                    if target == "both":
                        response["product_caption"] = PRODUCT
                    self.set_response(**response)

                    result = rewrite_product_captions("도미", "kg", 25000, menu, target=target)

                    self.assertEqual(result["usage_caption"], caption)
                    self.assertEqual(json.loads(self.create.call_args.kwargs["input"])["usage_example"], menu)

    def test_rejects_changed_or_missing_confirmed_use_for_either_target(self):
        for target in ("usage_example", "both"):
            for caption in ("도미구이를 즐기세요.", "저녁에 밥과 함께 즐기세요."):
                with self.subTest(target=target, caption=caption):
                    response = {"usage_caption": caption}
                    if target == "both":
                        response["product_caption"] = PRODUCT
                    self.set_response(**response)

                    with self.assertRaisesRegex(ValueError, "확정한 활용 예시"):
                        rewrite_product_captions(*self.product, target=target)

    def test_accepts_all_confirmed_uses_in_natural_prose(self):
        for target in ("usage_example", "both"):
            for uses, caption in (
                ("회, 구이", "회로 즐기거나 노릇하게 구이로 올려 보세요."),
                ("회·초밥", "회와 초밥으로 즐겨 보세요."),
                ("회，，도미 찜、", "도미찜과 회로 즐겨 보세요."),
            ):
                with self.subTest(target=target, uses=uses):
                    self.set_response(product_caption=PRODUCT, usage_caption=caption)

                    result = rewrite_product_captions("도미", "kg", 25000, uses, target=target)

                    self.assertEqual(result["usage_caption"], caption)
                    self.assertEqual(json.loads(self.create.call_args.kwargs["input"])["usage_example"], uses)
                    expected_keys = {"usage_caption"} if target == "usage_example" else {
                        "product_caption", "usage_caption"
                    }
                    self.assertEqual(set(result), expected_keys)

    def test_rejects_partial_or_empty_confirmed_use_list(self):
        for target in ("usage_example", "both"):
            for uses in ("회, 구이", "회·초밥", ",， 、·"):
                with self.subTest(target=target, uses=uses):
                    self.set_response(product_caption=PRODUCT, usage_caption="회로 즐겨 보세요.")

                    with self.assertRaisesRegex(ValueError, "확정한 활용 예시"):
                        rewrite_product_captions("도미", "kg", 25000, uses, target=target)

    def test_generation_and_rewrite_keep_explicit_usage_types(self):
        for generate, options in (
            (generate_product_captions, {}),
            (rewrite_product_captions, {"target": "usage_example", "revision_request": "조금 더 짧게"}),
            (rewrite_product_captions, {"target": "both"}),
        ):
            for product, selections, note, caption in (
                (
                    "깜빠뉴",
                    [],
                    "버터를 발라 먹거나, 그대로 에어후라이기에 5분 돌려도 됨",
                    "버터를 발라 드시거나 그대로 에어프라이어에 5분간 데워 즐겨 보세요.",
                ),
                ("도미", ["도미찜"], "", "따뜻한 도미 찜으로 즐겨 보세요."),
                ("도미", ["회", "구이"], "", "회나 구이로 즐겨 보세요."),
                ("도미", ["회·초밥"], "", "회나 초밥으로 즐겨 보세요."),
                (
                    "도자기 트레이",
                    [],
                    "현관에 두고 열쇠 담는 용도",
                    "현관에 두고 열쇠를 담아 보세요.",
                ),
                (
                    "깜빠뉴",
                    ["버터 토스트"],
                    "그대로, 에어후라이기에 5분 돌려도 됨",
                    "버터 토스트로 드시거나 그대로 에어프라이어에 5분간 데워 보세요.",
                ),
            ):
                with self.subTest(function=generate.__name__, options=options, product=product, selections=selections):
                    usage = ", ".join(part for part in [note, *selections] if part)
                    self.set_response(product_caption=PRODUCT.replace("도미", product), usage_caption=caption)

                    result = generate(
                        product, "한 개", 6500, usage, usage_selections=selections, usage_note=note, **options
                    )

                    self.assertEqual(result["usage_caption"], caption)
                    request = json.loads(self.create.call_args.kwargs["input"])
                    self.assertEqual(request["usage_example"], usage)
                    self.assertEqual(request["usage_selections"], selections)
                    self.assertEqual(request["usage_note"], note)

    def test_first_generation_rejects_a_paraphrase_of_the_selected_label(self):
        self.set_response(product_caption="깜빠뉴입니다.", usage_caption="늦은 아침 식사로 즐겨 보세요.")

        with self.assertRaisesRegex(ValueError, "확정한 활용 예시"):
            generate_product_captions("깜빠뉴", "한 개", 6500, "브런치", usage_selections=["브런치"])

        self.assertEqual(self.create.call_count, 2)

    def test_generation_and_rewrite_reject_each_missing_part_of_a_grouped_label(self):
        for generate, options in (
            (generate_product_captions, {}),
            (rewrite_product_captions, {"target": "usage_example"}),
            (rewrite_product_captions, {"target": "both"}),
        ):
            for caption in ("회로 즐겨 보세요.", "초밥으로 즐겨 보세요."):
                with self.subTest(function=generate.__name__, options=options, caption=caption):
                    self.set_response(product_caption="도미입니다.", usage_caption=caption)

                    with self.assertRaisesRegex(ValueError, "확정한 활용 예시"):
                        generate("도미", "kg", 25000, "회·초밥", usage_selections=["회·초밥"], **options)

    def test_missing_selection_fails_even_when_usage_note_is_preserved(self):
        self.set_response(product_caption="도미입니다.", usage_caption="회로 드시거나 소금을 조금 곁들여 보세요.")
        for generate, options in (
            (generate_product_captions, {}),
            (rewrite_product_captions, {"target": "usage_example"}),
            (rewrite_product_captions, {"target": "both"}),
        ):
            with self.subTest(function=generate.__name__, options=options):
                with self.assertRaisesRegex(ValueError, "확정한 활용 예시"):
                    generate(
                        "도미", "kg", 25000, "회, 구이, 소금을 조금 곁들임",
                        usage_selections=["회", "구이"], usage_note="소금을 조금 곁들임", **options,
                    )

    def test_propagates_model_call_failure(self):
        error = OpenAIError("model unavailable")
        self.create.side_effect = error
        with self.assertRaises(OpenAIError) as raised:
            rewrite_product_captions(*self.product, target="both")
        self.assertIs(raised.exception, error)

    def test_rejects_invalid_or_partial_model_response(self):
        for status, output in (
            ("incomplete", "{}"),
            ("completed", ""),
            ("completed", "not JSON"),
            ("completed", "[]"),
            ("completed", '{"product_caption": "제철 도미입니다."}'),
            ("completed", '{"product_caption": "제철 도미입니다.", "usage_caption": " "}'),
            ("completed", '{"product_caption": "제철 도미입니다.", "usage_caption": "도미구이를 즐기세요."}'),
        ):
            with self.subTest(status=status, output=output):
                self.create.return_value.status = status
                self.create.return_value.output_text = output
                with self.assertRaises(ValueError):
                    rewrite_product_captions(*self.product, target="both")
