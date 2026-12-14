"""광고 시안을 보며 다음 편집을 고르는 화면 없는 실행기입니다."""

import argparse
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
import shutil

from PIL import Image, ImageOps

from .art_direction import THEMES
from .creative_brief import ask_stage, required_text
from .layers import load_layout, load_settings, save_layout, to_float
from .scene_ad import make_scene_ad, rendered_text_bounds
from .staging import STAGED_IDENTITY, check_staged_identity
from .studio_edits import edit_version, foreground_mask
from .studio_formats import FORMATS, FormatPhotoIssue, adapt_format, fill_margin, rebuild_format
from .studio_guides import START_GUIDES, find_actions
from .viewpoint import available_viewpoints


START = """Choose how to start one Korean product poster. Select one route from routes.
The first image shows the product. Remaining images are optional composition references.
Use the product facts and the owner's idea. Describe the items actually visible. A broad product name does not
show that other varieties, variants or components are included. Keep recommendations about the photograph and
layout, and leave the exact product identity and offer to the supplied data.
JSON keys: route, instruction (specific creative suggestion), reason (Korean)."""

LOOK = """Look at the real poster images. The first image shows the source product. Then see the posters in
version_order, followed by those same posters at phone-feed size from left to right. Any images after the
phone preview are design references. In a paired phone preview, the narrow gap separates the two posters.
Pick the better actual poster when there are two, and name the single most consequential visible
problem of the chosen version. First check the actual product, count, shape, and whether displayed use is
physically believable, including how the parts are held or supported. required_copy contains the exact strings
used by the text renderer. Use it when similar Hangul glyphs are ambiguous in the preview. Judge visible cropping,
overlap, contrast and any stray text baked into the photograph. For a legibility defect, name the actual obstruction
or missing strokes in the full poster, rather than proposing an alternate transcription of the rendered words.
Product facts are background evidence. Omitted optional product facts such as volume or weight are allowed
unless the poster makes a misleading offer. Then inspect visual focus, visual idea, the scale and hierarchy of
the headline, and how the photo and type relate. Evaluate the poster against the remaining design references.
Use any supplied theme guides. Identify the actual visible line, action, light, or scale that leads the eye
between the image and the headline. Empty margin and legible copy beside a product are insufficient if the
image does not show the message. Classify a missing photographic idea as scene, and a weak reading path as layout.
For ready, name the visible treatment in observation and explain how it makes this particular selling point
more noticeable than in a standard catalog photo with the same words. Look for an actual use moment, a
deliberate crop or angle, directed lighting that singles out a detail, or type that interacts with a specific
shape or motion in the photo. Allow restrained minimal designs when the treatment is visible and purposeful.
A centered product, aligned type and recognizable details can all be present in a catalog image. Classify
scene if the shot could be swapped for a standard product photo without weakening the idea. Classify layout
if the shot shows the idea but the type and spacing flatten it into disconnected information.
An unexplained photo seam or empty strip that separates the headline from the detail it describes is a layout
problem even when the photography is effective and the left and right areas look clean on their own.
If idea requires a visible edit to an existing poster, check that the chosen version actually shows it before
returning ready. Use photo_boxes to locate the photograph on each full canvas. A large flat area outside a
good photograph is a layout defect when it has no role in the intended reading path. A visually strong
product or a readable headline does not satisfy a requested composition change on its own.
When compare_offer_panel is true, the two posters reuse the same photograph and wording. Compare how each
uses its surface, leads from the headline to the subject and then to the offer, and protects the photographed
detail. Look for a quiet place for the offer within the image in the reframed version. Keep a separate panel
when it gives the reading path a clearer structure, avoids a distracting crop or background, or fulfills the
owner's request. Name a visible difference between the two in observation.
Use the phone preview to read it as a shopper seeing the whole poster. Check whether the product name and price can be
spotted and read as related information after the first glance. Report typography if either is visually lost
or the price reads like a detached footnote. A supporting price can be smaller than the headline.
Do not approve based on legibility alone. Give no score. Return JSON with version (from version_order),
finding (one of ready, typography, layout, distraction, product, scene), and observation (a concrete Korean sentence).
Use ready when the poster could serve this campaign as seen."""

CAMPAIGN_CHECK = """Recheck the candidate against the actual source product and any design references.
Image order: source product, finished candidate, candidate photograph without type, candidate at phone-feed size,
then the enlarged offer panel if offer_panel is supplied, then the pre-shoot composition if has_source_study
is true, then reference posters. The source study shows
the planned subject placement on a flat background with draft lettering. If staging_intent exists, the study
uses actual source components in a new arrangement. Check that the moved component appears only once at its
new location, with plausible contact and shadow. Report product_mismatch if the count changed, or catalog if
the original arrangement survived without a new idea. Judge the treatment and layout separately.
If there are reference posters, name one visible treatment that makes a reference's message work. Compare the
candidate's execution at that level, allowing for its own category and mood. First compare the raw source, the source study if available,
and the new photograph. Imagine the original subject, resized and placed at the candidate's scale, replacing
the new shot. If that substitution would make substantially the same visual point, report catalog.
Report product_mismatch if the new shot materially changes the item's identity, included parts, or physically
plausible use. A visibly different point of view is allowed when the product stays recognizable.
Return the treatment actually visible using one key from treatments. Enlarging the entire unchanged subject,
changing the background tone, or making the same arrangement crisper counts as catalog. Detail framing must
give the advertised feature new prominence relative to the rest of the product, or reveal a useful view of it.
For other treatments, name the specific changed area, interaction, or contour and how it shows the message.
For photo_type, require a visible interaction between lettering or a graphic shape and a particular contour, action
or material that helps the headline express its idea. Standard alignment or a colored backing alone does not qualify.
If planned_effect exists, locate it in the rendered images. If it is missing, describe what appears in its place.
Treat the plan as a claim to verify against the pixels.
Allow quiet minimalism when the specific treatment adds a visual point that disappears in the substitution.
The phone preview contains only the poster at a smaller size. Trace the actual reading path from the headline and its photographic subject to the product
name and price. Identify how the text groups relate by their visible edges, alignment, spacing or a shared
element in the photograph. Use rendered_text_bounds (left, top, right, bottom percentages) to distinguish where
the ink really is from where its invisible box ends. An intentional offset can lead the eye. Flag an arbitrary
offset that leaves the headline and offer floating as unrelated groups even when the artwork is effective.
If planned_layout is present, also return layout.connection as visible or missing. Locate the specific feature
in the photo and how the lettering draws attention to it through position, emphasis, or shape. A different
connection from the plan can work, including quiet negative space that draws attention to the detail. Shared
color or a shared margin alone cannot establish the relationship when the letters and the feature are far apart.
Name what actually connects them or what prevents the connection in layout.observation.
When offer_panel is supplied, inspect the enlarged region from the product through the photo edge to the name
and price. offer_panel_spacing compares the edge-to-offer gap with the height of an actual line of offer type.
Trace that intervening space. Describe the element in that space that joins the artwork to the offer, or name
what interrupts it. A rule, badge, or color accent confined to the offer groups the words with each other.
That device cannot also explain an empty region between the photo and the offer. Return layout.offer_connection
as detached when that intervening region is large and empty, even if layout.ready would otherwise be true.
A compact separate panel or a deliberate transition with a visible connection can be connected.
Check this independently of layout.ready.
Name the first focal point in the preview. If a high-contrast graphic housing secondary information steals the
first glance from the advertised feature, flag the hierarchy. An offer can lead when the campaign is about it.
Check any concrete requested edit in idea against the actual candidate, including the space outside photo_box.
Return layout.ready false if the requested composition change is still visibly missing.
Return JSON with reference_observation (one concrete Korean detail from a reference, or null without references), scene (treatment and
observation), and layout (ready boolean and observation). Each observation is a concrete Korean sentence.
State visible evidence for each separately. A strong photograph alone is insufficient to approve the layout."""

TREATMENTS = {
    "product_mismatch": "The shot materially changes the actual product, offer, or physically plausible use.",
    "catalog": "The same visual message survives replacing the shot with a resized source in the same placement.",
    "feature_framing": "A close-up or viewpoint makes the advertised detail substantially more prominent or visible.",
    "lighting": "Directed light, transmission or reflection reveals or singles out a specific selling detail.",
    "staging": "A credible action, setting, or arrangement shows a benefit or use absent from the source.",
    "photo_type": "Lettering or graphics interact with a distinct contour, movement or material to express the headline's idea.",
}

ACT = """Use the evidence in observation and the actual chosen poster (first image) to pick one action.
The second image is the source photo. Ground any framing or staging change in a specific feature visible there.
Use only a tool in actions and follow its guide. Choose the smallest change that can fix the visible issue.
When the finding is scene because a selling detail does not stand out, name the detail the next photograph must
show more clearly and how it should read. Let the framing step compare the whole and close views. Keep a full
view only when the owner requires it or the message depends on the complete shape, packaging or arrangement.
When the earlier photograph merely enlarged the original subject, describe what could actually change in angle,
light or placement to make the exact headline visible. If a full arrangement matters, keep it recognizable
while changing its angle, foreground-to-background depth, or the way it is lit or used.
When a specific change of camera height or side would reveal the selling detail, choose change_viewpoint if
offered. Select the direction relative to the source photo from camera_viewpoints. Use revise_scene for changes
to action, setting or light that do not need the camera to move around the subject.
When composing another clean shot or changing the angle alone would preserve the same catalog idea, use rebuild_campaign.
Choose one new design idea the photograph and headline can express together. Name the intended joint effect.
Read the earlier edits and what remained visible after each comparison. If moving or enlarging the words
left the same photo-and-copy disconnect, choose a different composition action or revise the photography
when available. Do not repeat an earlier edit that left the same issue.
When the photo works but a hard edge or empty strip separates it from the headline, use edit_composition.
Also use edit_composition when the headline and offer need to move together to repair their relationship to
the photo, or when a colored panel competes with the subject. Use edit_text for local fixes to individual blocks.
Use reframe_photo when the existing photograph would work larger and a flat region outside its frame is the
visible defect. Choose it over moving type alone when an outside panel disconnects the offer and needs to
shrink, or when the photo itself is too small within the poster.
Check design.boxes for placement limits:
the visible ink can occupy only part of a box, and text boxes cannot overlap.
Use the rendered text and foreground bounds to judge the visible gap after moving the headline. Both use left,
top, right, bottom percentages of the poster. Keep the supporting copy at a deliberate distance from the headline.
Keep the exact wording. Return JSON with action, arguments (an object with only the listed input keys),
and reason (Korean, briefly saying what will visibly change)."""

FINDINGS = {"ready", "typography", "layout", "distraction", "product", "scene"}
REVIEW_RULES = sha256((LOOK + CAMPAIGN_CHECK + STAGED_IDENTITY + json.dumps(TREATMENTS, sort_keys=True)).encode()).hexdigest()


def read_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def offer_panel_detail(poster, artwork, ink):
    if not {"product_name", "price"} <= ink.keys():
        return None
    left, top = artwork["x"], artwork["y"]
    right, bottom = left + artwork["w"], top + artwork["h"]
    width, height = poster.size
    context = min(poster.size) // 3
    minimum_panel = min(poster.size) / 8
    offer = [ink[role] for role in ("product_name", "price")]
    regions = (
        ("left", left, left - max(box[2] for box in offer) * width / 100,
         (0, 0, min(width, left + context), height)),
        ("top", top, top - max(box[3] for box in offer) * height / 100,
         (0, 0, width, min(height, top + context))),
        ("right", width - right, min(box[0] for box in offer) * width / 100 - right,
         (max(0, right - context), 0, width, height)),
        ("bottom", height - bottom, min(box[1] for box in offer) * height / 100 - bottom,
         (0, max(0, bottom - context), width, height)),
    )
    for side, depth, gap, crop in regions:
        if depth >= minimum_panel and gap >= 0:
            line_height = max((box[3] - box[1]) * height / 100 for box in offer)
            axis = width if side in ("left", "right") else height
            return side, poster.crop(crop), {"gap_px": round(gap), "line_height_px": round(line_height),
                                             "panel_percent": round(100 * depth / axis)}
    return None


def phone_preview(posters):
    tiles = [ImageOps.contain(poster, (360, 704), Image.Resampling.LANCZOS) for poster in posters]
    if len(tiles) == 1:
        return tiles[0]
    gap = 12
    sheet = Image.new("RGB", (sum(tile.width for tile in tiles) + gap * (len(tiles) - 1),
                               max(tile.height for tile in tiles)), "#222222")
    left = 0
    for tile in tiles:
        sheet.paste(tile, (left, (sheet.height - tile.height) // 2))
        left += tile.width + gap
    return sheet


def run_studio(photo, fields, idea, output, ai, generation=None, *, references=(), draft=None, mask_path=None,
               edit_limit=3, formats=(), notify=None, canvas_size=None):
    """canvas_size: 첫 시안의 (가로, 세로). 비율을 이미 맞춘 사진이면 그 크기를 넘기고 formats는 비워 둡니다."""
    if (not isinstance(fields, dict) or not isinstance(fields.get("product_name"), str)
            or not fields["product_name"].strip() or type(fields.get("price_krw")) is not int or fields["price_krw"] < 0):
        raise ValueError("상품명과 원 단위 가격을 입력하세요")
    if edit_limit < 0 or (draft is None and generation is None) or (mask_path is not None and draft is None):
        raise ValueError("시안, 생성 기능 또는 수정 횟수 설정을 확인하세요")
    if set(formats) - FORMATS.keys():
        raise ValueError("지원하지 않는 게시 규격입니다")
    source_version = None
    pending_review = None
    if draft is not None:
        source_version = load_layout(draft)
        if source_version.get("preview") or source_version.get("fields") != fields:
            raise ValueError("같은 상품의 완성 시안을 사용하세요")
        actual = {item["role"]: item["text"] for item in source_version["texts"]}
        expected = {"product_name": fields["product_name"], "price": f"{fields['price_krw']:,}원"}
        if "headline" in fields:
            expected["headline"] = required_text(fields, "headline", "확정 문구")
        if any(actual.get(role) != text for role, text in expected.items()):
            raise ValueError("시안의 상품명, 가격 또는 확정 문구가 입력과 다릅니다")
        saved_review = source_version.get("pending_review")
        if (isinstance(saved_review, dict) and isinstance(saved_review.get("finding"), str)
                and saved_review["finding"] in FINDINGS and saved_review["finding"] != "ready"
                and isinstance(saved_review.get("observation"), str) and saved_review["observation"].strip()
                and saved_review.get("rules_hash") == REVIEW_RULES
                and saved_review.get("image_hash") == sha256((draft / "ad.png").read_bytes()).hexdigest()):
            pending_review = saved_review
    output.mkdir(parents=True, exist_ok=False)
    versions = output / "versions"
    versions.mkdir()

    def record(step, **data):
        event = {"step": step, **data}
        with (output / "events.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(event, ensure_ascii=False) + "\n")
        if notify:
            notify(event)

    current = "v01"
    first = versions / current
    sources = [to_float(image) for image in references]
    camera_viewpoints = available_viewpoints() if generation is not None and edit_limit else {}

    def assess_campaign(name, poster, required_copy):
        selected = versions / name
        candidate = load_layout(selected)
        scene = read_image(selected / candidate["artwork"]["file"])
        ink = rendered_text_bounds(candidate, selected)
        panel = offer_panel_detail(poster, candidate["artwork"], ink)
        pre_shoot = selected / "composition.png"
        study = [to_float(read_image(pre_shoot))] if pre_shoot.is_file() else []
        revision = candidate.get("revision", {})
        planned_layout = revision.get("layout_device")
        if revision.get("staged_piece_box") is not None:
            match, observation = check_staged_identity(ai, selected, candidate, scene)
            record("staged_identity", version=name, match=match, observation=observation)
            if not match:
                return "product", observation
        check = ask_stage(ai, "studio_campaign_check", CAMPAIGN_CHECK, {
            "required_copy": required_copy, "rendered_text_bounds": ink,
            "idea": idea, "photo_box": candidate["design"].get("artwork_box"),
            "has_source_study": bool(study), "treatments": TREATMENTS,
            "planned_effect": revision.get("visible_result"), "staging_intent": revision.get("staging_intent"),
            "planned_layout": planned_layout,
            **({"offer_panel": panel[0], "offer_panel_spacing": panel[2]} if panel else {}),
        }, [to_float(photo), to_float(poster), to_float(scene), to_float(phone_preview([poster])),
            *([to_float(panel[1])] if panel else []), *study, *sources])
        scene_review, layout_review = check.get("scene"), check.get("layout")
        treatment = scene_review.get("treatment") if isinstance(scene_review, dict) else None
        if (not isinstance(treatment, str) or treatment not in TREATMENTS
                or not isinstance(layout_review, dict) or type(layout_review.get("ready")) is not bool):
            raise ValueError("참고 포스터와 비교한 결과를 확인하지 못했습니다")
        connection = layout_review.get("connection")
        if planned_layout and connection not in ("visible", "missing"):
            raise ValueError("사진과 문구의 관계를 확인하지 못했습니다")
        offer_connection = layout_review.get("offer_connection") if panel else None
        if panel and offer_connection not in ("connected", "detached"):
            raise ValueError("사진과 사진 밖의 판매 정보가 이어지는지 확인하지 못했습니다")
        photo_evidence = required_text(scene_review, "observation", "참고 포스터 비교")
        layout_evidence = required_text(layout_review, "observation", "참고 포스터 비교")
        finding = {"product_mismatch": "product", "catalog": "scene"}.get(treatment)
        if finding is None:
            connected = (not planned_layout or connection == "visible") and offer_connection != "detached"
            finding = "ready" if layout_review["ready"] and connected else "layout"
        observation = {"product": photo_evidence, "scene": photo_evidence, "layout": layout_evidence,
                       "ready": f"{photo_evidence} {layout_evidence}"}[finding]
        record("campaign_check", version=name, finding=finding, observation=observation, treatment=treatment,
               scene_observation=photo_evidence, layout_observation=layout_evidence,
               reference_observation=required_text(check, "reference_observation", "참고 포스터 비교") if sources else None,
               **({"offer_connection": offer_connection, "offer_panel_spacing": panel[2]} if panel else {}),
               **({"layout_connection": connection} if planned_layout else {}))
        return finding, observation

    record("product", product_name=fields["product_name"], price_krw=fields["price_krw"])
    if source_version is not None:
        shutil.copytree(draft, first)
        if mask_path is not None:
            artwork = source_version["artwork"]
            with Image.open(mask_path) as mask:
                mask = ImageOps.fit(mask.convert("L"), (artwork["w"], artwork["h"]), Image.Resampling.NEAREST)
                mask.save(first / "foreground.png")
    else:
        routes = {name: guide for name, guide in START_GUIDES.items() if sources or name != "reference_poster"}
        start = ask_stage(ai, "studio_start", START, {"fields": fields, "idea": idea, "routes": routes},
                          [to_float(photo), *sources])
        route = start.get("route")
        if not isinstance(route, str) or route not in routes:
            raise ValueError("광고를 시작할 작업을 고르지 못했습니다")
        instruction = required_text(start, "instruction", "광고 시작")
        record("start", route=route, reason=required_text(start, "reason", "광고 시작"), instruction=instruction)
        make_scene_ad(photo, fields, idea, generation() | {"ai": ai}, first, references=references,
                      start_direction=f"{routes[route]} {instruction}", canvas_size=canvas_size)
    record("poster", version=current, image=(first / "ad.png").relative_to(output).as_posix())

    pending = None
    attempts = []
    observation = ""
    last_failure = None
    reframe_attempted = False
    for turn in range(edit_limit + 1):
        order = [current, pending] if pending else [current]
        compare_offer_panel = pending and attempts[-1].get("compare_offer_panel", False)
        posters = [read_image(versions / name / "ad.png") for name in order]
        pictures = {name: to_float(poster) for name, poster in zip(order, posters, strict=True)}
        edition = load_layout(versions / current)
        required_copy = {text["role"]: text["text"] for text in edition["texts"]}
        directions = {}
        photo_boxes = {}
        for name in order:
            version = edition if name == current else load_layout(versions / name)
            photo_boxes[name] = version["design"].get("artwork_box")
            direction = version.get("art_direction_plan")
            if direction and direction.get("theme") in THEMES:
                directions[name] = direction | {"review_guide": THEMES[direction["theme"]]["review"]}
        if turn == 0 and pending_review:
            review = pending_review | {"version": current}
            record("resume_review", version=current, finding=review["finding"], observation=review["observation"])
        else:
            review = ask_stage(ai, "studio_look", LOOK, {"product_facts": fields, "required_copy": required_copy,
                                                       "idea": idea, "version_order": order, "art_directions": directions,
                                                       "photo_boxes": photo_boxes,
                                                       **({"compare_offer_panel": True} if compare_offer_panel else {})},
                               [to_float(photo), *pictures.values(), to_float(phone_preview(posters)), *sources])
        visible = review.get("version")
        finding = review.get("finding")
        if visible not in order or not isinstance(finding, str) or finding not in FINDINGS:
            raise ValueError("비교할 시안이나 수정 이유를 확인하지 못했습니다")
        observation = required_text(review, "observation", "시안 검토")
        if finding == "ready":
            finding, observation = assess_campaign(visible, posters[order.index(visible)], required_copy)
        scene_retry = pending and finding == "scene" and attempts[-1]["action"] in (
            "revise_scene", "change_viewpoint", "rebuild_campaign")
        detail_retry = pending and finding == "product" and attempts[-1]["action"] == "repair_staged_detail"
        if visible == current and (scene_retry or detail_retry):
            alternative_finding, alternative_observation = assess_campaign(pending, posters[-1], required_copy)
            if alternative_finding in ("ready", "layout"):
                visible, finding, observation = pending, alternative_finding, alternative_observation
        if compare_offer_panel and finding != "ready" and (visible == pending or finding in ("layout", "typography")):
            other = current if visible == pending else pending
            other_finding, other_observation = assess_campaign(other, posters[order.index(other)], required_copy)
            if other_finding == "ready":
                visible, finding, observation = other, other_finding, other_observation
        record("look", versions=order, version=visible, finding=finding, observation=observation)
        if pending:
            attempts[-1].update(preferred_version=visible, remaining_finding=finding, observation=observation)
            record("edit_review", **attempts[-1])
        current, pending = visible, None
        base = versions / current
        layout = load_layout(base)
        available = {"hold", "select"}
        foreground_bounds = None
        same_format = next((name for name, size in FORMATS.items() if list(size) == layout["size"]), None)
        if turn < edit_limit:
            if (base / "foreground.png").is_file():
                available.add("edit_text")
                if bounds := Image.fromarray(foreground_mask(base, layout)).getbbox():
                    art = layout["artwork"]
                    foreground_bounds = [round(100 * (value + offset) / dimension) for value, offset, dimension in
                                         zip(bounds, (art["x"], art["y"]) * 2, layout["size"] * 2, strict=True)]
                    available.add("edit_composition")
                    if same_format is not None and (art["w"], art["h"]) != tuple(layout["size"]):
                        available.add("reframe_photo")
                if generation is not None:
                    available.add("edit_region")
            if generation is not None:
                available.update(("revise_scene", "rebuild_campaign"))
                if (base / "staged-piece.png").is_file() and layout.get("revision", {}).get("staged_piece_box"):
                    available.add("repair_staged_detail")
                if camera_viewpoints:
                    available.add("change_viewpoint")
        panel = None
        if finding == "ready" and "reframe_photo" in available and not reframe_attempted:
            panel = offer_panel_detail(posters[order.index(current)], layout["artwork"], rendered_text_bounds(layout, base))
        try_offer_panel = panel is not None and panel[2]["panel_percent"] >= 25
        guides = find_actions("layout", {"reframe_photo"}) if try_offer_panel else find_actions(finding, available)
        record("guides", version=current, actions=list(guides))
        if try_offer_panel:
            side = {"left": "왼쪽", "top": "위쪽", "right": "오른쪽", "bottom": "아래쪽"}[panel[0]]
            instruction = (f"{side} 정보 영역을 줄이고 기존 사진을 화면에 채워 판매 정보를 사진의 조용한 공간에 배치합니다. "
                           "상품과 문구에 연결된 장면 요소를 보존하고 확정 문구를 그대로 씁니다.")
            if idea:
                instruction += f" 요청 사항도 반영합니다. {idea}"
            decision = {"action": "reframe_photo", "arguments": {"instruction": instruction},
                        "reason": "큰 정보 영역을 사용한 시안과 같은 사진 안에 정보를 배치한 시안을 비교합니다"}
        else:
            decision = ask_stage(ai, "studio_action", ACT,
                                 {"finding": finding, "observation": observation, "actions": guides, "product": fields,
                                  "owner_idea": idea,
                                  "design": layout["design"], "actual_foreground_bounds": foreground_bounds,
                                  "rendered_text_bounds": rendered_text_bounds(layout, base) if "edit_text" in guides else {},
                                  "camera_viewpoints": camera_viewpoints if "change_viewpoint" in guides else {},
                                  "copy": [text["text"] for text in layout["texts"]],
                                  "fonts": list(load_settings()["fonts"]), "last_edit_error": last_failure,
                                  "earlier_edits": attempts}, [pictures[current], to_float(photo)])
        action = decision.get("action")
        arguments = decision.get("arguments")
        if (not isinstance(action, str) or action not in guides or not isinstance(arguments, dict)
                or arguments.keys() != guides[action]["arguments"].keys()):
            last_failure = "제공된 작업과 입력에 맞는 선택이 필요합니다"
            record("invalid_action", version=current, observation=last_failure)
            continue
        reason = required_text(decision, "reason", "작업 선택")
        record("action", version=current, action=action, arguments=arguments, reason=reason)
        if action == "select":
            final = output / "final"
            shutil.copytree(base, final)
            if "pending_review" in layout:
                save_layout({key: value for key, value in layout.items() if key != "pending_review"}, final)
            record("selected", version=current, image="final/ad.png", observation=observation)
            variants = {}
            for name in dict.fromkeys(formats):
                variant = output / "formats" / name.replace(":", "x")
                try:
                    if not (base / "foreground.png").is_file():
                        raise ValueError("크기 변경에 사용할 제품 영역이 없습니다")
                    try:
                        framing = adapt_format(base, variant, name, ai, fill_margin if generation is not None else None)
                    except FormatPhotoIssue as issue:
                        if generation is None:
                            raise
                        record("format_rebuild", format=name, observation=str(issue))
                        framing = rebuild_format(base, variant, name, photo, fields, idea, ai, generation(),
                                                 references, issue)
                except (ValueError, FileNotFoundError) as error:
                    record("format_failed", format=name, observation=str(error))
                    continue
                variants[name] = variant / "ad.png"
                record("format", format=name, image=variants[name].relative_to(output).as_posix(),
                       **({"framing": framing} if framing else {}))
            status = "complete" if set(variants) == set(formats) else "format_review"
            record(status, version=current, image="final/ad.png")
            return {"status": status, "version": current, "image": final / "ad.png", "formats": variants}
        if action == "hold":
            break
        new_id = f"v{turn + 2:02d}"
        revised = versions / new_id
        try:
            if action == "rebuild_campaign":
                make_scene_ad(photo, fields, idea, generation() | {"ai": ai}, revised, references=references,
                              previous=base, campaign_intent=required_text(arguments, "intent", "광고 연출"))
            elif action == "reframe_photo":
                reframe_attempted = True
                instruction = required_text(arguments, "instruction", "사진 배치")
                adapt_format(base, revised, same_format, ai, fill_margin if generation is not None else None,
                             intent=instruction)
            elif action in ("revise_scene", "change_viewpoint"):
                viewpoint = required_text(arguments, "viewpoint", "촬영 시점") if action == "change_viewpoint" else None
                if viewpoint is not None and viewpoint not in camera_viewpoints:
                    raise ValueError("제공된 촬영 시점 중 하나를 선택하세요")
                camera = {"viewpoint": viewpoint} if viewpoint is not None else {}
                make_scene_ad(photo, fields, idea, generation() | {"ai": ai}, revised, references=references,
                              previous=base, feedback=required_text(arguments, "instruction", "장면 편집"),
                              scene_issue=observation if finding == "scene" else None, **camera)
            else:
                edit_version(base, revised, action, arguments, generation, ai=ai, references=sources)
        except ValueError as error:
            last_failure = str(error)
            record("edit_failed", version=current, action=action, observation=last_failure)
            continue
        last_failure = None
        pending = new_id
        attempts.append({"candidate": new_id, "parent": current, "action": action, "arguments": arguments,
                         "reason": reason, **({"compare_offer_panel": True} if try_offer_panel else {})})
        record("poster", version=new_id, parent=current, image=(revised / "ad.png").relative_to(output).as_posix())

    image = versions / current / "ad.png"
    if finding != "ready":
        saved = load_layout(image.parent)
        saved["pending_review"] = {"finding": finding, "observation": observation, "rules_hash": REVIEW_RULES,
                                   "image_hash": sha256(image.read_bytes()).hexdigest()}
        save_layout(saved, image.parent)
    record("needs_review", version=current, image=image.relative_to(output).as_posix(), observation=observation)
    return {"status": "needs_review", "version": current, "image": image}


def parse_canvas(text):
    width, _, height = text.partition("x")
    if not (width.isdigit() and height.isdigit() and int(width) > 0 and int(height) > 0):
        raise argparse.ArgumentTypeError("가로x세로 형식으로 적으세요 (예: 1080x1350)")
    return int(width), int(height)


def main():
    from ..photo_retouch.interpret import Interpreter
    from .make_ad import load_models

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path, help="상품 원본 사진")
    parser.add_argument("fields", type=Path, help="상품명과 가격 등의 JSON")
    parser.add_argument("output", type=Path, help="새 작업 폴더")
    parser.add_argument("--idea", default="", help="사장님의 요청")
    parser.add_argument("--references", type=Path, nargs="*", default=[], help="광고 구도 참고 이미지")
    parser.add_argument("--draft", type=Path, help="이미 생성한 완성 시안에서 시작")
    parser.add_argument("--foreground", type=Path, help="기존 시안에서 별도로 저장한 피사체 마스크")
    parser.add_argument("--typography-only", action="store_true", help="사진을 다시 생성하지 않고 글자와 사진 경계를 편집")
    parser.add_argument("--edit-limit", type=int, default=3, help="수정 시도 횟수")
    parser.add_argument("--formats", nargs="+", choices=FORMATS, default=[], help="채택 시안에 적용할 추가 규격")
    parser.add_argument("--low-vram", action="store_true", help="가중치를 나눠 GPU로 옮김")
    parser.add_argument("--canvas", type=parse_canvas, help="첫 시안 크기 (예: 1080x1350). 없으면 설정의 캔버스 크기")
    args = parser.parse_args()
    if args.typography_only and args.draft is None:
        parser.error("--typography-only에는 완성 시안이 필요합니다")

    @cache
    def generation():
        return load_models(low_vram=args.low_vram)

    run_studio(read_image(args.photo), json.loads(args.fields.read_text(encoding="utf-8")), args.idea, args.output,
               Interpreter(), None if args.typography_only else generation, references=[read_image(p) for p in args.references],
               draft=args.draft, mask_path=args.foreground, edit_limit=args.edit_limit, formats=args.formats,
               canvas_size=args.canvas,
               notify=lambda event: print(json.dumps(event, ensure_ascii=False), flush=True))


if __name__ == "__main__":
    main()
