"""두 사진을 VM의 Qwen으로 편집하고 같은 요청으로만 결과를 돌려준다."""
import base64
import io
import json
import logging
import queue
import secrets
import threading

from PIL import Image, ImageOps

PROMPT = """Edit <image2>. Replace the entire head of the person in <image2> with the head of
the person in <image1>. Preserve the exact identity, facial proportions, eyes, nose, mouth,
jawline, ears, facial hair, hairline, hair color, texture, length and full hairstyle of <image1>.
Remove all traces of the original hair and face in <image2>. Match the head size, angle, light
and shadows to the body in <image2>. Blend naturally into the neck at the collar. Preserve
the clothing, shoulders, pose, hands, smartphone screen, background, framing and camera angle
of <image2>. One seamless realistic photograph, one person, no inset or split screen."""


FINISH_PROMPT = """Retouch this exact composition as a premium app launch campaign photograph.
Unify the studio lighting on the person and background. Add subtle edge light, depth and realistic
contact shadows. Keep the exact crop, silhouette, hairstyle, identity, expression, clothes, hands,
phone screen, positions, perspective and background design. Do not add objects, lettering or logos."""


def finish_scene(model, scene, progress):
    import numpy as np
    from PIL import ImageFilter

    source = scene.resize((768, 960), Image.Resampling.LANCZOS)
    polished = model.edit(source, FINISH_PROMPT, secrets.randbits(32), 25, on_step=progress)
    # 생성 모델이 얼굴이나 손을 다시 그려도 원래 형상을 유지하도록 저주파 조명 변화만 옮긴다.
    def light(image):
        return np.asarray(image.filter(ImageFilter.GaussianBlur(17)), dtype=np.float32)
    delta = np.clip(light(polished) - light(source), -36, 36)
    field = Image.fromarray((delta + 128).astype("uint8")).resize(scene.size, Image.Resampling.BILINEAR)
    rgb = np.asarray(scene, dtype=np.float32) + (np.asarray(field, dtype=np.float32) - 128) * .65
    return Image.fromarray(rgb.clip(0, 255).astype("uint8"))


class HeadEdit:
    def __init__(self, selfie, reference):
        self.selfie = selfie
        self.reference = reference
        self.events = queue.Queue()
        self.closed = threading.Event()

    def stream(self):
        try:
            while True:
                try:
                    event = self.events.get(timeout=10)
                except queue.Empty:
                    yield b"\n"
                    continue
                yield (json.dumps(event) + "\n").encode()
                if "image" in event or "error" in event:
                    return
        finally:
            self.closed.set()

    def run(self, model):
        def progress(step, total):
            if self.closed.is_set():
                raise InterruptedError
            self.events.put({"step": step, "total": total})

        try:
            if self.closed.is_set():
                return
            progress(0, 25)
            model.use_lora(None, 0)  # 각도 변경용 가중치가 남지 않도록 한다.
            if self.selfie is None:
                image = finish_scene(model, self.reference, progress)
            else:
                # 작은 사진은 Qwen 시각 인코더가 따로 확대해 VAE와 토큰 수가 달라진다.
                self.selfie = ImageOps.contain(self.selfie, (640, 640), Image.Resampling.LANCZOS)
                if min(self.reference.size) < 256:
                    self.reference = ImageOps.contain(self.reference, (768, 768), Image.Resampling.LANCZOS)
                image = model.edit_with_reference(self.selfie, self.reference, PROMPT,
                                                  secrets.randbits(32), 25, on_step=progress)
            buf = io.BytesIO()
            image.resize(self.reference.size, Image.Resampling.LANCZOS).save(buf, "PNG")
            self.events.put({"image": base64.b64encode(buf.getvalue()).decode("ascii")})
        except InterruptedError:
            return
        except Exception:
            logging.getLogger(__name__).exception("포스터 사진 처리 실패")
            self.events.put({"error": "사진을 합성하지 못했어요. 잠시 후 다시 시도해 주세요."})
        finally:
            self.selfie = self.reference = None
