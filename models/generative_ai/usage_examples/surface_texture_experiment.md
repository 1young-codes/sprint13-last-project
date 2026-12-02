# 국소 표면 질감 실험

실사의 재질 표면에만 렌더링처럼 보이는 결, 명암, 광택을 얹습니다. 양초의 심지·불꽃과 생선의 눈·머리는 보호합니다. 처음 비교하는 두 방식은 로컬 연산과 GPT-Image 편집입니다.

## 준비와 실행

작업 환경은 Python 3.10 이상을 사용합니다. `texture_requirements.txt`의 패키지를 설치합니다. GPT 편집과 캡셔닝은 환경 변수 `OPENAI_API_KEY`를 읽습니다. `검증.json`으로 원본 해시와 학습·검증 분할을 확인합니다.

```powershell
python moss_texture_pairs.py plan "$dataset" "$output" --pilot
python moss_texture_pairs.py render "$output" local
python moss_texture_pairs.py render "$output" gpt-image-2
python moss_texture_pairs.py caption "$output"
python moss_texture_pairs.py compare "$output"
python moss_texture_pairs.py export "$output"
```

파일럿의 학습 이미지 30장을 음식·음료 15장, 화장품 6장, 생활용품·가전 4장, 일반 상품 3장, 매장 2장으로 고릅니다. 비교 페이지는 `review/index.html`입니다. 왼쪽부터 A·B·C에 원본과 두 열화본을 섞어 배치합니다. 해답은 `review/comparison-key.json`에 있습니다. 표면 변화와 피사체 보존을 각각 평가합니다.

전체 300장은 같은 명령에서 `--pilot`을 빼고 새 출력 폴더에 생성합니다. 출력 폴더는 고정된 작업 계획과 연결됩니다. 같은 작업을 다시 실행하면 이미 저장한 편집본과 라벨을 재사용합니다. 편집이나 라벨링을 제한하는 `--limit` 옵션도 있습니다. API 편집 모델은 `--image-model`로 지정합니다. 기본값은 `gpt-image-2-2026-04-21`입니다. [Images Edit](https://developers.openai.com/api/reference/python/resources/images/methods/edit) · [모델 종료 일정](https://developers.openai.com/api/docs/deprecations)

## 한 사진에 두 가지 편집

`texture_prompts/surface_rois.json`의 직접 지정 위치를 먼저 사용합니다. 보호 좌표가 있는 눈과 불꽃은 마스크에서 뺍니다. 나머지 사진은 윤곽에서 안쪽으로 들어간 재질 영역을 제안합니다. 제안 영역은 사진마다 확인할 수 있습니다. 로컬에서는 재질에 맞춰 미세 명암 대비를 균일하게 하거나, 기존 반사를 넓히거나, 결 또는 기공을 더 규칙적으로 만듭니다.

두 편집 모두 같은 위치, 원본 크기, 마스크를 사용합니다. GPT 요청에는 해당 위치와 주변 문맥을 원래 픽셀로 잘라 보내고, API가 요구하는 캔버스 크기를 맞추는 패딩은 합성할 때 벗겨냅니다. 편집 직후의 응답은 `shared/gpt-raw`에 있습니다. 최종 쌍은 두 방식 모두 마스크 밖의 모든 픽셀을 원본에서 가져옵니다. 픽셀 변화량이 너무 작거나 재질 영역의 큰 구조가 달라진 표본은 `review`로 기록하고 편집 비교 페이지에서 확인합니다.

## 캡션과 모델별 출력

Luna는 실사 원본에서 같은 관찰 사실을 추출합니다. 코드가 공통 지시 `caption_rules.md`와 `caption_examples.md`의 모델별 예시 블록을 함께 읽어 구조화된 캡션을 받습니다. Qwen은 완성된 장면을 한 문단으로 묘사하고, FLUX는 피사체와 표면을 앞에 둡니다. MOSS는 짧은형·중간형·상세형을 저장하고 학습에는 상세형을 사용합니다. [Qwen 프롬프트 재작성](https://github.com/QwenLM/Qwen-Image-2.1/tree/main/prompt_rewrite) · [Qwen ComfyUI 구현](https://github.com/Comfy-Org/docs/blob/main/tutorials/image/qwen/qwen-image-2-1.mdx) · [BFL FLUX 가이드](https://docs.bfl.ai/guides/prompting_summary) · [FLUX.3 Klein 실행 사례](https://huggingface.co/blog/flux-3) · [SceneOS FLUX.3 비교](https://www.sceneos.io/kb/flux-3-image-prompting-guide/) · [OpenMOSS 캡셔닝 가이드](https://github.com/OpenMOSS/MOSS-Image/blob/main/USERGUIDE.md#image-captioning) · [MOSS ComfyUI 구현](https://github.com/Comfy-Org/docs/blob/main/tutorials/image/moss-image/moss-image.mdx) · [MOSS 사용자 비교](https://www.reddit.com/r/StableDiffusion/comments/1y3dstv/how_to_prompt_for_moss_image/)

출력에는 `qwen-image-2.1`, `flux-3`, `moss-image-sft` 폴더가 있습니다. 각 폴더의 `style`은 실사와 해당 모델의 캡션을 넣습니다. 두 복원 실험군은 같은 목록의 `target`, `reference`, `mask`를 내보냅니다. `target/*.txt`는 복원 지시문이고 `target/*.caption`은 모델별 관찰 캡션입니다. 두 편집 결과 모두 내부 검사에 통과했고 캡션이 있는 원본만 비교 학습용에 들어갑니다.

## 버킷과 메모리 설정

스타일용 일반 `dataset.toml`에는 1024px 면적, 64px 버킷 단위와 `bucket_no_upscale`을 지정했습니다. `image_dir`의 상대 경로는 모델별 `style` 폴더에서 실행할 때 사용합니다. MOSS 스타일 Colab은 해당 버킷 정책으로 전용 경로를 설정하고, 고정된 텍스트 인코더 출력과 잠재 이미지를 로컬 디스크에 캐시합니다. 메모리가 작은 런타임에서만 DiT 블록 스왑 20개와 텍스트 인코더 스왑 28개를 적용합니다. H2D 전용 스왑 옵션은 고정 학습기가 지원할 때 사용합니다. [sd-scripts 데이터 구성](https://github.com/kohya-ss/sd-scripts/blob/main/docs/config_README-en.md) · [MOSS 메모리 최적화](https://github.com/kohya-ss/sd-scripts/blob/main/docs/moss_image_train_network.md) · [블록 스왑](https://github.com/kohya-ss/sd-scripts/blob/main/docs/block_swap.md)

MOSS 복원 Colab은 AI Toolkit의 실제 이미지 조건 입력을 사용합니다. 로더가 16px 단위 버킷을 고르고 정답·참조·마스크를 동일하게 자릅니다. 낮은 메모리 설정은 이 학습기가 제공하는 계층 오프로딩, ConvRot INT8, 기울기 체크포인팅, 디스크 캐시에 연결됩니다. 고정된 AI Toolkit 원본은 편집 참조를 독립적으로 리사이즈하기 때문에, 쌍 복원에 한해 로더의 기존 버킷 변환 경로를 같이 적용합니다. [버킷과 참조를 읽는 고정 로더](https://github.com/ostris/ai-toolkit/blob/e811eda3e4ab1684542eafc63ad3648d8dc532d9/toolkit/dataloader_mixins.py)
