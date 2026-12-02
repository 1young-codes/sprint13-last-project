# 전체 사진 질감 실험

원본 사진의 피사체와 배경을 포함해 전체 프레임에 렌더링처럼 보이는 질감을 부여합니다. 로컬 연산과 GPT-Image 편집을 같은 원본으로 비교합니다. 피사체의 구조, 생선 눈과 양초 불꽃의 형태, 구도를 보존하는 것이 목표입니다.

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

파일럿의 학습 이미지 30장을 음식·음료 15장, 화장품 6장, 생활용품·가전 4장, 일반 상품 3장, 매장 2장으로 고릅니다. `review/index.html`에서 A는 실사 원본, B는 로컬 열화본, C는 GPT-Image 열화본입니다. 표면 변화와 피사체 보존을 각각 확인합니다.

전체 300장은 같은 명령에서 `--pilot`을 빼고 새 출력 폴더에 생성합니다. 출력 폴더는 고정된 작업 계획과 연결됩니다. 같은 작업을 다시 실행하면 이미 저장한 편집본과 라벨을 재사용합니다. 이전 실험 폴더를 `plan --reuse`에 주면 원본 해시가 일치하는 원본과 지시가 일치하는 캡션을 가져옵니다. 편집이나 라벨링 대상은 `--limit` 또는 `--id`로 좁힐 수 있습니다. API 편집 모델은 `--image-model`로 지정합니다. 기본값은 `gpt-image-2-2026-04-21`입니다. [Images Edit](https://developers.openai.com/api/reference/python/resources/images/methods/edit) · [모델 종료 일정](https://developers.openai.com/api/docs/deprecations)

## 한 사진에 두 가지 편집

로컬 편집은 프레임 모든 픽셀의 미세 대비를 처리합니다. 주변 질감에 따라 변화량을 연속적으로 조절하고, 강한 윤곽과 기존 반사의 방향을 유지합니다. 직물 결은 균일하게 하고, 광택 재질은 기존 밝은 부분을 완만하게 넓힙니다.

GPT-Image는 프레임 전체를 한 번에 다시 그립니다. API에는 편집 마스크를 보내지 않고 결과를 원본과 합성하지 않습니다. API 크기에 맞게 전체 이미지를 비율대로 축소하거나 가장자리에 패딩을 넣을 수 있습니다. 결과에서 패딩을 제거하고 원본과 같은 픽셀 크기로 저장합니다. API가 낮은 크기에서 생성한 경우 원본의 세부 해상도를 재현한다는 의미는 아닙니다. 편집 직후 응답은 `shared/gpt-raw`에 저장합니다.

프레임을 3×3으로 나눠 질감 변화의 범위를 확인하고, 전체 윤곽의 정합성도 검사합니다. 기준 미달 결과는 `review`로 기록해 비교표에 표시합니다. 전체 사진은 클릭하면 원본 크기로 열립니다. 자동 검사는 질감이 사람에게 AI처럼 보이는지 판정하지 않습니다.

## 캡션과 모델별 출력

Luna는 실사 원본에서 같은 관찰 사실을 추출합니다. 코드가 공통 지시 `caption_rules.md`와 `caption_examples.md`의 모델별 예시 블록을 함께 읽어 구조화된 캡션을 받습니다. Qwen은 완성된 장면을 한 문단으로 묘사하고, FLUX는 피사체와 표면을 앞에 둡니다. MOSS는 짧은형·중간형·상세형을 저장하고 학습에는 상세형을 사용합니다. [Qwen 프롬프트 재작성](https://github.com/QwenLM/Qwen-Image-2.1/tree/main/prompt_rewrite) · [Qwen ComfyUI 구현](https://github.com/Comfy-Org/docs/blob/main/tutorials/image/qwen/qwen-image-2-1.mdx) · [BFL FLUX 가이드](https://docs.bfl.ai/guides/prompting_summary) · [FLUX.3 Klein 실행 사례](https://huggingface.co/blog/flux-3) · [SceneOS FLUX.3 비교](https://www.sceneos.io/kb/flux-3-image-prompting-guide/) · [OpenMOSS 캡셔닝 가이드](https://github.com/OpenMOSS/MOSS-Image/blob/main/USERGUIDE.md#image-captioning) · [MOSS ComfyUI 구현](https://github.com/Comfy-Org/docs/blob/main/tutorials/image/moss-image/moss-image.mdx) · [MOSS 사용자 비교](https://www.reddit.com/r/StableDiffusion/comments/1y3dstv/how_to_prompt_for_moss_image/)

출력에는 `qwen-image-2.1`, `flux-3`, `moss-image-sft` 폴더가 있습니다. 각 폴더의 `style`은 실사와 해당 모델의 캡션을 넣습니다. 두 복원 실험군은 같은 목록의 `target`, `reference`를 내보냅니다. 기존 로더 호환용 `mask`는 모두 흰색이고, 사진 전체에 같은 학습 가중치를 줍니다. `target/*.txt`는 복원 지시문이고 `target/*.caption`은 모델별 관찰 캡션입니다. 두 편집 결과 모두 내부 검사에 통과했고 캡션이 있는 원본만 비교 학습용에 들어갑니다.

## 버킷과 메모리 설정

스타일용 일반 `dataset.toml`에는 1024px 면적, 64px 버킷 단위와 `bucket_no_upscale`을 지정했습니다. `image_dir`의 상대 경로는 모델별 `style` 폴더에서 실행할 때 사용합니다. MOSS 스타일 Colab은 해당 버킷 정책으로 전용 경로를 설정하고, 고정된 텍스트 인코더 출력과 잠재 이미지를 로컬 디스크에 캐시합니다. 메모리가 작은 런타임에서만 DiT 블록 스왑 20개와 텍스트 인코더 스왑 28개를 적용합니다. H2D 전용 스왑 옵션은 고정 학습기가 지원할 때 사용합니다. [sd-scripts 데이터 구성](https://github.com/kohya-ss/sd-scripts/blob/main/docs/config_README-en.md) · [MOSS 메모리 최적화](https://github.com/kohya-ss/sd-scripts/blob/main/docs/moss_image_train_network.md) · [블록 스왑](https://github.com/kohya-ss/sd-scripts/blob/main/docs/block_swap.md)

MOSS 복원 Colab은 AI Toolkit의 실제 이미지 조건 입력을 사용합니다. 로더가 16px 단위 버킷을 고르고 정답·참조·마스크를 동일하게 자릅니다. 낮은 메모리 설정은 이 학습기가 제공하는 계층 오프로딩, ConvRot INT8, 기울기 체크포인팅, 디스크 캐시에 연결됩니다. 고정된 AI Toolkit 원본은 편집 참조를 독립적으로 리사이즈하기 때문에, 쌍 복원에 한해 로더의 기존 버킷 변환 경로를 같이 적용합니다. [버킷과 참조를 읽는 고정 로더](https://github.com/ostris/ai-toolkit/blob/e811eda3e4ab1684542eafc63ad3648d8dc532d9/toolkit/dataloader_mixins.py)
