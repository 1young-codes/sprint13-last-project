# 정량 평가 도구 (`evaluation/`)

이 폴더는 생성형 이미지 품질·보존도와 후수정 라우팅 정확도를 숫자로 검증하는 도구와 결과를 모아 둡니다.

| 스크립트 | 용도 |
| --- | --- |
| `lora_benchmark.py` | **MOSS LoRA 비교(이전 LoRA vs 새 LoRA) 및 Epoch별 추이 정량 평가** (Style T2I / Restore Paired 모두 지원) |
| `product_fidelity.py` | 구도가 유지되는 작업(업스케일·자동 보정)의 전후 상품 보존 평가 (`iou`, `structure`, `delta_e`) |
| `post_edit_routing.py` | 광고 후수정 라우터의 분기 적중률·최종 정확도 평가 |

---

## LoRA 정량 비교 (`evaluation/lora_benchmark.py`)

### 측정 지표 구성

| 트랙 | 지표 | 방향 | 목적 |
| --- | --- | :---: | --- |
| **Style LoRA (T2I)** | **CMMD** (`openai/clip-vit-large-patch14-336`) | ↓ | 소표본(20~40장)에서도 안정적인 실사 분포 거리 (FID 대체) |
| | **DINO MMD** (`facebook/dinov2-base`) | ↓ | 실사 질감·표현 분포 거리 보조 지표 |
| | **CLIPScore** | ↑ | 프롬프트 정합성 유지 — epoch가 올라가다 꺾이면 과적합 신호 |
| | **PickScore** (`yuvalkirstain/PickScore_v1`) | ↑ | 동일 프롬프트·시드 기준 사람 선호 예측 점수 |
| | **DINO vs Base** | ↑ | Base(epoch 0) 대비 구도·피사체 보존도 (붕괴 감시) |
| **Restore LoRA (Paired)** | **LPIPS** (`lpips`, 전체 / `_in` / `_out`) | ↓ | 정답 실사 대비 지각 복원도 (마스크 내·외부 분리) |
| | **Structure / ΔE76 / PSNR** (전체 / `_in` / `_out`) | ↑ / ↓ / ↑ | 비편집 영역 및 대조군(변경 금지 원본) 보존 확인 |
| **공통 (선택)** | **VLM 블라인드 1:1 승률 & 항목별 점수** | ↑ | `--compare-to`(이전 LoRA) 대비 과한 매끈함·반복 무늬·생선 눈·불꽃 오류 개선 판정 |

> 모델은 CLIP → DINOv2 → PickScore → LPIPS 순서로 한 번에 하나씩 GPU에 올리고 즉시 해제하므로 L4(24GB) 환경에서 안전하게 실행됩니다.

### 준비 (VM / GPU 환경)

기본 `requirements-gpu.txt` (`torch`, `transformers`, `pillow`) 외에 복원 모드에서 LPIPS를 쓰려면 아래만 추가합니다.

```bash
pip install lpips
```

VLM 블라인드 비교는 프로젝트 루트 `.env`의 `OPENAI_API_KEY`를 사용합니다. 로컬 지표만 먼저 돌릴 때는 `--skip-vlm`을 붙입니다.

### 실행 예시

#### 1) Style LoRA — `usage_examples` 실험 폴더 + 새 Epoch 폴더 비교

기존 `--run`의 `plans.json`(프롬프트, 실사 원본 폴더 `photos_dir`)과 `images/<조건>/`를 그대로 쓰면서, 새로 학습한 epoch 폴더만 `--candidate`로 덧붙일 수 있습니다.

```bash
HF_HOME=/data/models/hf_cache /data/venv/bin/python -m evaluation.lora_benchmark \
  --mode style \
  --run /data/outputs/usage_examples/lora-compare \
  --conditions original lora1 \
  --candidate ep4=/data/outputs/style_lora/ep4 \
  --candidate ep8=/data/outputs/style_lora/ep8 \
  --candidate ep12=/data/outputs/style_lora/ep12 \
  --candidate ep16=/data/outputs/style_lora/ep16 \
  --base original \
  --compare-to lora1 \
  --out evaluation/results/style_lora_epochs
```

#### 2) 평탄 비교 폴더 (`plan.json` + `results/<id>_<tag>.png`) 평가

VM에서 `run.py` / `run_epochs.py`로 생성한 평탄 구조 폴더는 `--flat-run` 한 줄로 연동합니다. VLM 모델과 추론 강도(`--vlm-reasoning-effort`)도 지정할 수 있습니다.

```bash
python -m evaluation.lora_benchmark \
  --mode style \
  --flat-run "/data/outputs/lora-compare-v2" \
  --real-dir "models/generative_ai/usage_examples/photos" \
  --base V1 \
  --compare-to V1 \
  --vlm-model gpt-6.1-terra \
  --vlm-reasoning-effort medium \
  --out evaluation/results/lora_v1_vs_e14
```

#### 3) 임의 폴더만 나열해서 비교 (로컬 자동 지표만 빠르게)

```bash
python -m evaluation.lora_benchmark \
  --mode style \
  --real-dir /data/datasets/real_val \
  --prompts /data/datasets/prompts.json \
  --candidate base=/data/outputs/base \
  --candidate prev_lora=/data/outputs/prev_lora \
  --candidate ep4=/data/outputs/ep4 \
  --candidate ep8=/data/outputs/ep8 \
  --base base \
  --compare-to prev_lora \
  --skip-vlm \
  --out evaluation/results/style_quick
```

#### 4) 복원 LoRA (Paired Edit) — 마스크 내부/외부 분리 + 대조군 보존 확인

```bash
python -m evaluation.lora_benchmark \
  --mode restore \
  --target-dir /data/datasets/texture_val/target \
  --reference-dir /data/datasets/texture_val/reference \
  --mask-dir /data/datasets/texture_val/mask \
  --candidate input=/data/datasets/texture_val/reference \
  --candidate ep4=/data/outputs/restore/ep4 \
  --candidate ep8=/data/outputs/restore/ep8 \
  --candidate ep12=/data/outputs/restore/ep12 \
  --base input \
  --compare-to input \
  --out evaluation/results/restore_lora_epochs
```

- 마스크가 전부 검정(`0`)인 샘플은 자동으로 대조군(`is_control=True`)으로 집계됩니다. 별도 ID 목록을 쓰려면 `--control-ids control.txt`를 넘길 수 있습니다.
- 프롬프트는 `--prompts` / `--plans` 외에도 이미지 옆 `.txt`·`.caption` 사이드카 파일에서 자동으로 읽습니다.

### 생성되는 출력 파일 (`--out` 폴더)

| 파일 | 내용 |
| --- | --- |
| `report.md` | 보고서·PR에 바로 붙일 수 있는 조건별 비교표(`Δ` 포함), VLM 항목별 점수, 과적합·보존 자동 경고 |
| `summary.csv` | 후보/epoch별 평균 지표와 `--compare-to` 대비 증감(`delta_*`) — 그래프 작성용 |
| `per_image.csv` | 후보 × 이미지별 원시 점수 |
| `summary.json` | 실행 메타데이터 및 전체 요약 JSON |
| `vlm_pairs.json` | VLM 블라인드 1:1 상세 판정 캐시 (중단 시 재실행하면 완료된 쌍은 건너뜀) |

---

## 로컬 테스트 (GPU / API 키 불필요)

```bash
python -m pytest evaluation/tests -v
```
