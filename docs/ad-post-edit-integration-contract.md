# 레이어 광고 생성–후수정 전체 연결 계약 범위 및 합의 사항

이 문서는 PR #74(`feature/post-edit-pipeline`, 커밋 `10f7fe9`)에 구현된 **광고 후수정 파이프라인**을 **원본 사진 입력 → 레이어 광고 최초 생성 → 자연어 후수정 → 버전 되돌리기 → 화면 연결**까지 하나로 잇기 전에, **생성형 모델 · 서빙 · 화면(프런트엔드)** 세 담당이 먼저 맞출 **작업 범위, 인터페이스 계약, 의사결정 안건**을 정리한 합의서입니다.

> **브랜치 참고:** 이 문서는 최신 `dev`를 기준으로 작성했으며, PR #74(`feature/post-edit-pipeline`)는 아직 `dev`에 합쳐지지 않은 상태입니다. PR #74에만 있거나 PR #74에서 수정된 파일·줄 번호에는 `[PR #74 기준]`을 붙였습니다. `dev` 기준으로 병렬 개발하는 화면 담당이 이 문서만 보고도 개발할 수 있도록 후수정 7종 API의 핵심 요청·응답 JSON 예시를 본 문서에 직접 수록했습니다.

---

## 1. 문서 목적과 범위 경계

구현에 들어가기 전에 세 가지를 분명히 나눕니다.

1. **PR #74에서 이미 끝난 일**을 기준선으로 고정해 중복 작업을 막습니다.
2. **이번 통합 1차(MVP)**에서 각 역할이 꼭 만들어야 할 계약을 정합니다.
3. **후속(제외)** 항목을 분리해 시연 일정 안에 끝낼 범위를 지킵니다.

| 구분 | 생성형 모델 (`models/generative_ai/ad_layers/`) | 서빙 (`serving/`, `docs/api-spec.md`, VM) | 화면 (`frontend/src/`) |
| --- | --- | --- | --- |
| **PR #74 완료 범위** (`feature/post-edit-pipeline`, `10f7fe9`) | • 에이전틱 RAG 라우터(임베딩 + `kiwipiepy==0.25.1` BM25 + RRF → 상위 3개 → `gpt-6-luna` 선택, 복합 요청 분할, 1회 `clarify`)<br>• 수정 분기 17종(사진 9종 + 글자 8종)<br>• 실행기(`NO_GPU` 분리, 버전 누적 `edits/v1...`·`history.json`, `needs_retext` 자동 재조판)<br>• 실패 규약(`실패: ...` + 종료코드 `2`), `die_with_parent()` | • 후수정 API 7종(`/ads/{ad_id}/edit`, `/answer`, `/apply`, `/edit/{plan_id}`, `/versions`, `/revert`, `/versions/{version}/ad.png`)<br>• 단일 워커 대기열 공유 및 `gpu_released()` 메모리 격리(L4 23GB)<br>• 기존 `usage_photo_process` 원형 유지(재시연 안전)<br>• `docs/api-spec.md` 후수정 명세 및 단위 테스트 | • (없음 — PR #74는 모델·서빙 범위만 포함) |
| **이번 통합 1차(MVP) 범위 (In-scope)** | • `scene_ad.py` 직하위 출력 구조 기반 **단일 생성 CLI 진입점 1개** 고정<br>• 후수정 호환 출력 폴더(`layout.json`, `ad.png`, `background.png`, `scene.png`, `foreground.png`, `text_*.png`, `input.png`) 및 `foreground.png` 비어 있지 않음 자동 검증<br>• 사용자용 실패만 구분해 `실패: ...` + 종료코드 `2` 출력, `die_with_parent()` 통일<br>• 웹 대기 기준 속도·품질 기본 프리셋 `settings.toml` 고정<br>• VM 자산(질감 LoRA 경로 통일·한글 폰트·Chromium) 및 보정 회귀 1회 확인 | • `POST /ads`(최초 광고 생성·`ad_id` 발급, `202`)<br>• `GET /ads/{ad_id}`(생성 상태·`stage`·`queue_position`·진행 중 수정 `editing_plan_id`·디스크 복구)<br>• **`POST /ads/{ad_id}/cancel`**(최초 생성 대기/진행 중 취소 — 1차 MVP 포함)<br>• `GET /ads`(저장된 광고 목록, 권장)<br>• 광고 생성 서브프로세스에 `Popen` + `gpu_released()` 적용<br>• 같은 `ad_id` 동시 `apply` 방지(`409`) 및 `/edit`·`/answer` 오류 래핑 보강<br>• `docs/api-spec.md`·`serving/README.md`(`USAGE_EXAMPLES_LORA_DIR` 추가) 동기화 및 VM E2E 1회 통과 | • `frontend/src/api/adApi.js` 신규 구현<br>• `frontend/src/api/sampleAdServer.js` 광고 전용 모의 서버 신규 분리<br>• `frontend/src/hooks/useAdStudio.js` 공통 훅(데스크톱·모바일 공용, 새로고침 복구 포함)<br>• 광고 생성 입력 + 생성 대기(`stage`, `queue_position`, 예상 시간, **생성 취소**) 화면<br>• 후수정 2단계(해석 확인·되물음 `clarify`·실행 폴링·`notes` 알림·`409`·새로고침 `editing_plan_id` 복구)<br>• 버전 타임라인·되돌리기(`revert`) 및 완성 이미지 내려받기 |
| **후속 / 제외 범위 (Out-of-scope)** | • 멀티 규격 자동 변형(`studio_formats.py` 다중 비율 일괄 출력)<br>• 여러 시안 자동 반복 탐색(`studio.py` 다회차 평가 루프)<br>• `post_edit` 분기 추가(17종 초과) | • 별도 GPU 워커 분리(1차는 기존 단일 워커 공유 유지)<br>• 후수정 계획(`plans`)의 디스크/DB 영속화<br>• 사장님 개인 인스타그램 OAuth 로그인(AD-54 범위) | • 광고 캔버스 직접 드래그·픽셀 편집기<br>• 모바일 전용 별도 레이아웃 분기(1차는 공통 페이지 재사용)<br>• 다중 광고 동시 생성/비교 대시보드 |

> **2차 선택 항목(4장 안건 4에서 최종 확인):** 후수정 실행 중 취소(`POST /ads/{ad_id}/edit/{plan_id}/cancel` — PR #74의 블로킹 `subprocess.run()`을 `Popen`으로 변경 필요), 인스타그램 단건 게시 연동(`POST /ads/{ad_id}/publish`).

---

## 2. 전체 사용자 흐름

사장님이 사진 한 장을 올려 레이어 광고를 만들고, 말로 고친 뒤 마음에 드는 버전으로 되돌리는 전체 흐름입니다.

```mermaid
flowchart LR
    A["1. 사진·상품 입력"] -->|"POST /ads (202)"| B["2. 광고 생성 대기/진행"]
    B -->|"GET /ads/{ad_id} (2초 폴링)"| B
    B -->|"그만두기 → POST /ads/{ad_id}/cancel"| A
    B -->|"status = ready"| C["3. 완성 광고 확인 (original)"]
    C -->|"자연어 입력 → POST /ads/{ad_id}/edit"| D{"clarify 비어있지 않음?"}
    D -->|"예 (1회)"| E["보기 선택 → POST .../answer"]
    E --> F["4. 해석 확인 (status = planned)"]
    D -->|"아니오"| F
    F -->|"다시 입력 (로컬 초기화)"| C
    F -->|"이대로 수정하기 → POST .../apply (202)"| G["5. 수정 실행 대기/진행"]
    G -->|"GET .../edit/{plan_id} (2초 폴링)"| G
    G -->|"status = done"| H["6. 새 버전 (v1, v2...) + notes 표시"]
    H -->|"다른 버전 클릭 → POST /ads/{ad_id}/revert"| H
    H -->|"추가 수정"| C
```

### 단계별 상태 전이·예상 시간·화면 동작

| 단계 | 호출 API | 서버 `status` 전이 | 1차 기본 예상 시간 | 화면 동작 |
| --- | --- | --- | --- | --- |
| **1. 저장 광고 목록(권장)** | `GET /ads` | — | 1초 미만 | 새로고침·재접속 시 기존에 만든 광고를 골라 바로 3단계로 이동 |
| **2. 최초 광고 생성 요청** | `POST /ads` | `202` → `queued` | 즉시 | `ad_id` 저장 후 생성 대기 화면으로 전환 |
| **3. 최초 광고 생성 폴링 / 취소** | `GET /ads/{ad_id}`<br>`POST /ads/{ad_id}/cancel` | `queued` → `running` → `ready` \| `failed` \| `cancelled` | **약 3분** (180초, 실측 후 상수 교체) | 2초마다 폴링. `queued`면 `queue_position`, `running`이면 `stage`별 문구와 경과 시간 표시. 생성 중 새로고침 시 브라우저에 저장한 마지막 `ad_id`로 이어서 폴링. "그만두기" 클릭 시 `/cancel` 호출 |
| **4. 수정 요청 해석(1단계)** | `POST /ads/{ad_id}/edit` | `planned` | **약 10초** (5~10초, GPU 미사용) | 자연어(200자 이하) 해석. **`clarify.length > 0`**이면 되물음 표시, 아니면 `steps[].summary` 확인 표시 |
| **5. 모호한 요청 되물음(조건부)** | `POST /ads/{ad_id}/edit/{plan_id}/answer` | `planned` | **약 10초** (5~10초) | `clarify`가 비어 있지 않을 때 1회 호출. 고른 `branch` 배열 전송 후 합쳐진 최종 `steps` 확인 |
| **6. 확인 후 수정 실행(2단계)** | `POST /ads/{ad_id}/edit/{plan_id}/apply` | `202` → `queued` | 즉시 | "이대로 수정하기" 클릭 시 호출(취소/다시 입력은 API 없이 로컬 초기화). 단일 워커 줄에 합류 |
| **7. 수정 진행 폴링** | `GET /ads/{ad_id}/edit/{plan_id}` | `queued` → `running` → `done` \| `failed` | 빠른 수정(`NO_GPU`) **약 10초** / 사진 수정 **약 2~3분**(150초) | 2초마다 폴링. 수정 중 새로고침 시 `GET /ads/{ad_id}`의 `editing_plan_id`로 진행 중인 폴링 재개. `done`이면 새 `image_url`과 `notes` 배너 표시, `failed`면 `error` 표시 후 기존 광고 유지 |
| **8. 버전 목록·되돌리기** | `GET /ads/{ad_id}/versions`<br>`POST /ads/{ad_id}/revert` | `current` 이동(삭제 없음) | 1초 미만 | 타임라인에서 `original`, `v1`, `v2...` 클릭 시 즉시 전환. 다음 수정은 `current` 기준 |

---

## 3. 역할 간 인터페이스 계약

### 3-1. 생성형 모델 ↔ 서빙 계약

현재 레이어 광고 생성 코드는 `scene_ad.py`, `typeset.py`, `studio.py`, `make_ad.py` 네 파일에 나뉘어 있습니다.
- `studio.py`(`run_studio`)는 `<output>/versions/v01`·`<output>/final` 중첩 폴더를 만들고 평가 보류 시 `final/`을 만들지 않아 서빙 폴더 계약과 맞지 않습니다.
- `make_ad.py`는 구형 템플릿(`product`+`shadow`, `typeset` 없음)이라 `post_edit/text_edits.py`의 `retext()`(401~402줄)와 호환되지 않습니다.
- 따라서 단일 생성 CLI 진입점은 **대상 폴더 직하위에 레이어 파일과 `typeset` 메타를 저장하는 `scene_ad.py`(`make_scene_ad`) + `typeset.py`(`apply_typeset`) 기반**으로 고정합니다.

#### (1) 단일 CLI 진입점 규격 (신규 확정 대상)

- **권장 모듈명:** `models.generative_ai.ad_layers.generate`
- **호출 형태(서빙 → 모델 서브프로세스):**

```bash
python -m models.generative_ai.ad_layers.generate \
  <input_photo_path> \
  <fields_json_path> \
  <output_ad_dir> \
  [--idea "<장면 한 줄>"] \
  [--canvas 1024x1024] \
  [--low-vram]
```

| 인자 | 형식 | 필수 | 설명 |
| --- | --- | --- | --- |
| `photo` | 파일 경로 | 예 | 서빙이 EXIF 보정·1024 축소 후 **임시 경로(`API_AD_DIR/.tmp/{ad_id}.png`)**에 저장한 원본 사진 |
| `fields` | JSON 파일 경로 | 예 | `{"product_name": "...", "unit": "...", "price_krw": 25000, "usage_example": "...", "notes": "..."}` (선택 값도 빈 문자열 `""`로 키 5개 유지) |
| `output` | 폴더 경로 | 예 | 아직 존재하지 않는 최종 경로(`API_AD_DIR/{ad_id}`). CLI는 같은 디스크 아래 고정 스테이징 폴더(`API_AD_DIR/.tmp/{ad_id}.staging`)에서 결과물과 `input.png`를 모두 만든 뒤 완료 시 한 번에 원자적 이동(`rename`) |
| `--idea` | 문자열 | 아니오 | 사장님이 적은 분위기·장면 한 줄(200자 이하, 없으면 빈 문자열) |
| `--canvas` | `가로x세로` | 아니오 | 캔버스 크기. 생략 시 `settings.toml`의 `[canvas]` 기본값(`1024x1024`) |
| `--low-vram` | 플래그 | 아니오 | L4 23GB 메모리 여유가 부족할 때 가중치 분할 로드 |

> **원자적 저장 및 스테이징 규칙(중요):** 서빙은 `API_AD_DIR/{ad_id}` 폴더를 미리 만들지 않습니다. `scene_ad.py`의 `make_scene_ad`(2700줄 `if folder.exists(): raise FileExistsError`, 3637줄 `result.rename(folder)`)가 대상 폴더가 이미 있으면 실패하기 때문입니다. 서빙은 업로드 사진과 `fields.json`을 `API_AD_DIR/.tmp/{ad_id}.png`·`{ad_id}.fields.json`에 저장해 넘기고, 생성 CLI는 **같은 디스크 아래 정해진 이름 `API_AD_DIR/.tmp/{ad_id}.staging`**을 스테이징 폴더로 사용해 `input.png` 복사본과 결과물을 모두 모은 뒤 최종 `API_AD_DIR/{ad_id}`로 한 번에 `rename`합니다(같은 디스크라야 `rename`이 원자적이며, 취소·타임아웃으로 CLI가 강제 종료돼도 서버가 정해진 이름으로 바로 찾아 지울 수 있고 `GET /ads`에 미완성 폴더가 노출되지 않습니다).

#### (2) 출력 폴더 필수 파일과 `layout.json` 계약

생성 CLI가 종료코드 `0`으로 끝나면 `API_AD_DIR/{ad_id}/` 직하위에 아래 파일이 **반드시** 있어야 합니다.

| 파일 | 필수 여부 | 사용처 | 비고 |
| --- | --- | --- | --- |
| `layout.json` | **필수** | 서빙 `ad_folder()`, `compose()`, `post_edit` 전체 | 아래 필수 키 포함 (`apply_typeset()` 반환값 기반) |
| `ad.png` | **필수** | `GET /ads/{ad_id}/versions/original/ad.png`, 라우터 시각 입력 | `compose(layout, folder)`로 합친 완성본 |
| `background.png` | **필수** | `layers.py` `compose()` 114줄 | `layout["background"]["file"]`이 가리키는 배경 캔버스 |
| `artwork` 파일 (`layout["artwork"]["file"]`) | **필수** | `image_edits.py` `read_scene()` 113~120줄 | 장면 사진 레이어 (`make_scene_ad` 기본 이름: `scene.png`) |
| `foreground.png` | **필수** | `image_edits.py` `read_subject()` 122~130줄, `typeset.py` `subject_mask()` 66~95줄 | 피사체 마스크(그레이스케일 PNG, **비어 있지 않음(`any(mask > 128)`) 검증 필수**) |
| `text_*.png` | **필수** | `layers.py` `compose()` 152~154줄 | `layout["texts"]`의 각 줄 `file`에 대응하는 투명 PNG |
| `input.png` | **권장(안건 6)** | 원본 보관·재시도·이력 추적 | 생성 CLI가 스테이징 폴더에 원본 사진 복사본 저장. 실제 `image_angle`은 `artwork`를 Qwen으로 재촬영하므로 후수정 필수 조건은 아님 |

`layout.json` 최소 필수 스키마 (직접 수동 조립하지 않고 `typeset.apply_typeset()` 결과를 저장):

```json
{
  "size": [1024, 1024],
  "created": "2026-12-09T14:30:12",
  "fields": {
    "product_name": "자연산 도미",
    "unit": "1마리",
    "price_krw": 25000,
    "usage_example": "회, 소금구이",
    "notes": ""
  },
  "background": { "file": "background.png" },
  "artwork": { "file": "scene.png", "x": 0, "y": 0, "w": 1024, "h": 1024 },
  "texts": [
    {
      "role": "headline",
      "text": "오늘 새벽 들어온 자연산 도미",
      "x": 80, "y": 60, "w": 860, "h": 110,
      "lines": [
        {
          "role": "headline_1", "text": "오늘 새벽 들어온 자연산 도미",
          "font": "black_han_sans", "color": "#ffffff",
          "x": 80, "y": 60, "w": 860, "h": 110,
          "max_font_size": 92, "min_font_size": 82,
          "file": "text_headline_1.png"
        }
      ]
    },
    {
      "role": "product_name", "text": "자연산 도미",
      "font": "pretendard", "color": "#ffffff",
      "x": 310, "y": 910, "w": 220, "h": 48,
      "max_font_size": 36, "min_font_size": 32,
      "file": "text_product_name.png"
    },
    {
      "role": "price", "text": "25,000원",
      "font": "pretendard", "color": "#ffd966",
      "x": 546, "y": 910, "w": 168, "h": 48,
      "max_font_size": 36, "min_font_size": 32,
      "file": "text_price.png"
    }
  ],
  "typeset": {
    "tone": "bold",
    "align": "center",
    "anchor": "top",
    "info": "edge",
    "headline_px": 92,
    "lines": ["오늘 새벽 들어온 자연산 도미"]
  }
}
```

- CLI는 최종 `rename` 직전 self-check에서 위 필수 파일 존재, `layout.json` 필수 키(`size`, `fields`, `background.file`, `artwork.file`, `texts[].file`/`x`/`y`/`w`/`h`/`font`/`color`/`max_font_size`/`min_font_size`, `typeset.tone`/`info`), `foreground.png`에 피사체 픽셀이 1개 이상 존재하는지(`any(mask > 128)`)를 자동 검증합니다.

#### (3) 진행 단계 로그 · 실패 규약 · 프로세스 안전장치

- **진행 단계 표준 출력(`stdout`) 파싱 규칙:**
  - 단계가 바뀔 때 `stdout`에 JSON 한 줄을 `flush=True`로 출력하고, 상세 디버그 로그는 `stderr` → `create.log`로 분리합니다.
  - 단계 값 4종: `brief`(기획) → `scene`(배경·장면 사진 생성) → `typeset`(글자 배치·렌더링) → `compose`(합성·검증).
  - 출력 형식: `{"stage": "scene"}` (진행 중) / `{"status": "ready"}` (완료 시 마지막 줄).
  - **서빙 파싱 방어:** 하위 라이브러리(`diffusers`, `transformers` 등)가 `stdout`에 일반 문자열을 섞어 찍더라도 깨지지 않도록, 서빙은 줄 단위로 읽되 **유효한 JSON 객체이고 `"stage"` 키가 허용 목록에 있는 줄만 `stage` 갱신에 사용**하고, 나머지 `stdout` 줄은 `create.log`에만 기록합니다. 완료 판정은 `returncode == 0`과 최종 폴더 `layout.json`·`ad.png` 존재 여부로 합니다.
- **실패 규약(내부 `ValueError` 직접 노출 방지):**
  - `scene_ad.py`와 `creative_brief.py` 안에는 내부 디버깅·검증용 `ValueError`가 많습니다(예: `subject_box`, 영역 겹침 등). 이를 그대로 노출하지 않고, 새 생성 CLI(`generate.py`)에서는 **사장님께 안내해도 되는 사용자용 실패(제품 미검출, 글자 자리 부족 등 허용 목록 또는 전용 예외 `UserFacingError`)만 `실패: <한국어 이유>` + 종료코드 `2`**로 출력합니다.
  - 그 외 내부 검증 실패나 모델 예외(OOM 등)는 종료코드 `1` 이상으로 종료하고 상세 트레이스를 `create.log`에만 남긴 뒤, 서빙이 화면에 `"광고를 만들지 못했습니다. 다시 시도해 주세요."`를 내려줍니다.
- **부모 프로세스 동반 종료(`die_with_parent()`):**
  - 새 생성 CLI 진입점에도 `post_edit/run.py`(185~196줄 `[PR #74 기준]`)와 동일한 `prctl(PR_SET_PDEATHSIG, SIGKILL)` + `os.getppid() == 1` 검사를 넣어, 서빙 서버가 `pkill`이나 장애로 꺼져도 생성 프로세스가 GPU(L4 23GB)를 붙잡고 남지 않게 합니다.

#### (4) GPU 메모리 · 타임아웃 · 프리셋 예산

- **GPU 메모리 격리:** L4(23GB)에 서빙 상주 모델(약 10GB)과 광고 생성 모델(Qwen 등)을 함께 올릴 수 없으므로, 서빙은 광고 생성 서브프로세스를 반드시 **`Popen` + `gpu_released()`** 컨텍스트 안에서 실행합니다(`serving/api.py` 124~142줄 `[PR #74 기준]`). 종료 후 상주 모델 복구에 약 50초가 듭니다.
- **속도·품질 기본 프리셋:** 웹 대기 시간을 고려해 초기 생성의 기본 해상도(`1024x1024`), 생성 스텝 수, 자동 재시도 상한을 `models/generative_ai/ad_layers/settings.toml`에 고정하고 VM 실측 소요 시간을 기록합니다.
- **타임아웃:** `AD_CREATE_TIMEOUT = 600`초(10분, 단일 워커를 공유하므로 20분이면 다른 작업이 모두 멈추는 문제를 막기 위해 서빙 담당 제안 반영; 참고: 후수정 `EDIT_TIMEOUT`은 PR #74 기준 1200초). VM 실측 후 필요 시 조정합니다.

#### (5) VM 환경 자산 및 환경변수 주의사항

- 공용 `/data/venv` 추가 패키지(`models/generative_ai/ad_layers/requirements.txt` 1~6줄 `[PR #74 기준]`): `kiwipiepy==0.25.1`, `fonttools`, `playwright` + `playwright install --with-deps chromium`
- **음식 질감 LoRA 환경변수 및 경로 통일(필수 확인):**
  - PR #74 `serving/README.md`(16~23줄) 실행 명령에는 `USAGE_EXAMPLES_LORA_DIR`이 빠져 있어, 그대로 서버를 켜면 `image_texture`(`image_edits.py` 59줄)가 기본 경로에서 파일을 찾지 못해 `FileNotFoundError`로 실패합니다.
  - 또한 `ad_layers/settings.toml` 165줄 주석(`/data/models/lora`, 단수)과 `usage_examples/settings.toml` 7줄 주석(`/data/models/loras`, 복수)이 다릅니다. VM 실제 폴더에 `style-project.safetensors`(SHA-256 일치)가 어느 경로에 있는지 확인해 경로를 통일하고, `serving/README.md` 실행 명령에 `export USAGE_EXAMPLES_LORA_DIR=<실제 경로>`를 반드시 추가합니다.
- 한글 폰트: `settings.toml` 59~107줄 기준 **설정 키 10종**(실제 `data/fonts/` 내 `.ttf` 파일 **9개**, `noto_sans_kr`과 `noto_sans_kr_black`이 `NotoSansKR.ttf` 공유) 다운로드·렌더링 정상 확인.
- 필수 환경변수: `API_AD_DIR`(기본 `/data/outputs/ads`), `USAGE_EXAMPLES_LORA_DIR`, `OPENAI_API_KEY`, `HF_HOME`, `CAMERA_ANGLE_CODE_DIR`.

---

### 3-2. 서빙 ↔ 프런트엔드 계약

#### 공통 규약 (모든 광고 API 적용)

1. **키 이름과 오류 모양:** 기존 `docs/api-spec.md`와 동일하게 `snake_case`를 쓰고, 요청 거부(`404`/`409`/`422`/`502`)는 모두 `{ "detail": "화면에 그대로 보여 줄 한국어 문장 하나" }`를 반환합니다.
2. **결과 사진 주소(`image_url`) 원칙:** 모든 API(`GET /ads/{ad_id}`, `GET /ads`, `GET /ads/{ad_id}/edit/{plan_id}`, `GET /ads/{ad_id}/versions`, `POST /ads/{ad_id}/revert`)가 돌려주는 `image_url`은 **서버 도메인이 없는 루트 상대 경로(`/ads/{ad_id}/versions/{version}/ad.png`)**입니다.
   - 버전 이름은 `original`, `v1`, `v2`…로 단조 증가해 브라우저 이미지 캐시가 충돌하지 않습니다.
   - 프런트 `adApi.js`의 `absolute()`가 실서버 모드에서 `VITE_API_URL`을 앞에 붙여 `<img src>`용 전체 주소로 변환합니다(샘플 모드는 `blob:`/`data:` 그대로 반환).
3. **`--no-models` 서버 실행 시 동작:** 서버를 `--no-models`로 켠 경우 `POST /ads`는 `409` (`"지금 서버는 모델 없이 켜져 있어 광고를 만들 수 없습니다."`)로 거절합니다(글자·색감 등 `NO_GPU` 후수정은 기존 폴더가 있으면 동작 가능).

#### (1) 광고 API 전체 주소 요약

| 구분 | 방법 | 주소 | 하는 일 |
| --- | --- | --- | --- |
| **1차 MVP (신규)** | `POST` | `/ads` | 사진·상품 정보로 레이어 광고 최초 생성 요청 (`202`, `ad_id` 발급) |
| **1차 MVP (신규)** | `GET` | `/ads/{ad_id}` | 광고 생성 진행 상태(`queued`/`running`/`ready`/`failed`/`cancelled`), `stage`, `queue_position`, 진행 중 수정 `editing_plan_id` 조회 |
| **1차 MVP (신규)** | `POST` | `/ads/{ad_id}/cancel` | 생성 대기(`queued`) 또는 생성 중(`running`)인 광고 작업 취소 |
| **1차 MVP (권장)** | `GET` | `/ads` | 디스크(`API_AD_DIR`)에 저장된 완성 광고 목록 최신순 조회 |
| **PR #74 확정** | `POST` | `/ads/{ad_id}/edit` | 자연어 후수정 요청 해석(200자 이하, 5~10초) |
| **PR #74 확정** | `POST` | `/ads/{ad_id}/edit/{plan_id}/answer` | 되물음(`clarify`) 보기(`branch`) 답변 → 재해석 |
| **PR #74 확정** | `POST` | `/ads/{ad_id}/edit/{plan_id}/apply` | 확인된 수정 계획 비동기 실행 (`202`, 단일 워커 대기열 공유) |
| **PR #74 확정** | `GET` | `/ads/{ad_id}/edit/{plan_id}` | 수정 진행 상태(`planned`→`queued`→`running`→`done`\|`failed`), `queue_position`, `notes`, `error` |
| **PR #74 확정** | `GET` | `/ads/{ad_id}/versions` | 광고 버전 목록(`current`, `original`, `v1...`) |
| **PR #74 확정** | `POST` | `/ads/{ad_id}/revert` | 지정 버전으로 `current` 이동(버전 삭제 없음) |
| **PR #74 확정** | `GET` | `/ads/{ad_id}/versions/{version}/ad.png` | 버전별 완성 광고 PNG |
| **2차 선택** | `POST` | `/ads/{ad_id}/edit/{plan_id}/cancel` | 실행 대기/진행 중인 후수정 작업 취소 (`edit_process` `Popen` 전환 필요) |
| **2차 선택** | `POST` | `/ads/{ad_id}/publish` | 현재 버전(`current`) 광고를 팀 시연용 인스타그램 계정에 단건 게시 |

#### (2) 신규 핵심 API 상세 (1차 MVP)

##### `POST /ads` — 최초 광고 생성 요청

기존 `POST /jobs`(`serving/api.py` 563~617줄 `[PR #74 기준]`, `dev` 424~479줄)와 동일한 `multipart/form-data`와 사진 검증 규칙(jpg/png/webp, 10MB 이하, EXIF 회전 보정 후 긴 변 1024 축소)을 따릅니다.

| 이름 | 형식 | 필수 | 길이/범위 | 설명 |
| --- | --- | --- | --- | --- |
| `photo` | 파일 | 예 | 10MB 이하 | 제품 사진 (jpg, png, webp) |
| `product_name` | 문자열 | 예 | 1~50자 | 품목 이름 (예: 자연산 도미) |
| `unit` | 문자열 | 아니오(안건 2) | 30자 이하 | 판매 단위 (예: 1마리, 500g) |
| `price_krw` | 정수 | 예 | 1 이상 정수 | 가격(원) |
| `usage_example` | 문자열 | 아니오(안건 2) | 200자 이하 | 활용 예시 또는 한 줄 소개 |
| `notes` | 문자열 | 아니오 | 200자 이하 | 강조할 점·피할 표현 |
| `idea` | 문자열 | 아니오 | 200자 이하 | 원하는 광고 분위기·장면 한 줄 (예: "햇살 드는 나무 식탁 위") |

응답 (`202`):

```json
{ "ad_id": "20261209-143012-a1b2c3" }
```

- 입력 누락·형식·길이 초과 시 `422`와 한국어 `detail` 반환(예: `"제품 사진을 올려 주세요."`, `"품목 이름은 50자 이하로 적어 주세요."`, `"가격은 0보다 큰 숫자로 입력해 주세요."`, `"원하는 분위기 요청은 200자 이하로 적어 주세요."`).

##### `GET /ads/{ad_id}` — 광고 생성 상태 및 요약 조회

```json
{
  "ad_id": "20261209-143012-a1b2c3",
  "status": "running",
  "stage": "scene",
  "queue_position": null,
  "message": "",
  "current": null,
  "image_url": null,
  "editing_plan_id": null,
  "fields": {
    "product_name": "자연산 도미",
    "unit": "1마리",
    "price_krw": 25000,
    "usage_example": "회, 소금구이",
    "notes": ""
  },
  "created": "2026-12-09T14:30:12"
}
```

| 이름 | 설명 |
| --- | --- |
| `status` | `queued`(순서 기다림), `running`(만드는 중), `ready`(완료), `failed`(실패), `cancelled`(그만둠) |
| `stage` | `running`일 때 현재 단계: `brief`, `scene`, `typeset`, `compose` (첫 이벤트 수신 전 `null` 가능). 그 외 `null` |
| `queue_position` | `queued`일 때 내 앞에 남은 작업 수(`0` 이상 정수, `waiting.index(ad_id) + running`). 그 외 `null` |
| `message` | `failed`나 `cancelled`일 때 사장님께 보여 줄 한국어 문장. 그 외 빈 문자열 `""` |
| `current` | `ready`일 때 현재 활성 버전(`load_history(folder)["current"]` 실시간 조회). 완료 전 `null` |
| `image_url` | `ready`일 때 루트 상대 경로(`/ads/{ad_id}/versions/{current}/ad.png`). 완료 전 `null` |
| `editing_plan_id` | 이 광고에 대해 현재 `queued` 또는 `running` 상태인 후수정 계획 번호(`plan_id`). 진행 중인 수정이 없거나 서버 재시작으로 메모리 계획이 사라진 경우 `null`. 화면은 사진 수정 중 새로고침했을 때 이 값이 있으면 즉시 `GET /ads/{ad_id}/edit/{editing_plan_id}` 폴링을 재개 |
| `fields` | 상품 정보 5개 키(`product_name`, `unit`, `price_krw`, `usage_example`, `notes` 항상 존재). `ready` 이후에는 현재 활성 버전 `layout.json`에서 읽어 `text_rewrite` 변경 반영 |
| `created` | 생성 시각(ISO 8601). `layout.json["created"]`에서 읽고, 없으면 폴더/파일 `mtime` fallback |

- **`stage`별 화면 표준 표시 문구:**
  - `stage === null`(워커가 모델을 내리고 서브프로세스를 띄우는 직후): `"광고를 준비하는 중입니다"` (서빙이 `running` 진입 즉시 `stage = "brief"`로 세팅해도 화면은 `null` fallback 유지)
  - `brief`: `"광고 문구와 구도를 기획하는 중입니다"`
  - `scene`: `"상품에 맞는 배경 사진을 만드는 중입니다"`
  - `typeset`: `"잘 읽히는 자리에 글자를 배치하는 중입니다"`
  - `compose`: `"광고를 마무리하는 중입니다"`
- **디스크 복구 및 버전 동기화 규칙:**
  - 메모리에 작업 기록이 없더라도(서버 재시작 후 포함) `API_AD_DIR/{ad_id}/layout.json`이 디스크에 있으면 `404` 대신 `status: "ready"`로 복구 응답합니다. 디스크에도 없으면 `404` (`"없는 광고입니다."`).
  - **생성 중(`queued`/`running`)이던 광고는 아직 최종 폴더가 없으므로 서버 재시작 후 `404` (`"없는 광고입니다."`)**가 됩니다. 서버는 시작(`lifespan`) 시 `API_AD_DIR/.tmp/`를 비워 중단된 임시 파일과 `.staging` 잔여 폴더를 정리합니다.
  - 메모리에 기록이 남아 있더라도 `status === "ready"`이면 `current`, `image_url`, `fields`는 메모리 초기값이 아니라 항상 디스크의 `load_history(folder)["current"]`와 해당 활성 버전 `layout.json`에서 실시간으로 읽습니다. 동시에 메모리 `plans`에서 이 `ad_id`의 `queued`/`running` 계획이 있으면 그 `plan_id`를 `editing_plan_id`에 채우고, 없으면 `null`을 반환합니다.

##### `POST /ads/{ad_id}/cancel` — 최초 광고 생성 취소 (1차 MVP 포함)

단일 워커를 `/jobs`·`/ads`·`/apply`가 공유하므로, 생성 중 이탈 시 앞 작업이 수 분간 워커를 점유하는 문제(AD-95)를 막기 위해 1차 MVP에 포함합니다. 기존 `POST /jobs/{job_id}/cancel`(`serving/api.py` 504~530줄 `worker` `skip` 로직, 687~708줄 `cancel_job` `[PR #74 기준]`, `dev` 549~570줄) 패턴을 따릅니다. 보내는 값은 없습니다.

응답 (`200`):

```json
{ "ad_id": "20261209-143012-a1b2c3", "status": "cancelled" }
```

| 부를 때 상태 | 서버 동작 | 즉시 돌려주는 `status` | 최종 `GET /ads/{ad_id}` 상태 |
| --- | --- | --- | --- |
| `queued` | 대기열(`waiting`)에서 즉시 제외(`skip` 표시)하고 임시 사진 정리 | `"cancelled"` | `status: "cancelled"`, `message: "광고 만들기를 그만두었습니다."` |
| `running` | 실행 중인 생성 서브프로세스(`Popen`)에 종료 요청 후 `API_AD_DIR/.tmp/{ad_id}.staging` 및 임시 파일 정리. 프로세스 종료 + `gpu_released()` 상주 모델 복구(약 50초) 후 완료 | `"running"` | 복구 종료 후 `status: "cancelled"`, `message: "광고 만들기를 그만두었습니다."` |
| `ready` / `failed` / `cancelled` | 거부 | `409` (`"이미 끝난 작업입니다."`) | 변경 없음 |
| 없는 `ad_id` | 거부 | `404` (`"없는 광고입니다."`) | — |

- `running`에서 호출하면 바로 `"cancelled"`가 되지 않더라도 화면은 기다리지 않고 입력 화면으로 돌아가도 됩니다. 다음 작업은 모델 복구 시간(약 50초)만 기다린 뒤 바로 시작됩니다.

##### `GET /ads` — 저장된 완성 광고 목록 조회 (1차 MVP 권장)

```json
{
  "ads": [
    {
      "ad_id": "20261209-143012-a1b2c3",
      "product_name": "자연산 도미",
      "current": "v2",
      "version_count": 3,
      "image_url": "/ads/20261209-143012-a1b2c3/versions/v2/ad.png",
      "updated": "2026-12-09T14:42:10"
    }
  ]
}
```

- `API_AD_DIR` 아래 `layout.json`과 `ad.png`가 모두 있는 완성 폴더만 포함합니다(생성 중인 `queued`/`running` 작업이나 `.tmp/` 폴더는 제외). 만드는 중(`queued`/`running`)에 새로고침하는 경우는 목록에 안 나오므로 화면이 브라우저에 마지막 `ad_id`를 저장해 `GET /ads/{ad_id}`로 이어서 묻습니다(서버 변경 불필요).
- `current`는 `load_history(folder)["current"]`, `version_count`는 `1 + len(history["versions"])`, `product_name`은 현재 활성 버전 `layout.json["fields"]["product_name"]`에서 읽습니다.
- `updated`는 `edits/history.json`(있을 때)과 루트 `layout.json` 중 **더 최신 수정 시각**을 사용해 최신순으로 정렬합니다.

##### 2차 선택 경로 초안 (1차 제외, 필요 시 합의)

- **`POST /ads/{ad_id}/edit/{plan_id}/cancel`:** PR #74의 `edit_process`(`serving/api.py` 218~232줄)는 블로킹 `subprocess.run()`이므로, 후수정 실행 중 취소를 넣으려면 `Popen` 전환과 `plan.status`에 `"cancelled"` 상태 추가(`error: null`, 기존 `current` 버전 유지, 완료된 계획 취소 시 `409 "이미 끝난 작업입니다."`)가 필요합니다. **1차에 포함하지 않을 때의 화면 규칙:** 1단계 해석 확인 중(`status === "planned"`, `apply` 전) 취소는 서버 호출 없이 프런트에서 `plan`만 비우고, `apply` 이후(`queued`/`running`)에는 취소 버튼을 두지 않으며 다른 탭에 다녀와도 작업은 계속 진행되어 완료 후 목록(`GET /ads`)·버전에서 확인합니다.
- **`POST /ads/{ad_id}/publish`:** 레이어 광고는 `/jobs`와 달리 캡션·해시태그를 자동 생성하지 않으므로, 2차 포함 시 요청 `{ "version": "v2", "caption": "...", "hashtags": [] }`에서 `version` 생략 시 `current` 사용, `caption` 빈 문자열 허용(또는 상품명·가격 기본 문구), 동일 `(ad_id, version)` 중복 게시 `409` 방지, 게시 후 프런트 `MyFeed`(`feedApi.js`) 저장 여부를 함께 확정합니다.

---

#### (3) PR #74 기존 후수정 API 7종 연결 규약 및 JSON 예시

> `dev` 기반 병렬 개발을 위해 PR #74(`serving/api.py` 772~867줄 `[PR #74 기준]`)의 실제 요청·응답 모양을 직접 수록합니다.

##### 생성 폴링 vs 후수정 폴링 차이 비교 (프런트 주의)

| 구분 | 최초 생성 (`GET /ads/{ad_id}`) | 후수정 (`GET /ads/{ad_id}/edit/{plan_id}`) |
| --- | --- | --- |
| **상태값 (`status`)** | `queued`, `running`, `ready`, `failed`, `cancelled` | `planned`, `queued`, `running`, `done`, `failed` |
| **폴링 종료 조건** | `ready` \| `failed` \| `cancelled` | `done` \| `failed` |
| **진행 단계 (`stage`)** | 있음 (`brief`/`scene`/`typeset`/`compose`/`null`) | **없음** (응답에 `stage` 키 없음) |
| **실패 문구 필드** | `message` (정상 시 빈 문자열 `""`) | `error` (정상 시 `null`) |
| **예기치 못한 오류 기본 문구** | `"광고를 만들지 못했습니다. 다시 시도해 주세요."` | `"광고를 고치지 못했습니다. 이전 광고는 그대로입니다."` (`EDIT_FAILED`) |

##### `POST /ads/{ad_id}/edit` — 1단계 요청 해석 (일반 vs 되물음 `clarify` 비교)

요청: `{ "request": "제목 크게, 배경은 바다로" }` (공백 제외 1~200자, `MAX_REQUEST = 200`).

> **핵심 주의:** 서버는 `clarify`가 있든 없든 **항상 `"status": "planned"`**를 돌려줍니다(서버 상태에 `"clarifying"`은 없음). 화면은 반드시 **`plan.clarify.length > 0`**인지로 되물음 UI를 분기해야 합니다. 또한 복합 요청에서는 **확정된 `steps`와 모호한 `clarify`가 동시에 채워져 올 수 있습니다.**

- **케이스 A — 일반 응답 (`clarify` 비어 있음 → 바로 확인 화면):**

```json
{
  "plan_id": "3f9a1c2b7d10",
  "status": "planned",
  "request": "제목 더 크게, 배경은 바다로",
  "base": "original",
  "steps": [
    {
      "branch": "image_background",
      "label": "배경",
      "layer": "image",
      "summary": "배경을 바닷가로 바꿉니다",
      "arguments": { "scene": "a sunny beach" }
    },
    {
      "branch": "text_size",
      "label": "글자 크기",
      "layer": "text",
      "summary": "제목을 1.3배로 키웁니다",
      "arguments": { "role": "headline", "scale": 1.3 }
    }
  ],
  "clarify": [],
  "version": null,
  "notes": [],
  "error": null,
  "image_url": null
}
```

- **케이스 B — 되물음(`clarify`) 포함 응답 (복합 요청 부분 확정 예시):**

```json
{
  "plan_id": "8a4d2e9f1b03",
  "status": "planned",
  "request": "제목 크게, 느낌도 좀 바꿔줘",
  "base": "original",
  "steps": [
    {
      "branch": "text_size",
      "label": "글자 크기",
      "layer": "text",
      "summary": "제목을 1.2배로 키웁니다",
      "arguments": { "role": "headline", "scale": 1.2 }
    }
  ],
  "clarify": [
    {
      "question": "'느낌도 좀 바꿔줘'에서 무엇을 바꿀까요?",
      "choices": [
        { "branch": "image_tone", "label": "색감·밝기" },
        { "branch": "text_font", "label": "폰트" },
        { "branch": "image_lighting", "label": "조명" }
      ]
    }
  ],
  "version": null,
  "notes": [],
  "error": null,
  "image_url": null
}
```

- **케이스 C — `POST /ads/{ad_id}/edit/{plan_id}/answer` 응답 (되물음 답변 후 재해석):**
  - 요청: `{ "answers": ["text_font"] }` (`clarify` 배열 순서대로 각 보기의 `branch`를 1개씩 전송, 되묻기는 최대 1회).
  - 응답: 위와 동일한 키 구조에서 `"clarify": []`로 비워지고, 기존 `steps`와 새로 해석된 단계가 합쳐져 실행 순서(사진 → 글자)로 정렬된 `status: "planned"` 객체가 옵니다.

```json
{
  "plan_id": "8a4d2e9f1b03",
  "status": "planned",
  "request": "제목 크게, 느낌도 좀 바꿔줘",
  "base": "original",
  "steps": [
    {
      "branch": "text_font",
      "label": "폰트",
      "layer": "text",
      "summary": "제목 폰트를 부드러운 명조 느낌으로 바꿉니다",
      "arguments": { "tone": "elegant" }
    },
    {
      "branch": "text_size",
      "label": "글자 크기",
      "layer": "text",
      "summary": "제목을 1.2배로 키웁니다",
      "arguments": { "role": "headline", "scale": 1.2 }
    }
  ],
  "clarify": [],
  "version": null,
  "notes": [],
  "error": null,
  "image_url": null
}
```

- **케이스 D — 빈 계획 (`steps: []`, `clarify: []`):**
  - 해석 결과가 비어 있으면 `apply` 호출 시 `409`가 나므로, 화면은 `"이대로 수정하기"` 버튼 대신 `"고칠 내용을 찾지 못했습니다. 다시 적어 주세요."` 안내와 재입력창을 보여 줍니다.
  - **서빙 공유 메모(PR #74 엣지 케이스):** `serving/api.py`의 `answer_clarify()`(215줄)와 `edit_answer()`(817줄)는 재해석 시 LLM 인자 검증이 깨지면 해당 조각이 빠져 `steps`가 줄거나 빈 배열이 될 수 있습니다. 서빙 담당은 재시도 또는 안내 보강을 함께 점검합니다.

##### `POST /ads/{ad_id}/edit/{plan_id}/apply` & `GET /ads/{ad_id}/edit/{plan_id}` — 2단계 실행 및 폴링

- `apply` 요청: 본문 없음 → 응답 `202 { "plan_id": "3f9a1c2b7d10" }`.
- `GET .../edit/{plan_id}` 응답 (`status: "done"` 예시):

```json
{
  "plan_id": "3f9a1c2b7d10",
  "status": "done",
  "request": "제목 더 크게, 배경은 바다로",
  "base": "original",
  "steps": [ ... ],
  "clarify": [],
  "queue_position": null,
  "version": "v1",
  "notes": [
    "바뀐 사진에서 글자가 잘 안 읽혀 글자 자리와 색을 다시 맞췄어요."
  ],
  "error": null,
  "image_url": "/ads/20261209-143012-a1b2c3/versions/v1/ad.png"
}
```

- **대기 순서(`queue_position`) 표시 규칙:** `status === "queued"`일 때 `queue_position > 0`이면 `"순서를 기다리는 중입니다 (앞에 N개)"`, `queue_position === 0` 또는 `null`이면 `"순서를 기다리는 중입니다"`로 표시합니다(워커가 막 꺼내기 직전 `0`이 올 수 있으므로 `"앞에 0개"` 금지).
- **빠른 수정 vs 사진 수정 예상 시간 판별식:** 색감·밝기(`image_tone`)는 `layer`가 `"image"`이지만 GPU 없이 수 초 만에 끝나는 `NO_GPU` 분기(`post_edit/run.py` 32줄)입니다. 화면은 반드시 아래 식으로 예상 시간을 나눕니다.
  - `plan.steps.every(s => s.layer === "text" || s.branch === "image_tone")` → **빠른 수정 (약 10초)**
  - 그 외 사진 분기가 1개라도 포함 → **사진 수정 (약 2~3분)**
- **완료 알림(`notes`) 표시:** `done` 응답에 `notes`가 비어 있지 않으면(실물 변형 주의, 자동 재조판, 색 대비 보정 등) 광고 아래 알림 배너로 빠짐없이 보여 줍니다.
- **동시 `apply` 방지(경쟁 조건 가드) 및 새로고침 복구:** PR #74 `edit_apply`에는 같은 `ad_id`에 이미 `queued`/`running` 계획이 있는지 확인하는 가드가 빠져 있습니다. 서빙은 같은 `ad_id`에 진행 중인 계획이 있으면 `409` (`"광고를 고치는 중이라 끝난 뒤에 다시 고칠 수 있습니다."`)로 즉시 거절하고 `GET /ads/{ad_id}`의 `editing_plan_id`에 해당 진행 중 `plan_id`를 내려줍니다. 화면은 수정 `queued`/`running` 중 새 `/edit`·`/apply`와 `revert`를 잠그고, 사진 수정(2~3분) 중 새로고침으로 `plan_id`를 잃었더라도 `GET /ads/{ad_id}`의 `editing_plan_id`를 받아 즉시 `GET /ads/{ad_id}/edit/{editing_plan_id}` 폴링을 이어갑니다.

##### `GET /ads/{ad_id}/versions` & `POST /ads/{ad_id}/revert` — 버전 목록 및 되돌리기

- `POST /ads/{ad_id}/revert` 요청: `{ "version": "original" }` (`current`만 이동, 어떤 버전도 삭제하지 않음).
- `GET .../versions` 및 `POST .../revert` 공통 응답 (`200`):

```json
{
  "current": "original",
  "versions": [
    {
      "id": "original",
      "parent": null,
      "request": "",
      "notes": [],
      "created": null,
      "image_url": "/ads/20261209-143012-a1b2c3/versions/original/ad.png"
    },
    {
      "id": "v1",
      "parent": "original",
      "request": "제목 더 크게, 배경은 바다로",
      "notes": ["바뀐 사진에서 글자가 잘 안 읽혀 글자 자리와 색을 다시 맞췄어요."],
      "created": "2026-12-09T14:35:10",
      "image_url": "/ads/20261209-143012-a1b2c3/versions/v1/ad.png"
    }
  ]
}
```

#### (4) 오류 코드별 화면 복구 규칙

| HTTP 코드 | 발생 상황 | `detail` 예시 | 화면 복구 동작 |
| --- | --- | --- | --- |
| `404` | 없는 `ad_id`, 생성 중(`queued`/`running`)이던 광고가 서버 재시작으로 소실, 없는 버전 이미지(`GET .../versions/{version}/ad.png`), 서버 재시작으로 메모리 `plans` 소실 | `"없는 광고입니다."`<br>`"없는 버전입니다."`<br>`"없는 수정 계획입니다."` | 생성 폴링 중 `404`면 `"서버가 다시 켜져 작업을 찾을 수 없습니다. 다시 시도해 주세요"` 안내, `plan_id` `404`면 `GET /ads/{ad_id}/versions`로 최신 광고를 유지한 채 `"수정 요청을 다시 입력해 주세요"` 안내 |
| `409` | `clarify`가 없는데 `/answer` 호출 | `"답할 질문이 없습니다."` | 현재 계획 상태 기준으로 확인 단계 재렌더링 |
| `409` | `clarify` 미답변 상태에서 `/apply` 호출 | `"되물은 질문에 먼저 답해 주세요."` | 되물음 선택 영역으로 스크롤/강조 |
| `409` | `steps`가 비어 있는 계획 `/apply` 호출 | `"고칠 내용을 찾지 못했습니다. 다시 적어 주세요."` | 수정 입력창으로 복귀해 다시 적도록 안내 |
| `409` | 해석(`base`) 이후 다른 수정·되돌리기가 먼저 실행됨 | `"그사이 광고가 바뀌었습니다. 다시 요청해 주세요."` | `GET /ads/{ad_id}/versions` 자동 재조회해 최신 버전 표시 + 현재 계획 폐기 후 재요청 유도 |
| `409` | 같은 `plan_id` 중복 `/apply` 또는 같은 `ad_id` 수정 진행 중 추가 `/apply` | `"이미 실행한 수정 계획입니다."`<br>`"광고를 고치는 중이라 끝난 뒤에 다시 고칠 수 있습니다."` | 진행 중인 `GET .../edit/{plan_id}` 폴링 유지 및 입력/버튼 잠금(`plan_id`가 없으면 `GET /ads/{ad_id}`로 `editing_plan_id`를 조회해 폴링 재개) |
| `409` | 수정 `queued`/`running` 중 `revert` 시도 또는 이미 끝난 생성 작업 `/cancel` | `"광고를 고치는 중이라 끝난 뒤에 되돌릴 수 있습니다."`<br>`"이미 끝난 작업입니다."` | 진행 중 되돌리기 버튼 비활성화, `/cancel` `409`는 무시하고 최신 상태 표시 |
| `409` | `--no-models` 서버에서 `POST /ads` 호출 | `"지금 서버는 모델 없이 켜져 있어 광고를 만들 수 없습니다."` | 안내 배너 표시 |
| `422` | 빈 요청, 길이 초과, 보기 외 `answer`, `POST .../revert`에 없는 버전, 사진 규격 오류 | `"요청은 200자 이하로 적어 주세요."`<br>`"없는 버전입니다."` | 서버 `detail` 문장을 그대로 표시하고 입력값 유지 |
| `502` / `500` | `/edit`·`/answer` OpenAI 호출 실패 또는 예기치 못한 서버 오류 | `"수정 요청을 해석하지 못했습니다. 다시 시도해 주세요."` | 서빙이 한국어 `detail`로 감싸 반환, 화면은 입력값 유지한 채 재시도 유도 |
| 네트워크 끊김 | 폴링 중 일시적 연결 단절 | — | `postApi.js`처럼 최대 3회(`POLL_RETRIES`) 재시도 후 `"서버에 연결하지 못했습니다. 잠시 뒤 다시 시도해 주세요."` 표시 |

---

### 3-3. 프런트엔드 내부 계약

현재 프런트엔드는 `frontend/src/App.jsx`와 `frontend/src/hooks/useApp.js`를 중심으로 **공통 훅을 데스크톱(`DesktopApp.jsx`)과 모바일(`MobileApp.jsx`)이 공유**하는 구조입니다.

#### (1) 화면 진입 위치(안건 1)

| 선택지 | 구조 | 장점 | 주의점 |
| --- | --- | --- | --- |
| **안 A (권장): 별도 탭 분리** | `useApp.js`의 `TABS`에 `{ id: 'ad', label: '광고 만들기' }` 추가, `DesktopApp`·`MobileApp`의 `PAGES`에 `AdStudio` 연결 | 기존 `CreatePost`(3단계 게시글 만들기) 시연 흐름을 전혀 건드리지 않아 안전함. 저장된 광고 목록(`GET /ads`)으로 바로 들어가 후수정하기 쉬움 | `MobileApp.jsx`에서 `PAGES`(12줄)뿐 아니라 **`SHORT_LABELS`(15줄, 예: `ad: '광고'`)와 `TabIcon`(17~45줄) 아이콘 분기**를 함께 추가해야 함(미수정 시 `feed` 격자 아이콘 중복) |
| **안 B: `CreatePost` 안 모드 통합** | `CreatePost.jsx` 상단에 `[SNS 게시글 / 레이어 광고]` 전환 탭 추가 | 전체 탭 수 3개 유지 | `CreatePost` 상태(`useCreatePost`)와 광고 상태(`useAdStudio`) 전환 시 진행 중 작업 취소·유지 처리가 복잡해짐 |

#### (2) 모듈 및 공통 훅 계약

- **`frontend/src/api/adApi.js` (신규):**
  - 기존 `frontend/src/api/postApi.js`(15~50줄) 규약을 따릅니다: `VITE_API_URL`, `USE_SAMPLE`, `POLL_MS`(예시 500ms / 실서버 2000ms), `POLL_RETRIES = 3`, `CONNECTION_ERROR = '서버에 연결하지 못했습니다. 잠시 뒤 다시 시도해 주세요.'`, `absolute()`, `errorMessage(response, fallback)`.
  - **`errorMessage()` fallback 분리:** `'게시글을 만들지 못했습니다...'` 대신 호출 맥락별 기본 문구(`'광고를 만들지 못했습니다. 다시 시도해 주세요.'`, `'수정 요청을 처리하지 못했습니다. 다시 시도해 주세요.'`)를 넘깁니다.
  - **반환 키 관례:** `createAd()`는 기존 `createPostJob()`(75~76줄)과 동일하게 `{ adId }`를 반환하고, 그 외 조회 응답(`getAd`, `listAds`, `planAdEdit`, `answerAdEdit`, `getAdEditStatus`, `getAdVersions`, `revertAdVersion`)은 API의 `snake_case`를 그대로 유지합니다.
  - **`absolute()` 변환 필수 대상 4곳 (중첩 배열 누락 금지):**
    1. `getAd()` → `ad.image_url`
    2. `planAdEdit()` / `answerAdEdit()` / `getAdEditStatus()` → `plan.image_url`
    3. `listAds()` → `body.ads[].image_url`
    4. `getAdVersions()` / `revertAdVersion()` → `body.versions[].image_url`
  - 외부 제공 함수(1차 MVP): `createAd`, `getAd`, `cancelAd`, `listAds`, `planAdEdit`, `answerAdEdit`, `applyAdEdit`, `getAdEditStatus`, `getAdVersions`, `revertAdVersion`.
- **`frontend/src/api/sampleAdServer.js` (신규 — 광고 전용 모의 서버 분리):**
  - 기존 `frontend/src/api/sampleServer.js`가 이미 250줄을 넘어 광고 예시 응답은 별도 파일(`sampleAdServer.js`)로 분리합니다. `VITE_API_URL`이 비어 있을 때도 화면 개발과 UI 시연이 끝까지 돌도록 모의 응답을 제공합니다.
  - 최소 포함 시나리오:
    1. 광고 생성: `queued`(`queue_position: 1` → `0`) → `running`(`stage` 순차 전이) → `ready` + `cancelAd` 호출 시 `cancelled`
    2. 일반 수정: `clarify: []`, 빠른 수정(`text_size`/`image_tone`)과 사진 수정(`image_background`) 각각 `done`(`v1`, `notes` 포함) + 수정 진행 중 `getAd()`에서 `editing_plan_id` 반환
    3. 되물음 수정(복합 요청 부분 확정): 특정 키워드(예: `"느낌"`) 입력 시 `steps` 1개 + `clarify` 1개(`status: "planned"`) → `answer` → 합쳐진 `steps` + `clarify: []` → `apply`
    4. 버전 되돌리기: `versions` 목록 반환 및 `revert`로 `current` 이동
    5. 오류 시뮬레이션: `409` 충돌 또는 `failed` 테스트용 분기(예: `"오류 테스트"`)
- **`frontend/src/hooks/useAdStudio.js` (신규, 데스크톱·모바일 공용):**
  - `useCreatePost.js`처럼 **동작과 상태만** 담고 UI 마크업은 페이지 컴포넌트에 둡니다.
  - 관리 상태: `ads`(목록), `adId`, `adStatus`(`idle`/`queued`/`running`/`ready`/`failed`/`cancelled`), `stage`, `queuePosition`, `versions`, `currentVersion`, `editInput`(200자 제한), `plan`(`null` 또는 해석 결과), `editStatus`(`idle`/`planning`/`planned`/`queued`/`running`/`done`/`failed` — 되물음 UI 여부는 `Boolean(plan?.clarify?.length)`로 파생), `notes`, `error`.
  - 새로고침 복구: 생성 중(`queued`/`running`) 새로고침은 브라우저 저장소에 보관한 마지막 `ad_id`로 `getAd()` 폴링을 이어가고, 완료된 광고에서 사진 수정 중 새로고침은 `getAd()`의 `editing_plan_id`가 `null`이 아닐 때 `getAdEditStatus(adId, editing_plan_id)` 폴링을 자동 재개합니다.
  - 폴링 정리: 컴포넌트 언마운트·다른 광고 선택 시 활성 타이머를 반드시 정리하고, `409` 응답 시 `getAdVersions`를 자동 재호출해 최신 상태와 동기화합니다.
  - 컴포넌트 재사용: 사진 업로드는 기존 `frontend/src/components/PhotoDrop.jsx`(1~76줄), 상품 입력 폼 패턴은 `frontend/src/pages/createPost/InputStep.jsx`(1~111줄)을 재사용합니다.

---

## 4. 서빙 담당 & 화면 담당 검수·합의 체크리스트 (의사결정 안건표)

아래 8개 안건에 대해 서빙·화면·모델 담당이 **OK** 또는 **선택지(A/B)**로 답하면 바로 본 구현에 들어갑니다.

| 번호 | 안건 | 권장안 (A) | 대안 (B) | 결정 담당 | 합의 상태 |
| --- | --- | --- | --- | --- | --- |
| **1** | **화면 진입 구조** | `DesktopApp`·`MobileApp` 탭에 `광고 만들기` 별도 메뉴 추가(`MobileApp` 12~45줄 `PAGES`·`SHORT_LABELS`·`TabIcon` 함께 수정) | `CreatePost` 안에 모드 전환 탭으로 통합 | 화면 (공유: 서빙) | [ ] 대기 |
| **2** | **최초 광고 생성 입력 필드** | 필수: `photo`, `product_name`(50자), `price_krw` / 선택: `unit`(30자), `usage_example`(200자), `notes`(200자), `idea`(200자). 비율은 1차 `1024x1024` 고정 | `unit`·`usage_example`까지 기존 `POST /jobs`와 동일하게 필수로 통일 + 비율(`1:1`/`4:5`) 선택 추가 | 모델 · 화면 · 서빙 | [ ] 대기 |
| **3** | **`GET /ads` 목록 API 포함 여부** | **1차(MVP) 포함.** 완성 폴더만 `edits/history.json` 포함 최신순 반환. 생성 중(`queued`/`running`) 새로고침은 화면이 마지막 `ad_id`를 브라우저에 저장해 복구 | 1차 제외, `localStorage`에 마지막 `ad_id`만 저장 | 서빙 · 화면 | [x] 서빙·화면 합의 |
| **4** | **취소(`/cancel`)·인스타 게시(`/publish`) 범위** | **1차(MVP)에 최초 생성 취소(`POST /ads/{ad_id}/cancel`)와 이미지 내려받기 포함.** 후수정 실행 중 취소(`/edit/{plan_id}/cancel`, `Popen` 전환 필요)와 인스타 게시(`/publish`)는 2차 | 1차에 후수정 취소와 `POST /ads/{ad_id}/publish`까지 모두 포함 | 서빙 · 화면 | [x] 1차 생성 취소 포함 확정 (2차 항목 확인) |
| **5** | **단일 워커 대기열 및 예상 시간 안내 기준** | `queue_position > 0`이면 `"순서를 기다리는 중입니다 (앞에 N개)"`, `0`이면 `"순서를 기다리는 중입니다"`. 예상 시간은 최초 생성 3분 / `NO_GPU`(`text`·`image_tone`) 10초 / 사진 수정 2~3분 상수 적용 | 별도 안내 없이 단순 로딩 스피너만 표시 | 서빙 · 화면 | [ ] 대기 |
| **6** | **원본 `input.png` 보관 방식 및 문서 정리** | 서빙은 임시 경로(`.tmp/{ad_id}.png`)로 전달, 생성 CLI가 **같은 디스크 아래 고정 스테이징 폴더(`API_AD_DIR/.tmp/{ad_id}.staging`)**에 `input.png`까지 모아 원자적 `rename`(충돌 방지 및 취소 시 서버 정리 가능). `docs/api-spec.md` 323줄 및 PR #74 `test_api.py` 1004줄의 옛 `input.png` 필수 문구 정리 | `input.png` 저장하지 않고 옛 문구만 삭제 | 모델 · 서빙 | [x] 서빙 OK (고정 스테이징 경로 반영) |
| **7** | **서버 재시작·새로고침 복구 기준** | `plans`(진행 전 계획)와 **생성 중(`queued`/`running`)이던 광고**는 서버 재시작 후 `404`(서버 켤 때 `API_AD_DIR/.tmp/` 비우기). 완성 광고(`layout.json`, `created` 포함)와 이력(`edits/history.json`)은 디스크 영속 복구. **사진 수정 중 새로고침**은 `GET /ads/{ad_id}`의 `editing_plan_id`로 폴링 재개, **생성 중 새로고침**은 브라우저 저장 마지막 `ad_id`로 복구 | `plans`까지 JSON 파일로 디스크 영속화 | 서빙 · 화면 | [x] 서빙·화면 반영 완료 |
| **8** | **통합 작업 순서** | ① 본 계약 확정(안건 1~7) → ② 3역할 병렬 개발(모델: 단일 CLI+검증 / 서빙: `/ads` 4종+VM 패키지 / 화면: 본 문서 예시 기반 `sampleAdServer.js` 선구현) → ③ PR #74 머지 후 VM 실서버 E2E 완주 | 모델 CLI 완료 후 서빙, 서빙 완료 후 화면 순차 진행 | 모델 · 서빙 · 화면 | [ ] 대기 |

---

## 5. 검증 및 완료 조건 (Acceptance Criteria)

### 5-1. 역할별 완료 기준

- **생성형 모델 담당**
  - [ ] `scene_ad.py` 직하위 출력 구조 기반 단일 생성 CLI 1개로 임시 경로 사진 + `fields.json`을 받아 같은 디스크 아래 고정 스테이징 폴더(`API_AD_DIR/.tmp/{ad_id}.staging`)에서 생성 뒤 `API_AD_DIR/{ad_id}/`로 원자적 `rename` 완료한다(`input.png` 포함).
  - [ ] 생성 결과에 `layout.json`(필수 키·`created` 포함), `ad.png`, `background.png`, `artwork`(`scene.png`), 비어 있지 않은 `foreground.png`, `text_*.png`가 모두 있는지 자동 검증 테스트가 통과한다.
  - [ ] 사용자용 실패만 `실패: <한국어 이유>` + 종료코드 `2`로 내보내고(내부 `ValueError` 직접 노출 방지), `die_with_parent()`가 적용되어 있다.
  - [ ] 기본 프리셋(`settings.toml`)으로 VM에서 생성 1회 소요 시간과 최대 VRAM을 측정해 UI 예상 시간 상수에 반영한다.
  - [ ] VM 실제 LoRA 폴더(`/data/models/lora` vs `/data/models/loras`)를 통일해 `style-project.safetensors`(해시 일치), 한글 폰트(설정 10종 / 파일 9개), `playwright` Chromium 동작을 확인한다.
- **서빙 담당**
  - [ ] `POST /ads`, `GET /ads/{ad_id}`, `POST /ads/{ad_id}/cancel`, (합의 시) `GET /ads`가 구현되고 `docs/api-spec.md` 및 `serving/tests/test_api.py`에 반영된다.
  - [ ] `POST /ads`는 임시 경로(`.tmp/`)로 전달하고 서버 시작 시 `API_AD_DIR/.tmp/`를 비우며, 생성 서브프로세스가 `Popen` + `gpu_released()` 안에서 돌고(`AD_CREATE_TIMEOUT = 600`초) 취소·타임아웃 종료 시 `.tmp/{ad_id}.staging` 정리 및 기존 모델 복구가 정상 동작한다.
  - [ ] `GET /ads/{ad_id}`와 `GET /ads`가 `ready` 시 디스크의 `load_history()`·현재 활성 버전 `layout.json`을 실시간으로 읽어 서버 재시작·`text_rewrite`·`revert` 이후에도 상태가 일치하며, `GET /ads/{ad_id}`는 이 광고에 `queued`/`running` 중인 후수정 계획이 있으면 `editing_plan_id`(없으면 `null`)를 반환한다.
  - [ ] 같은 `ad_id` 동시 `apply` `409` 가드, `/edit`·`/answer` OpenAI 오류 한국어 래핑, `--no-models` 시 `POST /ads` `409` 처리, `docs/api-spec.md` 323줄 문구 정리가 완료된다.
  - [ ] VM 공용 `/data/venv`에 `kiwipiepy==0.25.1`, `fonttools`, `playwright`(+ Chromium)가 설치되고, `serving/README.md` 실행 명령에 `USAGE_EXAMPLES_LORA_DIR`과 `API_AD_DIR`이 반영된다.
- **프런트엔드 담당**
  - [ ] `adApi.js`(4곳 `absolute()` 변환·`{ adId }` 반환·맥락별 `errorMessage`), `sampleAdServer.js` 광고 전용 모의 서버, `useAdStudio.js` 공통 훅이 구현되어 샘플 모드에서도 전체 흐름이 동작한다.
  - [ ] 데스크톱·모바일(`PAGES`·`SHORT_LABELS`·`TabIcon` 포함) 모두에서 생성 입력 → 대기(`stage` 문구, `queue_position` `0` 처리, 예상 시간, **생성 취소**) → 2단계 후수정(`clarify` 복합 부분 확정 포함, `NO_GPU` 10초 vs 사진 2~3분 판별) → `notes` 배너 → 버전 타임라인·`revert` → 내려받기가 동작한다.
  - [ ] `409` 충돌(그사이 광고 변경, 수정 중 되돌리기·중복 실행 차단), `failed`, `404`(서버 재시작) 시 기존 광고를 깨뜨리지 않고 복구 안내가 뜨며, 생성 중 새로고침(브라우저 저장 `ad_id`)과 사진 수정 중 새로고침(`GET /ads/{ad_id}`의 `editing_plan_id`) 모두 폴링을 이어간다.

### 5-2. VM 실서버 E2E 통과 시나리오 (1회 완주)

실제 VM 서버(`127.0.0.1:8003`, 실제 모델 로드 상태)와 React 화면을 SSH 터널로 연결해 아래 순서를 한 번에 통과합니다.

1. **생성 취소 확인:** `POST /ads` 호출 뒤 대기/생성 중 `POST /ads/{ad_id}/cancel` 호출 → `cancelled` 전이 및 다음 요청 정상 시작 확인.
2. **최초 광고 생성:** 사진 업로드 + 상품 정보 입력 → `POST /ads`(`202`) → `GET /ads/{ad_id}` 폴링(`stage` 갱신 확인) → `ready` 및 `original` 광고 이미지 표시.
3. **빠른 후수정(`NO_GPU`, 수 초):** `"제목 좀 더 크게 해줘"` 또는 `"사진 좀 밝게"`(`image_tone`) → `POST /edit` 해석 확인 → `POST /apply` → 수 초 내 `v1` 완료 및 이미지 갱신.
4. **모호한 요청 되물음(`clarify`):** 복합 요청(예: `"제목 크게, 느낌도 좀 바꿔줘"`) 입력 → 확정 `steps` + `clarify` 보기 표시 → 선택 후 `POST /answer` → 합쳐진 최종 `steps` 확인 후 적용(`v2`).
5. **생성형 사진 후수정(GPU 서브프로세스, 수 분):** `"배경을 따뜻한 나무 식탁으로 바꿔줘"` → `POST /apply` → 다른 작업과 겹칠 때 `queue_position` 표시 확인 → 완료 시 `v3` 및 `notes`(있을 경우) 배너 확인.
6. **버전 되돌리기:** 타임라인에서 `v1` 또는 `original` 클릭 → `POST /revert` → 화면 이미지 즉시 전환, 기존 `v1`~`v3` 목록이 지워지지 않음 확인.
7. **서버 재시작 복구:** 서버 재시작 후 `GET /ads`·`GET /ads/{ad_id}`·`GET /ads/{ad_id}/versions`로 기존 광고와 `v1`~`v3` 이력이 그대로 열리고 새 후수정을 이어갈 수 있음 확인.

### 5-3. 기존 기능 무영향(회귀) 확인

- **기존 게시글 만들기 시연 흐름:** `POST /jobs` → `GET /jobs/{job_id}`(대표 사진 보정 + 각도 사진 + 활용 예시 사진 + 문구·해시태그) → `redo`/`cancel` → `publish`가 기존과 동일하게 동작함을 확인합니다(PR #74에서도 `usage_photo_process` 원형을 그대로 유지함).
- **대표 사진 보정 회귀 1회 확인:** PR #74에서 수정된 `models/generative_ai/photo_retouch/cleanup.py`(26~37줄 `inpaint`, 구멍 밖 픽셀 원본 유지 `[PR #74 기준]`)가 기존 대표 사진 보정 결과에 악영향이 없는지 VM에서 1회 확인합니다.

---

## 6. 참고 코드 위치

### 6-1. 현재 `dev` 기준 코드

| 구분 | 상대 경로 | 줄 범위 / 핵심 심볼 |
| --- | --- | --- |
| 생성 진입 후보 (장면 광고, 권장 기반) | `models/generative_ai/ad_layers/scene_ad.py` | 2694~3638줄 `make_scene_ad`(2700·3637줄 원자적 `rename`), 3660~3705줄 `main` |
| 생성 진입 후보 (서체 배치) | `models/generative_ai/ad_layers/typeset.py` | 66~95줄 `subject_mask`, 297~507줄 `typeset`, 694~718줄 `main` |
| 생성 진입 후보 (스튜디오 루프) | `models/generative_ai/ad_layers/studio.py` | 209~503줄 `run_studio`(중첩 폴더 구조), 513~542줄 `main` |
| 생성 진입 후보 (구형 템플릿) | `models/generative_ai/ad_layers/make_ad.py` | 38~87줄 `make_ad`(후수정 비호환), 136~170줄 `main` |
| 레이어 합성 규약 | `models/generative_ai/ad_layers/layers.py` | 112~155줄 `compose`, 166~171줄 `save_layout`·`load_layout` |
| 기존 서빙 API (`dev`) | `serving/api.py` | 120~158줄 `usage_photo_process`, 361~403줄 `worker`, 424~479줄 `create_job`, 549~632줄 `cancel`·`publish` |
| 기존 API 명세 (`dev`) | `docs/api-spec.md` | 11~25줄 주소 표, 30~118줄 `/jobs`, 254~272줄 `/cancel` |
| 앱 진입·공통 상태 | `frontend/src/App.jsx`, `frontend/src/hooks/useApp.js` | `App.jsx` 1~13줄, `useApp.js` 10~60줄 `TABS`·`useApp` |
| 데스크톱·모바일 화면 틀 | `frontend/src/desktop/DesktopApp.jsx`, `frontend/src/mobile/MobileApp.jsx` | `DesktopApp.jsx` 11줄·41~53줄, `MobileApp.jsx` 12~45줄(`PAGES`·`SHORT_LABELS`·`TabIcon`)·94~108줄 |
| 게시글 API·모의 서버·진행 문구 | `frontend/src/api/postApi.js`, `sampleServer.js`, `postProgress.js` | `postApi.js` 15~125줄, `sampleServer.js` 1~252줄, `postProgress.js` 11~35줄(`STAGE_TEXT`, `queue_position`) |
| 게시글 훅·입력·결과·피드 | `frontend/src/hooks/useCreatePost.js`, `frontend/src/pages/CreatePost.jsx` | `useCreatePost.js` 1~272줄, `CreatePost.jsx` 1~46줄 |
| 재사용 UI 컴포넌트 | `frontend/src/components/PhotoDrop.jsx`, `frontend/src/pages/createPost/InputStep.jsx`, `ResultStep.jsx`, `frontend/src/pages/MyFeed.jsx` | `PhotoDrop.jsx` 1~76줄, `InputStep.jsx` 1~111줄, `ResultStep.jsx` 1~179줄, `MyFeed.jsx` 1~41줄 |

### 6-2. PR #74 기준 코드 (`feature/post-edit-pipeline`, 커밋 `10f7fe9`)

> 아래 파일과 줄 번호는 모두 `[PR #74 기준]`이며, 아직 `dev`에는 반영되지 않았습니다.

| 구분 | 상대 경로 | 줄 범위 / 핵심 심볼 (`[PR #74 기준]`) |
| --- | --- | --- |
| 후수정 라우터 | `models/generative_ai/ad_layers/post_edit/router.py` | 102~145줄 `Retriever`, 204~251줄 `plan_parts`·`plan` |
| 수정 분기 정의 (17종) | `models/generative_ai/ad_layers/post_edit/branches.toml` | 1~435줄 |
| 사진 수정 분기 (9종) | `models/generative_ai/ad_layers/post_edit/image_edits.py` | 54~65줄 `texture_lora`, 83~108줄 `Tools`, 113~130줄 `scene_path`·`read_subject`, 208~706줄 각 분기 및 `EDITS`(684~701줄 `angle`) |
| 글자 수정 분기 (8종) | `models/generative_ai/ad_layers/post_edit/text_edits.py` | 336~410줄 `apply_overrides`·`retext`, 584~585줄 `EDITS` |
| 실행기·버전·종료 보호 | `models/generative_ai/ad_layers/post_edit/run.py` | 32~33줄 `NO_GPU`·`FAILED`, 60~142줄 `needs_retext`·`apply_plan`·`revert`, 158~165줄 실패 규약, 185~196줄 `die_with_parent` |
| 서체 배치 (`typeset.py`) | `models/generative_ai/ad_layers/typeset.py` | 66~95줄 `subject_mask`, 297~524줄 `typeset`, 726~746줄 `main` |
| 후수정 설정·패키지 | `models/generative_ai/ad_layers/settings.toml`, `requirements.txt` | `settings.toml` 59~209줄(`[fonts.*]` 10종/9파일, `[type.tones.*]`, `[post_edit]`), `requirements.txt` 1~6줄 |
| 보정 인페인트 변경 | `models/generative_ai/photo_retouch/cleanup.py` | 26~37줄 `inpaint`(구멍 밖 원본 유지 — 회귀 확인 대상) |
| 서빙 후수정 API 7종·취소 참조 | `serving/api.py` | 59~61줄 상수(`EDIT_FAILED`), 77~78줄 `plans`·`waiting`, 124~142줄 `gpu_released`·`reload_gpu_models`, 150~188줄 `usage_photo_process`, 194~293줄 헬퍼(`edit_process` `subprocess.run`), 496~541줄 `worker`(504~530줄 취소 `skip`), 563~617줄 `create_job`, 687~708줄 `cancel_job`, 772~867줄 `/ads/{ad_id}/...` 7개 경로 |
| API 명세·테스트·서버 안내 | `docs/api-spec.md`, `serving/tests/test_api.py`, `serving/README.md` | `api-spec.md` 22~28줄·319~421줄(323줄 `input.png` 문구 정리 대상), `test_api.py` 1004줄(옛 `input.png` 픽스처), `serving/README.md` 10~11줄·16~23줄(`USAGE_EXAMPLES_LORA_DIR` 추가 필요) |
