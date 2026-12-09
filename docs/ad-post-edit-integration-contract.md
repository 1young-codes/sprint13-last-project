# 레이어 광고 생성–후수정 전체 연결 계약 범위 및 합의 사항

이 문서는 PR #74(`feature/post-edit-pipeline`, 커밋 `10f7fe9`)에 구현된 **광고 후수정 파이프라인**을 **원본 사진 입력 → 레이어 광고 최초 생성 → 자연어 후수정 → 버전 되돌리기 → 화면 연결**까지 하나로 잇기 전에, **생성형 모델 · 서빙 · 화면(프런트엔드)** 세 담당이 먼저 맞출 **작업 범위, 인터페이스 계약, 의사결정 안건**을 정리한 합의서입니다.

> **브랜치 참고:** 이 문서는 최신 `dev`를 기준으로 작성했으며, PR #74(`feature/post-edit-pipeline`)는 아직 `dev`에 합쳐지지 않은 상태입니다. PR #74에만 있거나 PR #74에서 수정된 파일·줄 번호에는 `[PR #74 기준]`을 붙였습니다.

---

## 1. 문서 목적과 범위 경계

구현에 들어가기 전에 세 가지를 분명히 나눕니다.

1. **PR #74에서 이미 끝난 일**을 기준선으로 고정해 중복 작업을 막습니다.
2. **이번 통합 1차(MVP)**에서 각 역할이 꼭 만들어야 할 계약을 정합니다.
3. **후속(제외)** 항목을 분리해 시연 일정 안에 끝낼 범위를 지킵니다.

| 구분 | 생성형 모델 (`models/generative_ai/ad_layers/`) | 서빙 (`serving/`, `docs/api-spec.md`, VM) | 화면 (`frontend/src/`) |
| --- | --- | --- | --- |
| **PR #74 완료 범위** (`feature/post-edit-pipeline`, `10f7fe9`) | • 에이전틱 RAG 라우터(임베딩 + `kiwipiepy==0.25.1` BM25 + RRF → 상위 3개 → `gpt-6-luna` 선택, 복합 요청 분할, 1회 `clarify`)<br>• 수정 분기 17종(사진 9종 + 글자 8종)<br>• 실행기(`NO_GPU` 분리, 버전 누적 `edits/v1...`·`history.json`, `needs_retext` 자동 재조판)<br>• 실패 규약(`실패: ...` + 종료코드 `2`), `die_with_parent()` | • 후수정 API 7종(`/ads/{ad_id}/edit`, `/answer`, `/apply`, `/edit/{plan_id}`, `/versions`, `/revert`, `/versions/{version}/ad.png`)<br>• 단일 워커 대기열 공유 및 `gpu_released()` 메모리 격리(L4 23GB)<br>• 기존 `usage_photo_process` 원형 유지(재시연 안전)<br>• `docs/api-spec.md` 후수정 명세 및 단위 테스트 | • (없음 — PR #74는 모델·서빙 범위만 포함) |
| **이번 통합 1차(MVP) 범위 (In-scope)** | • 분산된 생성 코드를 **단일 CLI 진입점 1개**로 고정<br>• 후수정 호환 출력 폴더(`layout.json`, `ad.png`, `background.png`, `artwork`, `foreground.png`, `text_*.png`) 자동 검증<br>• 실패 규약(`실패: ...` + 종료코드 `2`) 및 `die_with_parent()` 통일<br>• 웹 응답 대기 기준 속도·품질 기본 프리셋 `settings.toml` 고정<br>• VM 자산(질감 LoRA·한글 폰트·Chromium) 및 보정 회귀 1회 확인 | • `POST /ads`(최초 광고 생성·`ad_id` 발급, `202`)<br>• `GET /ads/{ad_id}`(생성 상태·`stage`·`queue_position`)<br>• `GET /ads`(저장된 광고 목록, 권장)<br>• 광고 생성 서브프로세스에 `gpu_released()` 적용<br>• `docs/api-spec.md` 동기화, `input.png` 문구 정리, 단위 테스트<br>• VM `/data/venv` 추가 패키지 설치 및 E2E 1회 통과 | • `frontend/src/api/adApi.js` 신규 구현<br>• `frontend/src/api/sampleServer.js` 모의 응답 확장<br>• `frontend/src/hooks/useAdStudio.js` 공통 훅(데스크톱·모바일 공용)<br>• 광고 생성 입력 + 생성 대기(`stage`, `queue_position`) 화면<br>• 후수정 2단계(해석 확인·되물음 `clarify`·실행 폴링·`notes` 알림·`409` 복구)<br>• 버전 타임라인·되돌리기(`revert`) 및 완성 이미지 내려받기 |
| **후속 / 제외 범위 (Out-of-scope)** | • 멀티 규격 자동 변형(`studio_formats.py` 다중 비율 일괄 출력)<br>• 여러 시안 자동 반복 탐색(`studio.py` 다회차 평가 루프)<br>• `post_edit` 분기 추가(17종 초과) | • 별도 GPU 워커 분리(1차는 기존 단일 워커 공유 유지)<br>• 후수정 계획(`plans`)의 디스크/DB 영속화<br>• 사장님 개인 인스타그램 OAuth 로그인(AD-54 범위) | • 광고 캔버스 직접 드래그·픽셀 편집기<br>• 모바일 전용 별도 레이아웃 분기(1차는 공통 페이지 재사용)<br>• 다중 광고 동시 생성/비교 대시보드 |

> **선택 포함 항목(4장 안건표에서 최종 확정):** 생성·후수정 취소 경로(`POST /ads/{ad_id}/cancel`, `POST /ads/{ad_id}/edit/{plan_id}/cancel`), 인스타그램 게시 연동(`POST /ads/{ad_id}/publish`).

---

## 2. 전체 사용자 흐름

사장님이 사진 한 장을 올려 레이어 광고를 만들고, 말로 고친 뒤 마음에 드는 버전으로 되돌리는 전체 흐름입니다.

```mermaid
flowchart LR
    A["1. 사진·상품 입력"] -->|"POST /ads (202)"| B["2. 광고 생성 대기/진행"]
    B -->|"GET /ads/{ad_id} (2초 폴링)"| B
    B -->|"status = ready"| C["3. 완성 광고 확인 (original)"]
    C -->|"자연어 입력 → POST /ads/{ad_id}/edit"| D{"clarify 있음?"}
    D -->|"예 (1회)"| E["보기 선택 → POST .../answer"]
    E --> F["4. 해석 확인 (steps[].summary)"]
    D -->|"아니오"| F
    F -->|"이대로 수정하기 → POST .../apply (202)"| G["5. 수정 실행 대기/진행"]
    G -->|"GET .../edit/{plan_id} (2초 폴링)"| G
    G -->|"status = done"| H["6. 새 버전 (v1, v2...) + notes 표시"]
    H -->|"다른 버전 클릭 → POST /ads/{ad_id}/revert"| H
    H -->|"추가 수정"| C
```

### 단계별 상태 전이와 API 순서

| 단계 | 호출 API | 상태 전이 | 예상 시간 | 화면 동작 |
| --- | --- | --- | --- | --- |
| **1. 기존 광고 목록(권장)** | `GET /ads` | — | 1초 미만 | 새로고침·재접속 시 기존에 만든 광고를 골라 바로 3단계로 이동 |
| **2. 최초 광고 생성 요청** | `POST /ads` | `202` → `queued` | 즉시 | `ad_id` 저장 후 생성 대기 화면으로 전환 |
| **3. 최초 광고 생성 폴링** | `GET /ads/{ad_id}` | `queued` → `running` → `ready` \| `failed` (선택 `cancelled`) | 수 분 (실측 후 고정) | 2초마다 폴링. `queued`면 `queue_position`, `running`이면 `stage`와 경과 시간 표시 |
| **4. 수정 요청 해석(1단계)** | `POST /ads/{ad_id}/edit` | `planned` | 5~10초 | 자연어(200자 이하)를 해석해 `steps[].label`·`summary` 표시. GPU 미사용 |
| **5. 모호한 요청 되물음(조건부)** | `POST /ads/{ad_id}/edit/{plan_id}/answer` | `planned` | 5~10초 | `clarify`가 비어 있지 않을 때만 1회 호출. 고른 `branch` 목록 전송 |
| **6. 확인 후 수정 실행(2단계)** | `POST /ads/{ad_id}/edit/{plan_id}/apply` | `202` → `queued` | 즉시 | "이대로 수정하기" 클릭 시 호출. 기존 `/jobs`와 같은 단일 워커 줄에 합류 |
| **7. 수정 진행 폴링** | `GET /ads/{ad_id}/edit/{plan_id}` | `queued` → `running` → `done` \| `failed` | 글자·색감 수 초 / 사진 수 분 | 2초마다 폴링. `done`이면 새 `image_url`과 `notes` 배너 표시, `failed`면 `error` 표시 후 기존 광고 유지 |
| **8. 버전 목록·되돌리기** | `GET /ads/{ad_id}/versions`<br>`POST /ads/{ad_id}/revert` | `current` 이동(삭제 없음) | 1초 미만 | 타임라인에서 `original`, `v1`, `v2...` 클릭 시 즉시 전환. 다음 수정은 `current` 기준 |

---

## 3. 역할 간 인터페이스 계약

### 3-1. 생성형 모델 ↔ 서빙 계약

현재 레이어 광고 생성 코드는 `scene_ad.py`, `typeset.py`, `studio.py`, `make_ad.py` 네 파일에 나뉘어 있습니다. 서빙이 안정적으로 서브프로세스를 띄우고 결과 폴더를 바로 후수정(`/ads/{ad_id}/...`)에 넘기려면 아래 5가지를 고정합니다.

#### (1) 단일 CLI 진입점 규격 (신규 확정 대상)

- **권장 모듈명:** `models.generative_ai.ad_layers.generate` (또는 `scene_ad.py` 단일 상품 생성 래퍼로 고정)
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
| `photo` | 파일 경로 | 예 | 서빙이 EXIF 보정·1024 축소 후 저장한 원본 제품 사진 (`input.png`) |
| `fields` | JSON 파일 경로 | 예 | `{"product_name": "...", "unit": "...", "price_krw": 25000, "usage_example": "...", "notes": "..."}` |
| `output` | 폴더 경로 | 예 | 완성 광고를 쓸 최종 경로(`API_AD_DIR/{ad_id}`). 내부 임시 폴더에서 만든 뒤 완료 시 원자적으로 이동(`rename`) |
| `--idea` | 문자열 | 아니오 | 사장님이 적은 분위기·장면 한 줄(없으면 빈 문자열, 모델이 자동 기획) |
| `--canvas` | `가로x세로` | 아니오 | 캔버스 크기. 생략 시 `settings.toml`의 `[canvas]` 기본값(`1024x1024`) |
| `--low-vram` | 플래그 | 아니오 | L4 23GB 메모리 여유가 부족할 때 가중치 분할 로드 |

#### (2) 출력 폴더 필수 파일과 `layout.json` 계약

생성 CLI가 종료코드 `0`으로 끝나면 `API_AD_DIR/{ad_id}/` 아래에 아래 파일이 **반드시** 있어야 합니다. 후수정 실행기(`post_edit/run.py`), 사진 편집기(`image_edits.py`), 글자 편집기(`text_edits.py`), 합성기(`layers.py` `compose`)가 이 구조를 그대로 읽습니다.

| 파일 | 필수 여부 | 사용처 | 비고 |
| --- | --- | --- | --- |
| `layout.json` | **필수** | 서빙 `ad_folder()`, `compose()`, `post_edit` 전체 | 아래 필수 키 포함 |
| `ad.png` | **필수** | `GET /ads/{ad_id}/versions/original/ad.png`, 라우터 시각 입력 | `compose(layout, folder)`로 합친 완성본 |
| `background.png` | **필수** | `layers.py` `compose()` 114줄 | `layout["background"]["file"]`이 가리키는 배경 캔버스 |
| `artwork` 파일 (`layout["artwork"]["file"]`) | **필수** | `image_edits.py` `read_scene()` 113~120줄 | 장면 사진 레이어(예: `artwork.png` 또는 `scene.png`) |
| `foreground.png` | **필수** | `image_edits.py` `read_subject()` 122~130줄, `typeset.py` `subject_mask()` 66~95줄 | 피사체 마스크(그레이스케일 PNG) |
| `text_*.png` | **필수** | `layers.py` `compose()` 152~154줄 | `layout["texts"]`의 각 줄 `file`에 대응하는 투명 PNG |
| `input.png` | **권장(서빙 저장)** | 원본 보관·재시도·이력 추적 | 실제 `image_angle`은 `artwork`를 Qwen으로 재촬영하므로 후수정 필수 조건은 아님(4장 안건 6 참고) |

`layout.json` 최소 필수 스키마:

```json
{
  "size": [1024, 1024],
  "fields": {
    "product_name": "자연산 도미",
    "unit": "1마리",
    "price_krw": 25000,
    "usage_example": "회, 소금구이",
    "notes": ""
  },
  "background": { "file": "background.png" },
  "artwork": { "file": "artwork.png", "x": 0, "y": 0, "w": 1024, "h": 1024 },
  "texts": [
    {
      "role": "headline",
      "text": "오늘 새벽 들어온 자연산 도미",
      "lines": [
        { "role": "headline_1", "text": "...", "font": "black_han_sans", "color": "#ffffff", "x": 80, "y": 60, "w": 860, "h": 110, "file": "text_headline_1.png" }
      ]
    },
    { "role": "product_name", "text": "자연산 도미", "file": "text_product_name.png" },
    { "role": "price", "text": "25,000원", "file": "text_price.png" }
  ],
  "typeset": {
    "tone": "bold",
    "align": "center",
    "anchor": "top",
    "headline_px": 92,
    "lines": ["..."]
  }
}
```

> **주의:** `make_ad.py`의 구형 템플릿 출력(`background` + `product` + `shadow`, `typeset` 키 없음)은 `post_edit/text_edits.py`의 `retext()`(401~402줄)와 `image_edits.py`의 `scene_path()`(`layout["artwork"]["file"]`)와 호환되지 않습니다. 단일 생성 진입점은 반드시 `scene_ad.py` + `typeset.py` 계열 출력 계약을 따르고, 생성 직후 필수 파일·키 존재 여부를 자동 검증(단위 테스트 + CLI 종료 전 self-check)합니다.

#### (3) 진행 단계 로그 · 실패 규약 · 프로세스 안전장치

- **진행 단계 표준 출력(stdout):** 서빙이 `GET /ads/{ad_id}`의 `stage`를 실시간으로 갱신할 수 있도록, 단계가 바뀔 때 JSON 한 줄을 `flush=True`로 출력합니다(상세 로그는 `stderr` → `create.log`로 분리).
  - 단계 값(초안): `brief`(문구·연출 기획) → `scene`(장면 사진 생성) → `typeset`(글자 배치·렌더링) → `compose`(최종 합성·검증)
  - 출력 형식: `{"stage": "scene"}` (중간 진행) / `{"ad_id": "...", "status": "ready"}` (성공 시 마지막 줄)
- **실패 규약(PR #74 `post_edit/run.py`와 통일):**
  - 사장님께 그대로 보여 줄 수 있는 실패(제품 미검출, 글자 자리 없음 등 `ValueError`)는 표준 출력 마지막 줄에 `실패: <한국어 이유>`를 찍고 **종료코드 `2`**로 끝냅니다.
  - 그 외 예상치 못한 오류(모델 예외, OOM 등)는 종료코드 `1` 이상으로 끝내고, 서빙은 상세 트레이스를 `create.log`에만 남긴 뒤 화면에는 `"광고를 만들지 못했습니다. 다시 시도해 주세요."`를 내려줍니다.
- **부모 프로세스 동반 종료(`die_with_parent()`):**
  - 새 생성 CLI 진입점에도 `post_edit/run.py`(185~196줄 `[PR #74 기준]`)와 똑같은 `prctl(PR_SET_PDEATHSIG, SIGKILL)` + `os.getppid() == 1` 검사를 넣어, 서빙 서버가 `pkill`이나 장애로 꺼져도 생성 프로세스가 GPU(L4 23GB)를 붙잡고 남지 않게 합니다.

#### (4) GPU 메모리 · 타임아웃 · 프리셋 예산

- **GPU 메모리 격리:** L4(23GB)에 서빙 상주 모델(약 10GB)과 광고 생성 모델(Qwen 등)을 함께 올릴 수 없으므로, 서빙은 광고 생성 서브프로세스를 반드시 `gpu_released()` 컨텍스트 안에서 실행합니다(`serving/api.py` 124~142줄 `[PR #74 기준]`). 종료 후 상주 모델 복구에 약 50초가 듭니다.
- **속도·품질 기본 프리셋:** 웹 요청 대기 시간을 고려해 초기 생성의 기본 해상도(`1024x1024`), 생성 스텝 수, 자동 재시도 상한을 `models/generative_ai/ad_layers/settings.toml`에 고정하고 VM 실측 소요 시간을 기록합니다.
- **타임아웃:** 초안 `AD_CREATE_TIMEOUT = 1200`초(20분, PR #74 `EDIT_TIMEOUT = 1200`초와 동일). VM 실측 후 필요 시 조정합니다.

#### (5) VM 환경 자산 확인

- 공용 `/data/venv` 추가 패키지(`models/generative_ai/ad_layers/requirements.txt` 1~6줄 `[PR #74 기준]`): `kiwipiepy==0.25.1`, `fonttools`, `playwright` + `playwright install --with-deps chromium`
- 음식 질감 LoRA: `/data/models/lora/style-project.safetensors` (`USAGE_EXAMPLES_LORA_DIR` 아래, `settings.toml` 166~167줄 SHA-256 일치 확인)
- 한글 폰트 10종(`settings.toml` 59~107줄): `data/fonts/` 다운로드·렌더링 정상 확인
- 필수 환경변수(`serving/README.md` 16~23줄 `[PR #74 기준]`): `API_AD_DIR`(기본 `/data/outputs/ads`), `USAGE_EXAMPLES_LORA_DIR`, `OPENAI_API_KEY`, `HF_HOME`, `CAMERA_ANGLE_CODE_DIR`

---

### 3-2. 서빙 ↔ 프런트엔드 계약

값 이름은 기존 `docs/api-spec.md`와 똑같이 `snake_case`를 쓰고, 오류 응답은 모두 `{ "detail": "화면에 그대로 보여 줄 한국어 문장 하나" }` 형식을 유지합니다.

#### (1) 광고 API 전체 주소 요약

| 구분 | 방법 | 주소 | 하는 일 |
| --- | --- | --- | --- |
| **신규(핵심)** | `POST` | `/ads` | 사진·상품 정보로 레이어 광고 최초 생성 요청 (`202`, `ad_id` 발급) |
| **신규(핵심)** | `GET` | `/ads/{ad_id}` | 광고 생성 진행 상태(`queued`/`running`/`ready`/`failed`), `stage`, `queue_position` 조회 |
| **신규(권장)** | `GET` | `/ads` | 디스크(`API_AD_DIR`)에 저장된 유효 광고 목록 최신순 조회 |
| **PR #74 확정** | `POST` | `/ads/{ad_id}/edit` | 자연어 후수정 요청 해석(200자 이하, 5~10초) |
| **PR #74 확정** | `POST` | `/ads/{ad_id}/edit/{plan_id}/answer` | 되물음(`clarify`) 보기(`branch`) 답변 → 재해석 |
| **PR #74 확정** | `POST` | `/ads/{ad_id}/edit/{plan_id}/apply` | 확인된 수정 계획 비동기 실행 (`202`, 단일 워커 대기열 공유) |
| **PR #74 확정** | `GET` | `/ads/{ad_id}/edit/{plan_id}` | 수정 진행 상태(`planned`→`queued`→`running`→`done`\|`failed`), `queue_position`, `notes`, `error` |
| **PR #74 확정** | `GET` | `/ads/{ad_id}/versions` | 광고 버전 목록(`current`, `original`, `v1...`) |
| **PR #74 확정** | `POST` | `/ads/{ad_id}/revert` | 지정 버전으로 `current` 이동(버전 삭제 없음) |
| **PR #74 확정** | `GET` | `/ads/{ad_id}/versions/{version}/ad.png` | 버전별 완성 광고 PNG |
| **신규(선택)** | `POST` | `/ads/{ad_id}/cancel` | 생성 대기/진행 중인 광고 작업 취소 |
| **신규(선택)** | `POST` | `/ads/{ad_id}/edit/{plan_id}/cancel` | 실행 대기/진행 중인 후수정 작업 취소 |
| **신규(선택)** | `POST` | `/ads/{ad_id}/publish` | 현재 버전(`current`) 광고를 팀 시연용 인스타그램 계정에 게시 |

#### (2) 신규 핵심 API 상세 초안

##### `POST /ads` — 최초 광고 생성 요청

기존 `POST /jobs`(`serving/api.py` 563~617줄 `[PR #74 기준]`, `dev` 424~479줄)와 동일한 `multipart/form-data`와 사진 검증 규칙(jpg/png/webp, 10MB 이하, EXIF 회전 보정 후 긴 변 1024 축소)을 따릅니다.

| 이름 | 형식 | 필수 | 설명 |
| --- | --- | --- | --- |
| `photo` | 파일 | 예 | 제품 사진 (jpg, png, webp, 10MB 이하) |
| `product_name` | 문자열 | 예 | 품목 이름 (예: 자연산 도미) |
| `unit` | 문자열 | 아니오(안건 2) | 판매 단위 (예: 1마리, 500g) |
| `price_krw` | 정수 | 예 | 가격(원), 0보다 큰 정수 |
| `usage_example` | 문자열 | 아니오(안건 2) | 활용 예시 또는 한 줄 소개 |
| `notes` | 문자열 | 아니오 | 강조할 점·피할 표현 |
| `idea` | 문자열 | 아니오 | 원하는 광고 분위기·장면 한 줄 (200자 이하, 예: "햇살 드는 나무 식탁 위") |

응답 (`202`):

```json
{ "ad_id": "20261209-143012-a1b2c3" }
```

- 입력 누락·형식 오류는 `422`와 한국어 `detail` 반환(예: `"제품 사진을 올려 주세요."`, `"가격은 0보다 큰 숫자로 입력해 주세요."`).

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
| `status` | `queued`(순서 기다림), `running`(만드는 중), `ready`(완료), `failed`(실패), 선택 `cancelled`(그만둠) |
| `stage` | `running`일 때 현재 단계: `brief`(기획), `scene`(사진 생성), `typeset`(글자 배치), `compose`(마무리). 그 외 `null` |
| `queue_position` | `queued`일 때 내 앞에 남은 작업 수(게시글 만들기·후수정과 같은 단일 워커 기준). 그 외 `null` |
| `message` | `failed`나 `cancelled`일 때 화면에 보여 줄 한국어 이유. 그 외 빈 문자열 |
| `current` | `ready`일 때 현재 활성 버전(최초 완료 시 `"original"`, 후수정 후 `"v1"` 등). 완료 전에는 `null` |
| `image_url` | `ready`일 때 현재 버전 이미지 주소(`/ads/{ad_id}/versions/{current}/ad.png`). 완료 전에는 `null` |
| `fields` | 입력한 상품 정보(재접속·목록 복원 시 화면 표시용) |
| `created` | 생성 시각(ISO 8601) |

- **서버 재시작 복구 규칙:** 메모리에 생성 작업 기록이 없더라도 `API_AD_DIR/{ad_id}/layout.json`이 디스크에 있으면 `404` 대신 `status: "ready"`, `current: load_history(...)[current]`, `image_url: ...`로 응답합니다. 디스크에도 없으면 `404` (`"없는 광고입니다."`).

##### `GET /ads` — 저장된 광고 목록 조회 (권장)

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

- `API_AD_DIR` 아래 `layout.json`과 `ad.png`가 모두 있는 유효 폴더만 최신 수정 시각 순으로 반환합니다.
- 화면 새로고침이나 서버 재시작 뒤에도 이전에 만든 광고를 열어 바로 후수정·버전 되돌리기를 이어갈 수 있습니다.

##### 선택 경로 초안 (4장 안건 4에서 1차 포함 여부 확정)

- `POST /ads/{ad_id}/cancel` / `POST /ads/{ad_id}/edit/{plan_id}/cancel`: 기존 `POST /jobs/{job_id}/cancel` 패턴(`serving/api.py` 150~188줄 `Popen` 종료 + `gpu_released()` 복구)을 그대로 적용. 이미 끝난 작업은 `409`.
- `POST /ads/{ad_id}/publish`: 요청 `{ "version": "v2", "caption": "...", "hashtags": [...] }` (또는 `version` 생략 시 `current` 사용). 기존 `serving/instagram_photo.py`·`instagram_publish.py`를 재사용해 팀 시연 계정에 단건 게시(`200`, `media_id`·`permalink`).

#### (3) PR #74 기존 후수정 API 7종 연결 및 오류 처리 규칙

화면은 `GET /ads/{ad_id}`가 `ready`가 되면 같은 `ad_id`로 PR #74의 후수정 API 7종(`docs/api-spec.md` 319~421줄 `[PR #74 기준]`)을 바로 이어서 부릅니다.

- **2단계 확인 원칙:** `POST /ads/{ad_id}/edit` 호출만으로는 광고가 바뀌지 않습니다. 화면은 반드시 `steps[].label`과 `steps[].summary`를 사장님께 보여 주고 확인을 받은 뒤 `POST .../apply`를 부릅니다.
- **되물음(`clarify`) 처리:** `clarify` 배열이 비어 있지 않으면 각 항목의 `question`과 `choices[].label` 버튼만 보여 주고, 사용자가 모든 질문에 답을 고르면 `choices[].branch` 배열을 순서대로 `POST .../answer`에 보냅니다. 되묻기는 최대 1회입니다.
- **대기열(`queue_position`) 안내:** `POST /ads`, `POST .../apply`, 기존 `POST /jobs`는 모두 같은 단일 워커 줄에 섭니다. `status === "queued"`이고 `queue_position >= 1`이면 `"순서를 기다리는 중 (앞에 N개)"`를 표시하고, 사진 수정·최초 생성은 몇 분 걸릴 수 있음을 안내합니다.
- **완료 알림(`notes`) 표시:** `GET .../edit/{plan_id}`의 `done` 응답에 `notes`가 비어 있지 않으면(예: 제품 실물 변형 주의, 글자 자동 재배치, 색 대비 보정) 광고 아래 알림 배너로 빠짐없이 보여 줍니다.

| HTTP 코드 | 발생 상황 | `detail` 예시 | 화면 복구 동작 |
| --- | --- | --- | --- |
| `404` | 없는 `ad_id` 또는 서버 재시작으로 메모리 `plans` 소실 | `"없는 광고입니다."`<br>`"없는 수정 계획입니다."` | `plan_id` `404`면 `GET /ads/{ad_id}/versions`로 최신 광고를 다시 읽고 "수정 요청을 다시 입력해 주세요" 안내(광고 자체는 유지) |
| `409` | `clarify` 미답변 상태에서 `apply` | `"되물은 질문에 먼저 답해 주세요."` | 되물음 선택 영역으로 스크롤/강조 |
| `409` | `steps`가 비어 있는 계획 `apply` | `"고칠 내용을 찾지 못했습니다. 다시 적어 주세요."` | 수정 입력창으로 복귀해 다시 적도록 안내 |
| `409` | 해석(`base`) 이후 다른 수정·되돌리기가 먼저 실행됨 | `"그사이 광고가 바뀌었습니다. 다시 요청해 주세요."` | `GET /ads/{ad_id}/versions` 자동 재조회해 최신 버전 표시 + 현재 계획 폐기 후 재요청 유도 |
| `409` | 같은 `plan_id` 중복 `apply` | `"이미 실행한 수정 계획입니다."` | 진행 중인 `GET .../edit/{plan_id}` 폴링 유지 또는 버튼 잠금 |
| `409` | 수정이 `queued`/`running`일 때 `revert` 시도 | `"광고를 고치는 중이라 끝난 뒤에 되돌릴 수 있습니다."` | 수정 진행 중에는 버전 되돌리기 버튼 비활성화 + 오류 토스트/배너 |
| `422` | 빈 요청, 200자 초과, 보기 외 `answer`, 없는 `revert` 버전, 사진 규격 오류 | `"요청은 200자 이하로 적어 주세요."`<br>`"없는 버전입니다."` | 서버 `detail` 문장을 그대로 표시하고 입력값 유지 |
| `500` / 네트워크 끊김 | 일시적 서버 오류·연결 단절 | — | 폴링 중에는 `postApi.js`처럼 최대 3회(`POLL_RETRIES`) 재시도 후 안내 문구 표시 |

---

### 3-3. 프런트엔드 내부 계약

현재 프런트엔드는 `frontend/src/App.jsx`와 `frontend/src/hooks/useApp.js`를 중심으로 **공통 훅을 데스크톱(`DesktopApp.jsx`)과 모바일(`MobileApp.jsx`)이 공유**하는 구조입니다.

#### (1) 화면 진입 위치(안건 1)

| 선택지 | 구조 | 장점 | 주의점 |
| --- | --- | --- | --- |
| **안 A (권장): 별도 탭 분리** | `useApp.js`의 `TABS`에 `{ id: 'ad', label: '광고 만들기' }` 추가, `DesktopApp`·`MobileApp`의 `PAGES`에 `AdStudio` 연결 | 기존 `CreatePost`(3단계 게시글 만들기) 시연 흐름을 전혀 건드리지 않아 안전함. 저장된 광고 목록(`GET /ads`)으로 바로 들어가 후수정하기 쉬움 | 모바일 하단 탭이 3개 → 4개로 늘어 아이콘·짧은 라벨(`광고`) 추가 필요 |
| **안 B: `CreatePost` 안 모드 통합** | `CreatePost.jsx` 상단에 `[SNS 게시글 / 레이어 광고]` 전환 탭 추가 | 전체 탭 수 3개 유지 | `CreatePost` 상태(`useCreatePost`)와 광고 상태(`useAdStudio`) 전환 시 진행 중 작업 취소·유지 처리가 복잡해짐 |

#### (2) 모듈 및 공통 훅 계약

- **`frontend/src/api/adApi.js` (신규):**
  - 기존 `frontend/src/api/postApi.js`(15~50줄)와 같은 규약을 따릅니다: `VITE_API_URL`, `USE_SAMPLE`, `POLL_MS`(예시 500ms / 실서버 2000ms), `POLL_RETRIES = 3`, `absolute()`, `errorMessage()`.
  - 외부 제공 함수:
    - 생성·목록: `createAd`, `getAd`, `listAds` (선택 `cancelAd`, `publishAd`)
    - 후수정·버전: `planAdEdit`, `answerAdEdit`, `applyAdEdit`, `getAdEditStatus`, `getAdVersions`, `revertAdVersion` (선택 `cancelAdEdit`)
  - 모든 응답의 `image_url`은 `absolute()`로 서버 주소를 붙여 화면이 `<img src>`에 바로 쓰게 합니다.
- **`frontend/src/api/sampleServer.js` (확장):**
  - `VITE_API_URL`이 비어 있을 때도 화면 개발과 UI 시연이 끝까지 돌도록 모의 응답을 추가합니다.
  - 최소 포함 시나리오:
    1. 광고 생성: `queued`(`queue_position: 1`) → `running`(`stage` 변화) → `ready`
    2. 일반 수정: 해석(`steps` 1~2개) → `apply` → `done`(`v1`, `notes` 포함)
    3. 되물음 수정: 특정 키워드(예: `"느낌 바꿔줘"`) 입력 시 `clarify` 반환 → `answer` → `steps` 확정 → `apply`
    4. 버전 되돌리기: `versions` 목록 반환 및 `revert`로 `current` 이동
    5. 오류 1종 이상: `409` 또는 `failed` 테스트용 분기(예: `"오류 테스트"`)
- **`frontend/src/hooks/useAdStudio.js` (신규, 데스크톱·모바일 공용):**
  - `useCreatePost.js`처럼 **동작과 상태만** 담고 UI 마크업은 페이지 컴포넌트에 둡니다.
  - 관리 상태: `ads`(목록), `adId`, `adStatus`(`idle`/`queued`/`running`/`ready`/`failed`), `stage`, `queuePosition`, `versions`, `currentVersion`, `editInput`(200자 제한), `plan`(`null` 또는 해석 결과), `editStatus`(`idle`/`planning`/`planned`/`clarifying`/`queued`/`running`/`done`/`failed`), `notes`, `error`.
  - 폴링 정리: 컴포넌트 언마운트·다른 광고 선택 시 활성 타이머를 반드시 정리하고, `409` 응답 시 `getAdVersions`를 자동 재호출해 최신 상태와 동기화합니다.
  - 컴포넌트 재사용: 사진 업로드는 기존 `frontend/src/components/PhotoDrop.jsx`(1~76줄), 상품 입력 폼 패턴은 `frontend/src/pages/createPost/InputStep.jsx`(1~111줄)을 재사용합니다.

---

## 4. 서빙 담당 & 화면 담당 검수·합의 체크리스트 (의사결정 안건표)

아래 8개 안건에 대해 서빙·화면·모델 담당이 **OK** 또는 **선택지(A/B)**로 답하면 바로 본 구현에 들어갑니다.

| 번호 | 안건 | 권장안 (A) | 대안 (B) | 결정 담당 | 합의 상태 |
| --- | --- | --- | --- | --- | --- |
| **1** | **화면 진입 구조** | `DesktopApp`·`MobileApp` 탭에 `광고 만들기` 별도 메뉴 추가(기존 게시글 시연과 완전 분리) | `CreatePost` 안에 모드 전환 탭으로 통합 | 화면 (공유: 서빙) | [ ] 대기 |
| **2** | **최초 광고 생성 입력 필드** | 필수: `photo`, `product_name`, `price_krw` / 선택: `unit`, `usage_example`, `notes`, `idea`(200자 이하). 비율은 1차 `1024x1024` 고정 | `unit`·`usage_example`까지 기존 `POST /jobs`와 동일하게 필수로 통일 + 비율(`1:1`/`4:5`) 선택 추가 | 모델 · 화면 · 서빙 | [ ] 대기 |
| **3** | **`GET /ads` 목록 API 포함 여부** | **1차(MVP) 포함.** 새로고침·재접속 시 기존 광고를 골라 바로 후수정 가능 | 1차 제외, `localStorage`에 마지막 `ad_id`만 저장 | 서빙 · 화면 | [ ] 대기 |
| **4** | **취소(`/cancel`)·인스타 게시(`/publish`) 포함 여부** | **1차는 이미지 내려받기까지(MVP), 취소·게시는 2차.** 단, 생성 중 이탈 대응이 필요하면 `/ads/{ad_id}/cancel`만 우선 추가 | 1차에 취소 2종과 `POST /ads/{ad_id}/publish`까지 모두 포함 | 서빙 · 화면 | [ ] 대기 |
| **5** | **단일 워커 대기열 안내 기준** | 기존 `/jobs`와 같은 워커 공유. `queued`일 때 `queue_position`으로 `"순서를 기다리는 중 (앞에 N개)"` 표시, 글자 수정(수 초) vs 사진 수정·생성(수 분) 구분 안내 | 별도 안내 없이 단순 로딩 스피너만 표시 | 서빙 · 화면 | [ ] 대기 |
| **6** | **원본 `input.png` 보관 여부 및 문서 정리** | 서빙이 `POST /ads` 시 `input.png`를 폴더에 함께 저장(이력·재시도용). 단, 실제 `image_angle`은 `artwork`를 재촬영하므로 `docs/api-spec.md` 323줄의 "각도 변경에 `input.png` 필수" 문구는 실제 구현에 맞게 수정 | `input.png` 저장하지 않고 `docs/api-spec.md` 323줄만 삭제 | 모델 · 서빙 | [ ] 대기 |
| **7** | **서버 재시작 복구 기준** | `plans`(진행 전 계획)는 메모리 유지(재시작 시 `404` → 화면이 재입력 유도). 완성 광고(`layout.json`)와 버전 이력(`edits/history.json`)은 디스크 영속이므로 재시작 후에도 `GET /ads`·`GET /ads/{ad_id}`·`GET /ads/{ad_id}/versions`로 복구 보장 | `plans`까지 JSON 파일로 디스크 영속화 | 서빙 · 화면 | [ ] 대기 |
| **8** | **통합 작업 순서** | ① 본 계약 확정(안건 1~7) → ② 3역할 병렬 개발(모델: 단일 CLI+검증 / 서빙: `/ads` 3종+VM 패키지 / 화면: `sampleServer.js` 선구현) → ③ PR #74 머지 후 VM 실서버 E2E 완주 | 모델 CLI 완료 후 서빙, 서빙 완료 후 화면 순차 진행 | 모델 · 서빙 · 화면 | [ ] 대기 |

---

## 5. 검증 및 완료 조건 (Acceptance Criteria)

### 5-1. 역할별 완료 기준

- **생성형 모델 담당**
  - [ ] 단일 생성 CLI 1개로 원본 사진 + 상품 정보 JSON을 받아 `API_AD_DIR/{ad_id}/`를 생성한다.
  - [ ] 생성 결과에 `layout.json`(`size`, `background`, `artwork`, `texts`, `typeset`, `fields`), `ad.png`, `background.png`, `artwork` 파일, `foreground.png`, `text_*.png`가 모두 있는지 자동 검증 테스트가 통과한다.
  - [ ] 실패 시 마지막 줄 `실패: <한국어 이유>` + 종료코드 `2` 규약과 `die_with_parent()`가 적용되어 있다.
  - [ ] 기본 프리셋(`settings.toml`)으로 VM에서 생성 1회 소요 시간과 최대 VRAM이 기록되어 있다.
  - [ ] VM에 `style-project.safetensors`(해시 일치), 한글 폰트, `playwright` Chromium이 정상 동작한다.
- **서빙 담당**
  - [ ] `POST /ads`, `GET /ads/{ad_id}`, (합의 시) `GET /ads`가 구현되고 `docs/api-spec.md` 및 `serving/tests/test_api.py`에 반영된다.
  - [ ] `docs/api-spec.md` 323줄의 `input.png` 관련 문구가 실제 구현과 일치하도록 정리된다.
  - [ ] 광고 생성 서브프로세스가 `gpu_released()` 안에서 돌고, 종료 후 기존 각도·보정 모델이 정상 복구된다.
  - [ ] 서버 재시작 후에도 디스크에 남은 광고가 `GET /ads/{ad_id}`와 `GET /ads/{ad_id}/versions`로 정상 조회된다.
  - [ ] VM 공용 `/data/venv`에 `kiwipiepy==0.25.1`, `fonttools`, `playwright`(+ Chromium)가 설치되고 `API_AD_DIR`이 설정되어 있다.
- **프런트엔드 담당**
  - [ ] `adApi.js`, `sampleServer.js` 확장, `useAdStudio.js` 공통 훅이 구현되어 `VITE_API_URL` 없는 샘플 모드에서도 전체 흐름이 동작한다.
  - [ ] 데스크톱·모바일 화면 모두에서 광고 생성 입력 → 생성 대기(`stage`, `queue_position`) → 2단계 후수정(해석 확인·되물음 `clarify`·실행 폴링) → `notes` 배너 → 버전 타임라인·되돌리기(`revert`) → 이미지 내려받기가 동작한다.
  - [ ] `409` 충돌(그사이 광고 변경, 수정 중 되돌리기 차단)과 `failed`·`404`(서버 재시작) 시 기존 광고를 깨뜨리지 않고 복구 안내가 뜬다.

### 5-2. VM 실서버 E2E 통과 시나리오 (1회 완주)

실제 VM 서버(`127.0.0.1:8003`, 실제 모델 로드 상태)와 React 화면을 SSH 터널로 연결해 아래 순서를 한 번에 통과합니다.

1. **최초 광고 생성:** 사진 업로드 + 상품 정보 입력 → `POST /ads`(`202`) → `GET /ads/{ad_id}` 폴링(`stage` 갱신 확인) → `ready` 및 `original` 광고 이미지 표시.
2. **글자 후수정(GPU 미사용, 수 초):** `"제목 좀 더 크게 해줘"` → `POST /edit` 해석 확인 → `POST /apply` → 수 초 내 `v1` 완료 및 이미지 갱신.
3. **모호한 요청 되물음(`clarify`):** 모호한 요청 입력 → `clarify` 보기 표시 → 선택 후 `POST /answer` → `steps` 확인 후 적용(`v2`).
4. **사진 후수정(GPU 서브프로세스, 수 분):** `"배경을 따뜻한 나무 식탁으로 바꿔줘"` → `POST /apply` → 다른 작업과 겹칠 때 `queue_position` 표시 확인 → 완료 시 `v3` 및 `notes`(있을 경우) 배너 확인.
5. **버전 되돌리기:** 타임라인에서 `v1` 또는 `original` 클릭 → `POST /revert` → 화면 이미지 즉시 전환, 기존 `v1`~`v3` 목록이 지워지지 않음 확인.
6. **서버 재시작 복구:** 서버 재시작 후 `GET /ads`·`GET /ads/{ad_id}`·`GET /ads/{ad_id}/versions`로 기존 광고와 `v1`~`v3` 이력이 그대로 열리고 새 후수정을 이어갈 수 있음 확인.

### 5-3. 기존 기능 무영향(회귀) 확인

- **기존 게시글 만들기 시연 흐름:** `POST /jobs` → `GET /jobs/{job_id}`(대표 사진 보정 + 각도 사진 + 활용 예시 사진 + 문구·해시태그) → `redo`/`cancel` → `publish`가 기존과 동일하게 동작함을 확인합니다(PR #74에서도 `usage_photo_process` 원형을 그대로 유지함).
- **대표 사진 보정 회귀 1회 확인:** PR #74에서 수정된 `models/generative_ai/photo_retouch/cleanup.py`(26~37줄 `inpaint`, 구멍 밖 픽셀 원본 유지 `[PR #74 기준]`)가 기존 대표 사진 보정 결과에 악영향이 없는지 VM에서 1회 확인합니다.

---

## 6. 참고 코드 위치

### 6-1. 현재 `dev` 기준 코드

| 구분 | 상대 경로 | 줄 범위 / 핵심 심볼 |
| --- | --- | --- |
| 생성 진입 후보 (장면 광고) | `models/generative_ai/ad_layers/scene_ad.py` | 2694~3638줄 `make_scene_ad`, 3660~3705줄 `main` |
| 생성 진입 후보 (서체 배치) | `models/generative_ai/ad_layers/typeset.py` | 66~95줄 `subject_mask`, 297~507줄 `typeset`, 694~718줄 `main` |
| 생성 진입 후보 (스튜디오 루프) | `models/generative_ai/ad_layers/studio.py` | 209~503줄 `run_studio`, 513~542줄 `main` |
| 생성 진입 후보 (구형 템플릿) | `models/generative_ai/ad_layers/make_ad.py` | 38~87줄 `make_ad`, 136~170줄 `main` |
| 레이어 합성 규약 | `models/generative_ai/ad_layers/layers.py` | 112~155줄 `compose`, 166~171줄 `save_layout`·`load_layout` |
| 기존 서빙 API (`dev`) | `serving/api.py` | 120~158줄 `usage_photo_process`, 361~403줄 `worker`, 424~479줄 `create_job`, 549~632줄 `cancel`·`publish` |
| 기존 API 명세 (`dev`) | `docs/api-spec.md` | 11~25줄 주소 표, 30~118줄 `/jobs`, 254~272줄 `/cancel` |
| 앱 진입·공통 상태 | `frontend/src/App.jsx`, `frontend/src/hooks/useApp.js` | `App.jsx` 1~13줄, `useApp.js` 10~60줄 `TABS`·`useApp` |
| 데스크톱·모바일 화면 틀 | `frontend/src/desktop/DesktopApp.jsx`, `frontend/src/mobile/MobileApp.jsx` | `DesktopApp.jsx` 11줄·41~53줄, `MobileApp.jsx` 12줄·94~108줄 |
| 게시글 API·모의 서버 | `frontend/src/api/postApi.js`, `frontend/src/api/sampleServer.js` | `postApi.js` 15~125줄, `sampleServer.js` 1~252줄 |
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
| 후수정 설정·패키지 | `models/generative_ai/ad_layers/settings.toml`, `requirements.txt` | `settings.toml` 59~209줄(`[fonts.*]`, `[type.tones.*]`, `[post_edit]`), `requirements.txt` 1~6줄 |
| 보정 인페인트 변경 | `models/generative_ai/photo_retouch/cleanup.py` | 26~37줄 `inpaint`(구멍 밖 원본 유지 — 회귀 확인 대상) |
| 서빙 후수정 API 7종 | `serving/api.py` | 59~61줄 상수, 77~78줄 `plans`·`waiting`, 124~142줄 `gpu_released`·`reload_gpu_models`, 150~188줄 `usage_photo_process`, 194~293줄 헬퍼, 496~541줄 `worker`, 563~617줄 `create_job`, 772~867줄 `/ads/{ad_id}/...` 7개 경로 |
| API 명세·서버 안내 | `docs/api-spec.md`, `serving/README.md` | `api-spec.md` 22~28줄·319~421줄(323줄 `input.png` 문구 정리 대상), `serving/README.md` 10~11줄·16~23줄 |
