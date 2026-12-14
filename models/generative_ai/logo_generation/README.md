# 자영업자 로고 생성과 모델 비교

가게 정보를 브리프로 해석하고, 같은 긍정·부정 지시와 시드로 두 모델의 로고를 생성합니다. 단색 배경을 제거한 투명 이미지와 작은 프로필 미리보기를 함께 저장합니다. 실제 생성 품질과 속도는 그래픽 카드에서 실행한 결과로 판단해야 합니다.

## 처리 흐름

```text
가게 정보 → Interpreter(gpt-6-luna) → 엄격한 브리프 검증
         → 공통 지시 컴파일 → Qwen / MOSS 순차 생성
         → 배경 연결 영역·내부 구멍 제거 → 경계색 복원
         → 정규화·미리보기 → 비교 보드·HTML → 익명 평가
```

`Interpreter`와 `parse_json`은 기존 사진 보정 모듈을 재사용합니다. 로고 패키지는 `torch`, `diffusers`, `transformers`를 실제 생성 또는 선택적 마스크 실행 함수 안에서만 불러옵니다. 기획 코드의 모의 호출, 투명 분리, 비교 페이지 생성과 새 단위 테스트는 GPU 라이브러리 없이 동작합니다. 실제 `plan`과 `evaluate`는 OpenAI 연결이 필요합니다.

더 작은 구성은 `plan → generate → compare`만 실행하는 방식입니다. 마스크 보조와 자동 평가는 필요할 때 선택할 수 있습니다.

## 가게 입력과 브리프

기존 가게 소개 입력인 `store_name`, `category`, `mood`, `note`를 그대로 받습니다. 상호와 업종은 필수이고 나머지는 선택입니다. 자유로운 한국어 분위기도 받을 수 있습니다.

```json
{
  "store_name": "달빛문고",
  "category": "독립서점",
  "mood": "warm_craft",
  "note": "퇴근길 작은 독서 모임이 열리는 서점",
  "logo_type": "symbol_with_text",
  "colors": "짙은 파랑",
  "avoid": "책장 실사와 복잡한 장식"
}
```

| 항목 | 값과 규칙 |
| --- | --- |
| `logo_type` | `symbol_only` 기본값, `symbol_with_text`, `wordmark` |
| `mood` | `minimal` 기본값, `warm_craft`, `retro`, `cute`, `luxury`, 자유로운 설명 |
| `colors`, `avoid` | 원하는 색과 피하고 싶은 요소를 문자열로 입력 |
| `motif` | 브리프에서 1~2개로 제한 |
| `background_polarity` | 밝은 주색·금빛은 `black`, 나머지는 `white`를 언어 모델이 선택 |
| `exact_text` | 글자 유형에서는 정리된 상호와 정확히 일치해야 하며, 심볼 유형은 빈 문자열 |

모델 응답이 잘못된 필드, 세 개 이상의 모티프, 다른 상호, 잘못된 극성을 담으면 저장 전에 오류를 냅니다. 벤치마크의 `expected_polarity`는 검수용 기대값이며, 언어 모델의 실제 선택을 덮어쓰지 않습니다.

## 기본 네거티브 보장

`quality`와 `logo_domain`은 Python 컴파일러가 언제나 맨 앞에 붙입니다. 심볼 유형이나 글자를 포함하지 않는 브리프에는 `symbol_only`도 붙입니다. 뒤에는 업종별 부정 지시와 사용자의 영문 제외 요청을 더하고, 대소문자를 무시해 쉼표 단위 중복을 제거합니다. 한국어 제외 요청의 번역은 브리프 단계가 맡습니다. 기본 두 설정을 비우면 실행을 거부합니다.

긍정 지시에도 심볼의 글자 금지, 단색 배경, 중앙 정렬, 충분한 여백, 평면 형태를 추가합니다. 저장된 작업에서 필수 네거티브를 지워도 생성 전에 거부합니다. 생성 모델이 모든 지시를 지킨다는 보장은 없으므로 결과 검수가 필요합니다.

| 모델 키 | 기본 설정 | 투명 처리 |
| --- | --- | --- |
| `qwen` | 25단계, CFG 3.5 | 단색 캔버스를 편집한 다음 색 기반 분리 |
| `moss` | 50단계, CFG 4.0 | 모든 긍정·부정 문장을 먼저 인코딩하고 생성 후 분리 |
| `qwen_rgba` | 25단계, CFG 3.5, 알파 보존 | 모델의 원본 알파를 그대로 저장하는 별도 실험 |

`QwenImageModel.edit()`의 기존 호출은 기본값에서 그대로 동작합니다. 선택 인자는 `negative_prompt`, `true_cfg_scale`, `preserve_alpha`입니다. 비어 있지 않은 부정 지시를 CFG 1 이하와 함께 주면 무시되는 일을 막기 위해 오류를 냅니다. 이 파이프라인은 두 Qwen 트랙 모두 CFG를 최소 3.5로 올립니다. 따라서 CFG 1의 네이티브 알파 실험은 상시 네거티브 조건을 충족하지 않아 이 비교에서는 실행하지 않습니다.

## 설정

기본값은 `settings.toml`, 지시는 `prompts.toml`에 있습니다. 환경 변수와 프로젝트 루트 `.env`는 기존 설정 읽기를 재사용합니다. 상대 출력 경로는 프로젝트 루트 기준입니다.

```powershell
$env:LOGO_GEN_OUTPUT_DIR = "outputs/logo_generation"
$env:LOGO_GEN_EMBEDDINGS_DIR = "outputs/logo_generation/embeddings"
$env:LOGO_GEN_INTERPRET_MODEL = "gpt-6-luna"
$env:LOGO_GEN_INTERPRET_REVIEW_MODEL = "gpt-6-luna"
$env:LOGO_GEN_GENERATION_QWEN_STEPS = "25"
$env:LOGO_GEN_CUTOUT_CANVAS_SIZE = "1024"
```

다른 값도 `LOGO_GEN_` 뒤에 절·키 이름을 밑줄로 이어서 바꿀 수 있습니다. 숫자와 논리값은 JSON 표현을 사용합니다. 예를 들어 `LOGO_GEN_GENERATION_QWEN_PRESERVE_ALPHA`는 `true`입니다. 트랙의 알파 보존 여부는 생성기가 트랙 이름에 맞춰 강제하므로, 알파 실험에는 `qwen_rgba`를 선택합니다. API 키는 기존 호출기와 같은 `OPENAI_API_KEY`를 씁니다. 로고 설정의 제한 시간을 호출기에 적용합니다.

## 한 가게 실행

실제 언어 모델과 그래픽 카드가 준비된 환경에서 프로젝트 루트에서 실행합니다.

```powershell
python -m models.generative_ai.logo_generation single --store-name "달빛문고" --category "독립서점" --mood warm_craft --note "퇴근길 독서 모임" --logo-type symbol_with_text --colors "짙은 파랑" --avoid "복잡한 책장 사진" --models qwen moss
```

입력이 다른 가게는 입력 해시로 구분합니다. 입력이 같으면 기존 브리프와 완료된 이미지를 재사용합니다. 설정이나 지시를 바꿔 새 실험을 할 때는 `--output-dir`로 새 폴더를 지정하세요.

## 30쌍 비교 절차

`benchmark_30.json`은 JSON 배열이며 정확히 30건입니다. 기본 `plan` 명령이 이 파일을 사용합니다. 각 사례는 안전한 영문 식별자, 업종군과 가게 입력을 담습니다.

| 분포 | 개수 |
| --- | --- |
| 업종군 | 카페·제과, 외식, 신선식품, 뷰티·생활, 반려·취미, 지역 서비스 각 5건 |
| 유형 | 심볼 12건, 심볼과 상호 18건 |
| 글자 | 없음 12건, 영문 10건, 한글 8건 |
| 분위기 | 다섯 종류 각 6건 |
| 기대 배경 | 흰색 24건, 검정 6건 |
| 현실적인 제외 요청 | 30건 |

1. 실제 OpenAI 연결이 가능한 환경에서 브리프를 한 번 생성합니다. 이미 저장된 식별자는 보존하고 누락된 사례만 호출합니다.

   ```powershell
   python -m models.generative_ai.logo_generation plan --output outputs/logo_generation/briefs.json
   ```

2. 그래픽 카드와 기존 모델 가중치가 준비된 환경에서 먼저 두 건을 실행합니다. 모델 가중치 준비는 기존 생성 모듈의 안내를 따릅니다.

   ```powershell
   python -m models.generative_ai.logo_generation generate --briefs outputs/logo_generation/briefs.json --models qwen moss --limit 2
   ```

3. 출력과 설정을 확인한 뒤 제한 없이 같은 명령을 실행해 30쌍을 완성합니다. 완료된 두 건은 다시 생성하지 않습니다.

   ```powershell
   python -m models.generative_ai.logo_generation generate --briefs outputs/logo_generation/briefs.json --models qwen moss
   ```

4. 네이티브 알파를 비교하려면 추가 트랙을 실행합니다. 원본 알파 성능 비교이며 색 기반 분리 결과와 같은 조건은 아닙니다.

   ```powershell
   python -m models.generative_ai.logo_generation generate --briefs outputs/logo_generation/briefs.json --models qwen_rgba
   ```

5. CPU에서 비교 보드와 검수 페이지를 만듭니다. 페이지에는 업종군 필터, 유형 배지, 긍정·부정 지시와 미리보기가 있습니다. 생성 전 사례는 누락으로 표시합니다.

   ```powershell
   python -m models.generative_ai.logo_generation compare --briefs outputs/logo_generation/briefs.json --output-dir outputs/logo_generation --models qwen moss qwen_rgba
   ```

6. 실제 OpenAI 연결이 가능한 환경에서 선택적으로 익명 평가를 실행합니다. 후보의 모델명은 숨기고 사례별 고정 해시 순서로 제시합니다. 업종 적합성, 단순성, 배경 오염, 정확한 글자, 분리 품질을 각각 1~5점으로 저장합니다. 이전에 완료된 동일 모델 조합의 사례는 다시 평가하지 않습니다.

   ```powershell
   python -m models.generative_ai.logo_generation evaluate --briefs outputs/logo_generation/briefs.json --output-dir outputs/logo_generation --models qwen moss
   ```

두 주 비교 모델은 같은 브리프, 긍정·부정 지시, 해상도와 시드를 받지만 생성 단계 수와 CFG는 각 모델 기본값이므로 계산량이 같은 실험은 아닙니다. 같은 시드도 다른 모델에서 같은 초기 잡음을 뜻하지 않습니다. 비교 결론에는 `run_summary.json`의 실제 조건과 누락 건수를 함께 확인하세요. `--low-vram`은 기존 Qwen과 선택적 BiRefNet의 저메모리 기능을 켭니다. 기존 MOSS에는 대응 옵션이 없으므로 메모리 요구량이 그대로입니다.

## 기존 이미지 투명 분리

`raw.png`를 재귀 탐색합니다. 없으면 지정 폴더의 이미지 파일을 각각 하위 폴더로 처리합니다. 네이티브 알파 폴더는 덮어쓰지 않습니다.

```powershell
python -m models.generative_ai.logo_generation cutout --input-dir outputs/logo_generation
python -m models.generative_ai.logo_generation cutout --input-dir my_logo_images --polarity white --use-birefnet
```

네 모서리 패치의 실제 RGB 중앙값으로 배경을 추정합니다. 외곽 연결 영역을 지우고, 닫힌 순수 배경색 구멍을 지웁니다. 경계는 가까운 불투명 색을 이용해 혼합 비율을 추정하고 배경색을 역산해 제거합니다. 모서리 편차가 크거나 가장자리에 전경이 닿으면 진단값으로 확인할 수 있습니다. 극성은 브리프와 캔버스 생성에 사용하며, 추정한 실제 모서리 색을 덮어쓰지 않습니다.

BiRefNet은 선택 사항입니다. 힌트가 강한 내부 밝은 요소는 보호하고, 외곽 배경은 항상 지웁니다. 같은 색의 흰 장식과 실제 구멍은 색만으로 구별할 수 없으므로, 내부 구멍까지 보호하는 잘못된 힌트는 구멍을 남길 수 있습니다. 미리보기로 확인하세요. 배경과 완전히 같은 색으로 외곽에 이어진 로고 요소 역시 복원이 어렵습니다.

## 저장 파일과 이어하기

| 경로 | 내용 |
| --- | --- |
| `briefs.json` | 공통 지시, 브리프, 시드, 모델별 조건 |
| `<case-id>/<model>/raw.png` | 생성 원본 |
| `<case-id>/<model>/transparent.png` | 원본 크기의 RGBA 분리 결과 또는 네이티브 알파 |
| `<case-id>/<model>/normalized.png` | 알파 8 초과 영역을 잘라 10% 여백으로 맞춘 정사각 캔버스 |
| `<case-id>/<model>/checker.png` | 정규화한 로고의 체크무늬 배경 |
| `<case-id>/<model>/on_light.png`, `on_dark.png` | 밝은 배경과 어두운 배경 |
| `<case-id>/<model>/avatar_64.png`, `avatar_64_light.png`, `avatar_64_dark.png` | 원형 64×64 RGBA 프로필 (기본값은 배경 극성에 맞춤, 밝은·어두운 원형 미리보기 함께 저장) |
| `<case-id>/<model>/diagnostics.json` | 배경색·편차·전경/투명/가장자리 비율과 빈 결과 여부 |
| `run_summary.json` | 모델별 이번 실행 시간, 생성·건너뜀 수, 최대 할당 그래픽 메모리, 조건과 진단 평균 |
| `boards/<case-id>.png` | 모델별 원본·투명·다크·프로필 비교 보드 |
| `report.html`, `summary.json` | 정적 검수 페이지와 누락 집계 |
| `eval_scores.json`, `eval_boards/` | 익명 점수·모델 대응표·모델별 평균과 익명 보드 |

`raw.png`와 `transparent.png`가 모두 있으면 생성 모델을 올리지 않고 건너뜁니다. 브리프와 점수는 사례 완료마다 같은 폴더의 임시 파일을 원자적으로 교체합니다. 입력·설정·프롬프트를 바꾼 실험은 새 출력 폴더에서 실행해야 이전 결과와 섞이지 않습니다. 빈 분리는 빈 투명 캔버스와 경고·진단 플래그를 반환합니다.

## 로컬 검증

실제 가중치와 OpenAI 호출 없이 다음을 실행합니다. 기존 생성 모듈의 테스트는 CPU용 `torch`와 `safetensors`가 필요합니다. 새 테스트는 실제 Qwen 편집 메서드의 구문을 추출해 GPU 부분만 모의 객체로 대체합니다.

```powershell
python -m pytest -q models/generative_ai/logo_generation/tests models/generative_ai/fast_image_generation/tests
```

가짜 모델은 `run_generation(..., model_factories={...})`로 주입합니다. Qwen 팩토리는 `low_vram` 키워드를 받고, MOSS 팩토리는 인자 없이 호출됩니다. 선택적 `encode_prompts` 팩토리는 문장 목록과 캐시 경로를 받아 문장별 인코딩 대응표를 반환합니다. 모의 MOSS는 기본적으로 문장 자체를 인코딩으로 받아 GPU 없이 전체 파일 생성·이어하기·비교까지 검증할 수 있습니다. 생성기 구현은 모델과 마스크를 해제한 뒤 메모리를 정리하고 다음 모델로 넘어갑니다.
