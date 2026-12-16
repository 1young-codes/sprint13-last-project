# API 서버 켜고 끄기

화면(React)이 부르는 게시글 만들기 API(`serving/api.py`)입니다. 주소와 값은 [docs/api-spec.md](../docs/api-spec.md)를 따릅니다.
서버는 VM 안 `127.0.0.1:8003`에서 서빙 담당 계정으로 돌립니다.

## 켜기 전에

- 그래픽 카드를 약 19.4GB 씁니다(11/27 측정, 보정 모델 포함). 정리표 "GPU 사용 기록" 탭과 디스코드에 켠다고 남깁니다.
- `nvidia-smi`로 다른 작업이 그래픽 카드를 쓰고 있지 않은지 봅니다 (L4 23GB).
- 패키지는 공용 venv(`/data/venv`)에 이미 있습니다. 새로 깔 때는 `serving/requirements.txt`.
- 광고 후수정(`/ads/{ad_id}/...`)을 쓰려면 공용 venv에 `models/generative_ai/ad_layers/requirements.txt`(형태소 분석 `kiwipiepy==0.25.1`, 폰트 축소 `fonttools`, 브라우저 렌더링 `playwright` 포함)도 깔려 있어야 합니다. 빠지면 서버는 켜지지만 수정 요청 해석 단계에서 오류가 납니다.

## 켜기

```bash
cd ~/sprint13-last-project
export HF_HOME=/data/models/hf_cache CAMERA_ANGLE_CODE_DIR=/data/models/vendor
export USAGE_EXAMPLES_LORA_DIR=/data/models/lora HF_TOKEN_PATH=$HOME/.no_hf_token
set -a; . ~/.openai.env; . ~/.gemini.env; . ~/.instagram.env; set +a
nohup /data/venv/bin/python serving/api.py >> /data/outputs/na_sanghun/api.log 2>&1 < /dev/null &
```

- `API_AD_DIR`: 레이어 광고 폴더 상위 경로(기본값 `/data/outputs/ads`). 각 광고 폴더(`layout.json`, `ad.png` 포함) 이름이 주소의 `{ad_id}`가 됩니다. 만드는 중인 사진·입력값과 스테이징 폴더는 `.tmp/`에 두고 서버를 켤 때 비웁니다. 광고 생성 기록은 `.logs/{ad_id}.log`에 남습니다.
- `USAGE_EXAMPLES_LORA_DIR`: 음식 질감 LoRA(`style-project.safetensors`) 폴더. VM에는 `/data/models/lora`(단수)에 있습니다(12/9 확인). 빠지면 후수정의 음식 질감 수정이 파일을 못 찾아 실패합니다.
- `HF_TOKEN_PATH`: 공용 캐시의 `/data/models/hf_cache/token`은 다른 계정만 읽을 수 있어서, 빠지면 모델을 불러오다 권한 오류로 켜지지 않습니다. 없는 파일을 가리켜 토큰 없이 공개 모델을 받게 합니다.
- 광고 만들기(`POST /ads`)는 모델 담당의 생성 명령(`python -m models.generative_ai.ad_layers.poster_service`)을 별도 프로세스로 돌립니다. 그동안 서버 모델을 내리고, 최대 대기 시간은 요청한 시안 수에 60분을 곱합니다. 광고별 기록은 광고 저장 폴더 아래 `.logs/{ad_id}.log`에 남깁니다. 시안별 검수와 부분 수정 내역은 각 버전의 `poster.json`에 남깁니다. `campaign.json`에는 최종 레터링과 비교 검수 결과를 기록합니다. `ad.png`는 편집용이며 내려받기는 2배 확대와 선명도 보정을 거친 `print.png`를 우선합니다.
- 광고 기획과 독립 검수에 [엽기떡볶이](https://maily.so/trendaword/posts/2x1zgl29rqg)와 [맥도날드](https://mobile.newsis.com/view/NISX20190514_0000649804)의 인쇄 광고를 참고합니다. 외부 이미지 다운로드가 막히거나 원본이 바뀌면 광고의 구성 분석만 사용합니다. `review.references`에 실제 참고 이미지 수를 남깁니다. 생성 모델에는 위 참고 이미지를 전달하지 않습니다. `--no-models`로 켜면 `409`로 거절합니다.
- `CAMERA_ANGLE_CODE_DIR`: 깊이 모델(MoGe) 코드 위치. 빠지면 모델을 못 불러와 서버가 켜지지 않습니다.
- `set -a` 줄: 서빙 담당 홈의 키 파일(본인만 읽기)을 환경 변수로 불러옵니다. 키는 저장소와 `/data`에 두지 않습니다. 빠지면 서버는 켜지지만 로그에 경고가 남고, 문구는 모두 "문구를 만들지 못했습니다."로, 해시태그는 빈 목록으로 나갑니다.
- `~/.instagram.env`: 인스타그램 게시용입니다. `INSTAGRAM_ACCESS_TOKEN`(토큰)과 `INSTAGRAM_USER_ID`(시연 계정 번호) 두 줄이 있어야 합니다. 토큰은 만료가 없고 권한이 넓어서 이 파일(본인만 읽기) 밖에 적지 않습니다. 빠지면 서버는 켜지지만 게시(`POST /jobs/{job_id}/publish`)만 `502`로 거절합니다.
- 각도 모델과 보정 모델을 다 불러온 뒤에 요청을 받습니다. 각도 모델 불러오기는 약 1분(11/25 측정, 11/27에는 53.7초), 보정 모델은 3.2초입니다(11/27 측정). 실패하면 서버가 켜지지 않고 로그에 이유가 남습니다.
- 켜졌는지 확인: `curl -s localhost:8003/presets` 가 각도 목록을 돌려주면 됩니다.
- 활용 예시 사진(AD-61): 작업마다 `serving/usage_photo.py`를 별도 프로세스로 돌려 사진 인식(한 번)과 장면 작성(활용 예시마다 한 번) 후 MOSS로 생성합니다. 쉼표로 나눈 활용 예시마다 한 장씩 만듭니다. 원본 사진은 인식 단계에만 전달합니다. 생성 뒤에는 요청한 손질 형태·부위·분량을 검사하며, 명확히 어긋나면 검사에서 찾은 문제를 반영해 장면 문구와 시드를 바꿔 최대 두 번 다시 만듭니다. 세 번 모두 검사에서 불합격이면 그 활용 예시 사진만 실패로 두고 나머지는 그대로 올립니다. MOSS는 회차마다 한 번 불러와 그 회차의 사진을 모두 그리므로, 여러 장이어도 최대 세 번만 불러옵니다. 검사 호출 자체가 실패하면 마지막 생성 후보를 반환하고 검사 기록에 미검사 상태와 오류를 남깁니다. 검사 모델은 활용 예시 설정의 `interpret.review_model`이며, 정상 생성에도 검사 호출 비용이 한 번 추가됩니다.
- 서버 모델(약 10GB)과 MOSS 문장 인코더(15.6GB)를 같이 올리면 23GB를 넘어서(11/30 측정), 생성 중에는 서버의 각도·보정 모델을 내렸다가 끝나면 다시 올립니다. 진행 기록은 작업 폴더의 `usage.log`, 장면과 검사 결과는 `usage_plan.json`, `usage_checks.json`에 남습니다. 재시도까지 포함해 활용 예시 한 개당 15분이 넘으면 멈추고 실패로 둡니다. 만들지 않으려면 `--no-usage-photo`를 붙여 켭니다. 서버를 끄면 만드는 중이던 생성 프로세스도 같이 끝납니다(리눅스).

모델 없이 켜기 (화면 연결 확인용, 그래픽 카드 안 씀. 각도 모델과 보정 모델을 모두 건너뜁니다. 위의 `cd`, `export`, `set -a` 줄 다음에):

```bash
nohup /data/venv/bin/python serving/api.py --no-models >> /data/outputs/na_sanghun/api.log 2>&1 < /dev/null &
```

각도는 모두 "이 각도는 만들지 못했습니다."로 돌려줍니다. 문구와 해시태그는 실제로 만들어서, 요청마다 OpenAI 비용이 듭니다.

## 끄기

```bash
pkill -u "$USER" -f "[s]erving/api.py"
```

`[s]`는 이 명령을 실행한 셸 자신이 같이 꺼지지 않게 하는 표시입니다. 끈 뒤에 `ss -ltn | grep :8003` 이 아무것도 안 나오면 꺼진 것입니다. 기록 탭에 종료 시각을 적고 디스코드에 끝났다고 남깁니다.

## 내 PC에서 부르기

각자 계정으로 SSH 터널을 열면 `http://localhost:8003`으로 부를 수 있습니다. PowerShell에서는 `--` 대신 `--ssh-flag`를 씁니다.

```
gcloud compute ssh <내 계정>@sprint-ai03-team1 --zone=us-central1-c --project=sprint-ai-chunk2-03 --ssh-flag="-L 8003:127.0.0.1:8003"
```

## 걸리는 시간 (11/25 측정, 도미 사진, 각도 3개)

| | 첫 요청 | 두 번째부터 |
| --- | --- | --- |
| 서버 켤 때 모델 불러오기 | 56초 (한 번만) | 없음 |
| 광각 (회전) | 90초 | 44초 |
| 올려다보기, 내려다보기 (3D 이동) | 각 30초 | 각 29초 |
| 요청 전체 | 150초 | 101초 |

- 서버를 켠 뒤 첫 각도만 약 47초 더 걸립니다. 시연 전에 요청을 한 번 보내 두면 첫 사용자가 기다리지 않습니다.
- 그래픽 카드 최대 18.6GB. 깊이 추정은 각도마다 다시 하지만 한 번에 0.2초라 영향이 거의 없습니다.

## 지금 단계에서 비어 있는 것

- 대표 사진은 보정된 사진입니다. 보정이 실패하면 원본을 씁니다. 각도 사진은 보정 전 원본으로 만듭니다.
- 11/27 측정(도미 사진 1024x768): 각도 없는 요청 전체 18.3초(문구 9.3초, 해시태그 0.7초 포함, 보정은 약 8초로 추정), 각도 1개 요청 전체 105.1초(첫 각도 83.7초). 그래픽 카드 최대 19.4GB(1초 간격 샘플).
- 업스케일은 아직 붙이지 않았습니다. 배경 블러가 지워지는 결함을 민기님이 고친 뒤에 붙입니다(11/27 회의 결정).
