# MOSS 실사 질감 실험 설계

이 문서는 초기 실험과 평가 근거를 보관합니다. 현재 데이터 생성과 학습 연결은 [국소 표면 질감 실험](surface_texture_experiment.md)을 따릅니다.

## 이번 실험에서 확인할 것

**텍스트로 생성할 때부터 질감이 나아지는지, 같은 이미지를 복원하면 추가로 나아지는지 둘 다 비교한다.** 목표는 선명도를 전반적으로 높이는 작업보다 구체적이다. 익은 통생선의 눈과 껍질, 심지에서 이어지는 불꽃과 녹은 왁스, 재질에 맞는 미세한 불규칙성을 회복하면서 프롬프트, 조명, 피사체와 구도를 유지한다.

- 팀 평가 500장, 유효 응답 2,499건을 다시 집계했다. 1차 400장에서 2명 이상이 고른 구체적 태그는 과하게 매끈함 28장, 무늬 반복 9장, 재질 결 뭉개짐 2장, 반사·굴절 1장이다. 기타는 59장으로, 세부 원인은 메모를 함께 봐야 한다.
- 고등어조림 `baseline-009`~`016`에서 7장에 눈 관련 메모가 있다. 3명 이상 어색 판정은 7장이고, 3명 이상 확실히 어색 판정은 1장이다. 두 머리, 머리와 꼬리의 연결, 무와 스팀 문제도 있었으므로 눈을 고친 뒤에도 조리 상태와 구조를 별도로 본다.
- 양초 `baseline-201`~`208`은 7장이 3명 이상 확실히 어색했다. 과도한 불꽃 외에 왁스가 종이 가장자리처럼 타는 현상이 반복됐다. [NIST 불꽃 관찰 실험](https://www.nist.gov/publications/characterization-candle-flames) · [심지·연료와 녹은 왁스 풀의 실험](https://www.sciencedirect.com/science/article/pii/S0010218023000135)

## 연구의 한계에서 다음 자료로 넘어간 근거

| 처음 발견한 방법과 한계 | 보완 자료와 적용 |
| --- | --- |
| 인공 이미지 연구의 물리·기능·스타일 오류 분류는 출발점이다. 연구에서 모은 다른 모델의 장면 빈도를 MOSS 빈도로 사용할 수는 없다. | 팀 평가를 직접 집계해 문제의 우선순위를 정했다. 일반 표면, 통생선의 조리 상태, 불꽃과 왁스는 각각 다른 열화를 준다. [Kamali 등 사람 평가와 오류 분류](https://arxiv.org/abs/2502.11989) · [Sharma 등 저해상도 수작업 오류 분류](https://openaccess.thecvf.com/content/ICCV2025W/APAI/papers/Sharma_Explainable_AI-Generated_Image_Forensics_A_Low-Resolution_Perspective_with_Novel_Artifact_ICCVW_2025_paper.pdf) · [PhyBench](https://arxiv.org/abs/2406.11802) |
| BSRGAN·Real-ESRGAN의 복합 열화는 단일 블러의 한계를 보완한다. 대상으로 삼은 왜곡은 주로 카메라·저해상도 손실이다. | PDA-RWSR의 위치별 열화와 경계 보존 필터를 참고했다. 대상 해상도는 유지하고, 고대비 경계의 변화량을 줄이면서 작은 영역에서 양방향 필터의 미세 잔차를 낮춘다. 일부는 근접한 잔차를 옮겨 반복 무늬를, 일부는 밝은 부분을 눌러 뭉친 반사를 만든다. 가우시안 블러·JPEG·노이즈만으로 구성한 학습 데이터는 이번 세트에 포함하지 않았다. [BSRGAN](https://openaccess.thecvf.com/content/ICCV2021/papers/Zhang_Designing_a_Practical_Degradation_Model_for_Deep_Blind_Image_Super-Resolution_ICCV_2021_paper.pdf) · [Real-ESRGAN](https://arxiv.org/abs/2107.10833) · [PDA-RWSR](https://openaccess.thecvf.com/content/WACV2024/papers/Aakerberg_PDA-RWSR_Pixel-Wise_Degradation_Adaptive_Real-World_Super-Resolution_WACV_2024_paper.pdf) · [He 등 경계 보존 필터](https://people.csail.mit.edu/kaiming/eccv10/index.html) |
| InstructPix2Pix의 합성 쌍은 규모를 얻지만 편집 과정에서 배경, 피사체 모양, 색이 함께 바뀔 수 있다. | MagicBrush의 사람 주석과 UltraEdit의 실제 사진·영역 지정, Blended Diffusion의 편집 영역 제한을 참고했다. 이번에 생선 12장과 양초 8장의 영역을 원본에서 직접 지정하고, 편집 마스크 밖을 픽셀 단위로 일치시켰다. [InstructPix2Pix](https://arxiv.org/abs/2211.09800) · [MagicBrush](https://arxiv.org/abs/2306.10012) · [UltraEdit](https://arxiv.org/abs/2407.05282) · [Blended Diffusion](https://arxiv.org/abs/2111.14818) |
| 정답과 픽셀 오차가 낮아도 사람이 더 자연스럽다고 볼 보장은 없다. 생성 기반 복원은 세부 묘사를 새로 지어내거나 물체를 바꿀 수 있다. | SeeSR와 SUPIR의 의미 보존·충실도 실험을 참고했다. 자연스러운 사진을 그대로 돌려주는 대조 26쌍을 넣었다. 결과는 손댄 영역의 자연스러움과 손대지 말아야 할 영역의 보존을 분리해 채점한다. [Perception–Distortion Tradeoff](https://arxiv.org/abs/1711.06077) · [SeeSR](https://openaccess.thecvf.com/content/CVPR2024/papers/Wu_SeeSR_Towards_Semantics-Aware_Real-World_Image_Super-Resolution_CVPR_2024_paper.pdf) · [SUPIR](https://openaccess.thecvf.com/content/CVPR2024/papers/Yu_Scaling_Up_to_Excellence_Practicing_Model_Scaling_for_Photo-Realistic_Image_Restoration_CVPR_2024_paper.pdf) |
| 수작업으로 만든 결함의 분포와 진짜 생성 결과 사이의 차이는 남는다. 실사와 MOSS를 서로 다른 장면인 채 정답으로 묶으면 복원 과정에 장면 변경까지 학습된다. | 유사한 도메인 차이를 직접 다룬 unpaired SR 연구를 검토했다. 1차 구현은 실제 MOSS 실패를 합성 강도 확인과 독립 실험에 사용한다. 같은 MOSS 입력을 무복원·무학습 편집 경로·학습한 복원 경로에 넣고 비교한다. 실패하면 이를 합성–실제 전이 실패로 판정하며 합성 지표만으로 개선 결론을 내리지 않는다. [Learning to Zoom-in via Learning to Zoom-out](https://arxiv.org/abs/2001.02381) · [Pseudo Controllable Restoration](https://openaccess.thecvf.com/content/CVPR2022W/NTIRE/papers/Romero_Unpaired_Real-World_Super-Resolution_With_Pseudo_Controllable_Restoration_CVPRW_2022_paper.pdf) |

## 복원 쌍을 만드는 규칙

| 원본에서 바꾸는 부분 | 학습용 | 검증용 | 보존할 부분 |
| --- | ---: | ---: | --- |
| 과하게 매끈한 표면 | 180 | 20 | 주요 윤곽·조명 위치·배경 |
| 반복되는 재질 무늬 | 58 | 6 | 원래 물체와 방향 |
| 뭉치거나 뜨는 광택 | 15 | 1 | 형태와 원래 광원의 방향 |
| 익은 통생선의 눈에 어두운 동공과 유리 같은 반사를 덧댐 | 30 | 2 | 머리·껍질·국물·접시 |
| 양초 불꽃을 심지 기준으로 늘리고 강한 변형에는 옆 불꽃을 추가 | 21 | 1 | 왁스, 용기, 배경과 주변 조명 |
| 자연스러운 사진을 그대로 통과시키는 대조 | 26 | 0 | 전체 이미지 |
| 합계 | **330** | **30** | 270장과 30장의 원본 분리 |

눈의 맑기 자체를 모든 생선에 같은 값으로 강제하지 않는다. 촬영 각도·재료·조리 방식에 따라 원래 눈의 색과 반사가 다르므로 원본 사진의 상태가 정답이다. 불꽃의 강한 변형은 왁스 가장자리에 붙은 것처럼 보이는 두 번째 불꽃으로 일부 사례를 근사한다. 실제 생성에서 보였던 종잇장 같은 왁스의 형상 전체까지 픽셀 변형으로 재현한 상태는 아니다. 눈·불꽃은 각각 실사 평가 사진에서 위치를 확인했다. 생성 예시 중 생선 머리 수처럼 구조 자체가 틀어진 경우는 별 점수로 기록한다. [익은 눈이 보이는 통도미 원본](https://vfoodjourney.com/2017/03/30/braised-sea-bream-with-mediterranean-sauce/) · [Lyu 연구실의 반사 단서 연구](https://arxiv.org/abs/2009.11924)

마스크 밖 픽셀 비교에 쓰는 원래 마스크와 학습 손실에 쓰는 마스크를 구분했다. 눈과 심지는 전체 화면에서 너무 작아 전역 손실에 묻히기 쉽다. AI Toolkit의 영역별 손실을 켜고, 마스크를 8px 확장해 잠재 표현으로 줄어들 때 작은 눈·심지가 사라질 가능성을 낮췄다. 마스크 밖 가중치 0.2를 남겨 보존 신호도 학습한다. 변경 없는 대조 26쌍은 전역 가중치 1이다. [AI Toolkit의 마스크 리사이즈·손실 적용 구현](https://github.com/ostris/ai-toolkit/blob/e811eda3e4ab1684542eafc63ad3648d8dc532d9/extensions_built_in/sd_trainer/SDTrainer.py)

## 학습 수치를 정한 근거

### 기존 600스텝과 공개 설정을 환산해 비교

배치 1·누적 2에서 270장은 한 에포크당 135회 가중치 갱신이다. 이전 600스텝은 약 4.44회 노출이다. 이 값은 체크포인트 중 초반 구간을 확인하는 데는 쓸 수 있다. 다양한 소재에서 미세 표현이 바뀌고 있는지, 통생선과 양초 개선이 서로 영향을 주는지 판단하려면 그 이후 체크포인트도 비교해야 한다.

- 비교적 가까운 질감 사례는 RAW Upscale MOSS다. 제작자가 MOSS Base, 1024, rank/alpha 16/16, 2,000스텝을 공개했다. 추론 예시에는 가속 LoRA가 붙었고 데이터 수와 노출 횟수는 확인할 수 없다. 1024와 중간 저장을 참고하고, 기존과 같은 일반 50스텝 추론으로 평가한다. [제작자 실험 기록](https://www.reddit.com/r/StableDiffusion/comments/1xbzfa1/moss_detailer_lora_built_with_lora_dataset_studio/)
- 같은 SFT 공개 사례는 1024, 1,000쌍, 업데이트 2,000회·유효 배치 2로 약 4회 노출이었다. 캐릭터 적응과 우리 질감 문제는 데이터 규모와 목표가 다르다. 2,000이라는 숫자가 적절하다는 근거보다, 업데이트와 노출 횟수를 함께 적어야 하는 근거다. [JustInEchoes가 공개한 훈련 카드](https://huggingface.co/JustInEchoes/Senko-san-NAI-V5-Curated-HD-ULTRA-MOSS-Image-Base-V1)
- 512px·rank 8·짧은 학습의 VRAM 성공 사례도 있고, 같은 글의 500장 콘셉트 실험 댓글은 MOSS에서 4,250스텝을 가장 좋게 봤다고 보고했다. 후자는 제작자가 직접 제시한 평가지만 유효 배치 정보와 같은 조건의 비교 결과가 부족하다. 넓은 범위의 체크포인트를 둘 근거로 사용했다. [AcademiaSD 설정 및 사용자 실험](https://www.reddit.com/r/StableDiffusion/comments/1xarw4c/how_to_train_mossimage_loras_locally_8_gb_vram/)
- 도구 제작자는 낮은 노이즈를 강하게 늘려 소수의 인물 사진에서 닮은 정도가 나아졌다고 보고했다. 다른 사용자는 사물에 같은 강도가 필요한지 의문을 제기했다. P2 논문은 다른 모델과 목표에서 아주 미세한 영역의 비중을 낮춰 오히려 이득을 봤다. 이번에는 Style 학습의 전체 노이즈 범위를 유지하고 낮은 쪽을 완만하게 더 보게 했다. SFT 기반 실험에서 효과가 작거나 디테일과 구도가 나빠지면 같은 조건에서 표준 분포를 비교한다. [Fizgig 실험과 반례](https://www.reddit.com/r/StableDiffusion/comments/1xazk0f/fizgig_881_a_new_mossimage_training_technique/) · [P2](https://arxiv.org/abs/2204.00227) · [SD3의 flow 훈련 비교](https://arxiv.org/abs/2403.03206)

### 이번에 넣은 설정

| | 생성용 Style LoRA | 이미지 쌍 복원 LoRA |
| --- | --- | --- |
| 학습기 | sd-scripts MOSS T2I | AI Toolkit MOSS edit |
| 초기 모델 | 같은 MOSS-Image-SFT 가중치 | 같은 MOSS-Image-SFT 가중치, 이미지 참조용 비전 인코더 사용 |
| 이미지 | 1024px 면적, 비율에 가까운 버킷 | 1024px 면적, 정답과 참조 같은 크기·파일명 |
| 노출 | 일반 253장 1회, 우선 17장 2회로 에포크당 287회 | 330쌍, 우선 소재의 원본마다 3개 강도 |
| 예산 | 16에포크, 144 × 16 = 2,304 업데이트 | 유효 배치 2, 330 × 12 ÷ 2 = 1,980 업데이트 |
| 보존 방향 | 텍스트 인코더·Q/K 동결, V/O·FFN down rank 16, FFN up rank 8 | 텍스트 및 참조 인코더 동결, Q/K와 SFT의 무조건 분기에서 건너뛰는 22번 층 제외 |
| 학습률 | 일반 7e-5, FFN up 1.5e-5, alpha 8, 144회 워밍업 후 cosine | 4e-5에서 1e-5까지 cosine, rank/alpha 16/16 |
| 선택 | 4/8/12/16에포크 비교, 중간 상태는 2에포크마다 보존 | 2에포크마다 저장, 학습 전과 동일한 참조·시드로 미리보기 |

B-LoRA와 SplitFlux가 다른 네트워크에서 보여준 것은 층 선택에 따라 내용·스타일이 다르게 반응할 수 있다는 점이다. MOSS의 층 번호에 그대로 대응시키지 않았다. MOSS 사용자의 Q/K·FFN up 관찰은 질감에 필요한 FFN up을 작게 남기는 근거 중 하나로 삼았다. 실제로 구도와 글자 보존이 나아지는지는 출력으로 판정한다. FFN up의 rank를 반으로 줄이면 같은 alpha에서 `alpha/rank`는 두 배가 되므로 이 그룹의 학습률도 별도로 낮췄다. [B-LoRA](https://arxiv.org/abs/2403.07500) · [SplitFlux](https://arxiv.org/abs/2511.15258) · [MOSS 사용자 층별 실험 댓글](https://www.reddit.com/r/StableDiffusion/comments/1xarw4c/how_to_train_mossimage_loras_locally_8_gb_vram/)

MOSS 학습기의 truncated logit-normal은 `sigmoid(-z)`를 쓰므로 평균을 **-1.09에서 -0.85로 올리는 것**이 낮은 노이즈를 더 뽑는 방향이다. 고정한 학습기의 표본 추출 함수를 각각 20만 회 실행한 결과, σ ≤ 0.25 비중은 약 1.13%에서 1.94%로 늘었다. Fizgig 인물 실험의 낮은 노이즈 구간은 정의와 배정 방식이 달라 이 비율과 직접 비교할 수 없다. 이 수치와 16에포크는 데이터에 맞춘 시작 예산이다. 최적 학습률이나 종료점은 실제 생성 결과를 보고 정한다. [고정한 학습기의 수식과 구현](https://github.com/kohya-ss/sd-scripts/blob/88ff6b5391e89822d0463df8769591273d0d28b1/library/flux_train_utils.py)

편집 학습기는 참조 이미지가 텍스트 및 이미지 토큰으로 들어가는 실제 paired 경로가 필요하다. SimpleTuner도 정렬된 쌍을 지원한다. 이번 구현은 AI Toolkit의 MOSS edit 경로로 구성해 정답과 조건을 API에서 분리하고, 동일 입력에 대한 학습 전 미리보기를 얻는다. 범용 편집 LoRA 사례는 다른 인코딩·주의 구현을 쓸 수 있으므로 가중치 파일을 서로 바꿔 쓰기 전에 호환성을 확인해야 한다. [SimpleTuner의 reference strict](https://docs.simpletuner.io/quickstart/MOSS_IMAGE/) · [AI Toolkit 참조 토큰 구현](https://github.com/ostris/ai-toolkit/blob/e811eda3e4ab1684542eafc63ad3648d8dc532d9/extensions_built_in/diffusion_models/moss_image/moss_image.py) · [독립 MOSS Edit 구현](https://github.com/Chenkin-x/Moss-Image-Edit)

## 통과 기준과 비교군

1. 텍스트 생성 비교는 같은 SFT에서 무적용, 기존 Realistic Snapshot, 새 Style을 비교한다. 프롬프트, 시드, 화면비, 추론 스텝, CFG, 가속·후처리 조건을 맞춘다. 현재 문제가 있는 조명과 다른 조명 조건을 함께 넣는다.
2. 복원은 같은 MOSS 입력의 그대로 출력, 학습 전 MOSS 편집 경로, 학습된 복원 경로를 비교한다. 생성용 Style의 출력에도 같은 편집 대조를 붙이면 두 단계 각각의 기여를 볼 수 있다. 입력까지 다른 두 결과만 비교하면 그 기여를 분리하기 어렵다.
3. 눈·불꽃·질감 자연스러움과 조명·구도·물체 개수 보존을 별개로 기록한다. 합성 검증에는 마스크 내부와 외부의 오차를 나눠 보고, 진짜 MOSS 출력에는 장면이 일치하는 실사 정답이 없으므로 블라인드 선호와 보존 점수로 판단한다. 자연스러운 입력에서 체계적으로 손상이 생기거나 실제 MOSS 출력에 개선이 없으면 통과시키지 않는다.
4. 체크포인트 선택용 20쌍과 최종 40쌍을 먼저 고정한다. 두 샘플군 모두 통구이·조림·양초와 일반 소재를 포함한다. `baseline-013`, `baseline-204`는 이번 결함 설계에 참조했으므로 최종 표본에서 빼고, 동일한 장면과 시드는 비교군마다 공유한다. 최종 결과는 전체 평균과 소재별 사례를 함께 본다.

[PIE-Bench의 편집 영역과 배경 보존 평가](https://github.com/cure-lab/PnPInversion) · [Diffusion-DPO의 선호 비교 목적](https://arxiv.org/abs/2311.12908)
