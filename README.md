# Rockburst Early Warning Model Using Windowed RMS History and Acoustic Emission Signals

**RMS 구간별 이력과 음향 방출 신호를 활용한 Rockburst 조기경보 모델**

ACK 2026 학술발표대회 · 논문집 33권 2호, pp. 553–556  
정지성, 설재훈, 김가빈, 이규원, 오준석, 김영균

[Paper](https://kiss.kstudy.com/Detail/Ar?key=4291031)

## Overview

음향 방출(Acoustic Emission, AE) 신호를 기반으로 암반의 파괴 위험과 파괴까지 남은 시간(Time to Failure, TTF)을 동시에 예측하는 조기경보 연구이다.

현재 구간의 시간–주파수 정보를 나타내는 스펙트로그램과 직전 20개 구간의 RMS 이력을 서로 다른 시간척도에서 인코딩하고 결합하는 **CTPF(Cross-Timescale Precursor State Fusion)** 모델을 제안하였다.

스펙트로그램 단독 모델과 저차원 상태 특징 기반의 고전 모델을 비교하고, 제거 실험을 통해 시간적 이력 정보가 탐지 성능에 미치는 기여를 분석하였다. 또한 교차 어텐션의 시간적 가중치와 프레임 마스킹 실험을 통해 모델의 판단 근거를 검토하였다.

## Problem Statement

Rockburst는 암반에 축적된 탄성 변형 에너지가 급격히 방출되면서 발생하는 재해이다. 파괴에 앞서 미세 균열과 손상이 누적되므로, 순간적으로 관측되는 AE 신호가 유사하더라도 이전 상태에 따라 파괴까지 남은 시간은 달라질 수 있다.

- 개별 구간의 스펙트로그램은 해당 구간 내부의 시간–주파수 특성을 나타내지만, 이전 구간으로 이어지는 RMS 이력은 직접 포함하지 않는다.
- 다중 입력 모델의 성능 향상이 정보의 상호 보완성에서 기인하는지, 네트워크 복잡도에서 기인하는지 분리하여 검증할 필요가 있다.

본 연구에서는 **구간 경계를 넘는 RMS 이력이 스펙트로그램에 없는 유의미한 예측 정보를 제공하는지** 확인하고자 하였다.

## Method

### Precursor State Vector

현재 구간 내부의 신호 특성과 이전 구간에서 얻은 RMS 이력을 결합하여 6차원 전조 상태 벡터를 구성한다.

<div align="center">

| Group | Feature | Description | Window |
| :--- | :--- | :--- | :---: |
| Intra | RMS Amplitude | 음향 방출 세기 | 39.30 ms |
| Intra | Kurtosis | 파형의 첨도 | 39.30 ms |
| Intra | Peak Amplitude | 최대 절대 진폭 | 39.30 ms |
| Intra | Crest Factor | Peak / RMS | 39.30 ms |
| Inter | RMS Trend Slope | 직전 RMS 이력의 추세 기울기 | 0.786 s |
| Inter | Windowed RMS Sum | 직전 20개 구간의 RMS 이동합 | 0.786 s |

</div>

현재 구간의 파형을 $x_1,\ldots,x_L$이라 할 때 RMS 진폭은 다음과 같다.

$$
r_t=\sqrt{\frac{1}{L}\sum_{j=1}^{L}x_j^2}
$$

직전 20개 구간의 RMS 이력이 확보된 경우 이동합은 다음과 같이 정의된다.

$$
s_t=\sum_{k=1}^{20}r_{t-k}
$$

이동합은 현재 구간을 포함하지 않으며, 파괴 사이클 전체의 누적 에너지가 아닌 제한된 시간창 내 RMS 진폭의 합이다. 파괴 사이클마다 이력을 초기화하고, 공개 구현에서는 이력 길이가 부족한 초기 구간에 대해 부분합을 전체 창 길이로 환산한다(이력이 없는 경우 0).

### CTPF Architecture

<p align="center">
  <a href="Image_Data/fig2_ctpf_architecture.png"><img src="Image_Data/fig2_ctpf_architecture.png" width="720" alt="CTPF architecture with fast spectrogram encoder, slow state encoder and asymmetric cross-attention"></a><br>
  <sub>Cross-Timescale Precursor State Fusion (CTPF)</sub>
</p>

- **Fast Branch**: 1,501 × 101 스펙트로그램을 2D CNN으로 인코딩한다. 주파수 축만 축약하여 101개 시간 프레임을 유지하고, 2계층 LSTM으로 각 프레임의 128차원 표현을 생성한다.
- **Slow Branch**: 6차원 전조 상태 벡터를 MLP로 인코딩하여 128차원 질의(Query) 표현을 생성한다.
- **Asymmetric Cross-Attention**: 느린 척도의 상태 표현을 Query로, 빠른 척도의 시퀀스 표현을 Key 및 Value로 사용하는 4-head Attention을 적용한다. 상태 정보가 직접 전달되도록 Query 잔차 연결을 추가한다.
- **Multi-Task Heads**: 융합 표현으로부터 경보 확률과 정규화된 TTF를 각각 추정한다.

$$
z=\mathrm{MultiHeadAttention}(Q_{\mathrm{slow}},K_{\mathrm{fast}},V_{\mathrm{fast}})+Q_{\mathrm{slow}}
$$

이 구조는 이전 구간의 상태 정보에 따라 현재 스펙트로그램의 시간적 특성을 참조하도록 설계되었다.

### Loss Function

분류와 회귀를 공동 학습하기 위해 Focal Loss, TTF 회귀 오차 및 RMS 기반 가중 항을 결합한다.

$$
\mathcal{L}=\mathcal{L}_{\mathrm{focal}}+w_{\mathrm{TTF}}\mathcal{L}_{\mathrm{MSE}}+\lambda_p\mathcal{L}_{\mathrm{RMS}}
$$

- **Focal Loss**: 클래스 불균형을 고려한 분류 손실. 공개 코드의 기본값은 γ = 2.0, 양성 클래스 α = 0.6이다.
- **TTF Regression Loss**: 정규화된 TTF 예측값과 정답 사이의 평균제곱오차.
- **RMS-Weighted Loss**: RMS 진폭이 높은 구간의 회귀 오차에 추가 비용을 부과하는 항(λₚ = 0.15). 물리 지배방정식을 제약하는 손실은 아니다.

학습 분할의 TTF 최댓값을 기준으로 정규화하고, 평가 시 예측값을 초 단위로 역변환한다.

## Experiments

### Dataset & Preprocessing

[LANL Earthquake Prediction Dataset](https://www.kaggle.com/c/LANL-Earthquake-Prediction)의 실험실 직접전단 마찰 실험에서 반복된 stick–slip 파괴 사이클의 AE 연속파형과 TTF를 사용하였다.

<p align="center">
  <a href="Image_Data/fig1_ae_spectrogram_noise_injection.png"><img src="Image_Data/fig1_ae_spectrogram_noise_injection.png" width="560" alt="Acoustic emission spectrogram with synthetic low-frequency interference"></a><br>
  <sub>Acoustic emission spectrogram with synthetic low-frequency interference</sub>
</p>

<div align="center">

| Parameter | Configuration |
| :--- | :---: |
| Sampling Rate | 4 MHz |
| Segment Size | 150,000 samples |
| Segment Duration | 37.5 ms (nominal), 39.30 ms (measured median) |
| STFT Window / Overlap | 3,000 samples / 50% |
| Spectrogram Size | 1,501 × 101 |
| Synthetic Noise Band | DC–10.0 kHz (lowest 8 bins) |
| RMS History | Previous 20 segments (0.786 s) |
| Warning Label | TTF ≤ 3.0 s |

</div>

저주파 8개 bin에 가우시안 잡음을 가산하여 기계 소음이 포함된 합성 조건을 구성하였다. 이 잡음은 실제 TBM 측정 스펙트럼이 아닌 가상 시나리오이다.

사이클 경계 및 미완결 사이클을 제외한 4,131개 구간과 16개 완전 파괴 사이클을 확보하였으며, 동일 사이클의 구간이 학습과 평가에 중복되지 않도록 시간순으로 분할하였다.

<div align="center">

| Split | Cycles | Segments |
| :--- | :---: | :---: |
| Train | 10 | 2,493 |
| Validation | 3 | 800 |
| Test | 3 | 838 |
| **Total** | **16** | **4,131** |

<sub>공개 결과 파일 <a href="results/split_summary.json">split_summary.json</a> 기준.</sub>

</div>

### Training & Evaluation Protocol

- **Comparison Models**: CTPF, CTPF w/o Attention, Logistic / Ridge, Gradient Boosting, Spectrogram-only.
- **Training**: 심층 모델에 동일한 학습률·회귀 손실 가중치 탐색 범위를 적용하고, 검증 PR-AUC와 R²의 합을 기준으로 모델 설정을 선택하였다.
- **Metrics**: PR-AUC를 주 지표로 사용하고 Recall, FAR(False Alarm Rate), RMSE, R²를 함께 비교하였다. Test 경보 비율은 0.276이다.
- **Statistical Validation**: 평가 15개 시드, 동일 시드의 심층 모델 간 대응 t-검정, 고전 모델과의 비교는 Welch 검정, 다중비교는 Holm–Bonferroni 보정을 적용하였다.
- **Ablation**: 8개 시드로 개별 특징, 특징군 및 전체 상태 정보의 기여를 비교하고 융합 방식과 손실 함수의 영향도 분석하였다.

### Operating Point Selection

미탐지 감소와 오경보 제어를 함께 고려하기 위해 Validation에서 허용 오경보율 제약 아래 Recall을 최대화하는 임계값을 선정하고, Test에서는 이를 변경하지 않았다.

$$
t^*=\arg\max_t\,\mathrm{Recall}_{\mathrm{val}}(t)
\quad\text{s.t.}\quad
\mathrm{FAR}_{\mathrm{val}}(t)\leq\kappa\,\mathrm{FAR}_{\mathrm{target}}
$$

목표 FAR은 15%, 안전계수 κ는 0.6으로 설정하여 Validation에서는 FAR 9% 이하를 목표로 삼았다. 모델별 운영점의 차이를 분리하기 위해 Test의 8개 공통 FAR(2.5–20%)에서 Recall을 비교하였다.

## Results

### Classification & Regression Performance

<div align="center">

| Model | Input | PR-AUC ↑ | Recall ↑ (%) | FAR ↓ (%) | RMSE ↓ (s) | R² ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **CTPF (Ours)** | Spec + State | **0.7359** | **80.98** | 16.29 | **2.627** | **0.502** |
| CTPF w/o Attention | Spec + State | 0.7328 | 80.26 | 16.14 | 2.637 | 0.498 |
| Logistic / Ridge | State | 0.7261 | 75.96 | 18.78 | 2.884 | 0.400 |
| Gradient Boosting | State | 0.6908 | 61.93 | **13.07** | 2.915 | 0.387 |
| Spectrogram-only | Spec | 0.5875 | 50.48 | 13.63 | 2.979 | 0.360 |

</div>

<sub>분류 지표는 논문 표 2, 회귀 지표는 기존 실험 기록에 수록된 15개 시드 평균 기준.</sub>

CTPF는 스펙트로그램 단독 모델 대비 PR-AUC가 **0.1484점(약 25.3%)**, Recall이 **30.50%p** 증가하고 TTF RMSE가 0.352초 감소하였다. 반면 FAR은 13.63%에서 16.29%로 상승했으므로 운영점 차이를 고려해야 한다.

상태 특징만 사용하는 Logistic / Ridge의 PR-AUC(0.7261)가 스펙트로그램 단독 모델(0.5875)을 상회하여, 판별에 유효한 정보가 저차원 상태 특징에 상당 부분 포함되어 있음을 확인하였다.

[Detailed results](results/summary_mean_std.csv) · [Statistical results](results/significance_main.csv)

### Matched-FAR Evaluation

<p align="center">
  <a href="Image_Data/fig3_matched_far_recall.png"><img src="Image_Data/fig3_matched_far_recall.png" width="660" alt="Recall comparison across eight matched false alarm rate levels"></a><br>
  <sub>Recall comparison at matched false alarm rates</sub>
</p>

<div align="center">

| Model | Recall at FAR 15% |
| :--- | :---: |
| **CTPF (Ours)** | **76.7%** |
| Logistic / Ridge | 68.8% |
| Gradient Boosting | 66.8% |

</div>

- FAR 10% 이하에서는 CTPF와 고전 모델 간 유의한 차이가 확인되지 않았으며, 스펙트로그램 단독 모델과의 차이는 전 구간에서 유의하였다.
- FAR 15%에서 CTPF는 Logistic / Ridge 대비 7.9%p, Gradient Boosting 대비 9.9%p 높은 Recall을 기록하였으며 두 비교 모두 Holm 보정 후 유의하였다.
- FAR 20%에서도 각각 9.1%p와 10.8%p의 격차가 유지되었다.

공통 FAR 결과는 Test 평가 곡선상의 동일 오경보율 비교값으로, 배포 시 고정 임계값으로 달성되는 성능과 구분한다.

### Ablation Study

<p align="center">
  <a href="Image_Data/fig4_ablation_pr_auc.png"><img src="Image_Data/fig4_ablation_pr_auc.png" width="680" alt="PR-AUC changes after individual and grouped precursor feature ablation"></a><br>
  <sub>Contribution of precursor state features to PR-AUC</sub>
</p>

특징을 제거할 때 학습 분할 평균값으로 대체하여 입력 차원 수 변화에 따른 영향을 배제하였다.

- **Inter Features**: 두 이력 특징을 제거하면 PR-AUC가 0.735에서 0.593으로 19.30% 하락하여 스펙트로그램 단독 모델 수준에 가까워졌다.
- **Intra Features**: 네 특징을 모두 제거했을 때 PR-AUC 감소율은 0.60%에 그쳤으며 유의하지 않았다.
- **Windowed RMS Sum**: 단독 제거 시 PR-AUC가 0.052 감소하였다. RMS Trend Slope 단독 제거 시에는 0.008 증가했지만, 두 특징 동시 제거 시 하락 폭은 0.142로 커졌다.
- **Fusion & Loss**: 단순 결합과 교차 어텐션 사이의 PR-AUC 차이는 약 0.003이며 통계적으로 유의하지 않았다. 손실 항에 대한 제거 실험에서도 유의한 차이는 확인되지 않았다.

성능 향상의 주된 원인은 특정 융합 구조보다 **구간 간 RMS 이력을 포함한 서로 다른 시간척도의 정보 결합**임을 보여준다.

[Feature ablation results](results/ablation_summary.csv) · [Fusion ablation results](results/significance_fusion_ablation.csv)

### Attention Analysis

<p align="center">
  <a href="Image_Data/fig5a_attention_diff_by_frame.png"><img src="Image_Data/fig5a_attention_diff_by_frame.png" width="420" alt="Frame-wise attention difference between warning and normal samples"></a>
  <a href="Image_Data/fig5b_attention_entropy_boxplot.png"><img src="Image_Data/fig5b_attention_entropy_boxplot.png" width="255" alt="Normalized attention entropy for warning and normal samples"></a><br>
  <sub>Frame-wise attention difference (left) · Normalized entropy (right)</sub>
</p>

경보 구간과 정상 구간의 가중치 분포를 비교하고, 정규화 엔트로피를 통해 가중치가 분포하는 시간 범위를 분석하였다. 경보 구간의 엔트로피는 유의하게 낮았지만, 유효 프레임 수는 여전히 101개의 절반 이상으로 나타났다.

<p align="center">
  <a href="Image_Data/fig5c_attention_deletion_test.png"><img src="Image_Data/fig5c_attention_deletion_test.png" width="520" alt="Attention-guided versus random time frame masking deletion test"></a><br>
  <sub>Attention-guided frame deletion vs. random deletion</sub>
</p>

상위 가중치 프레임을 마스킹한 경우 무작위 프레임을 같은 개수만큼 마스킹한 경우보다 경보 확률의 절대 변화량이 약 **3.18–3.24배** 컸다(k = 5, 10, 20, 모두 p < 0.001).

교차 어텐션의 직접적인 분류 성능 개선은 유의하지 않았지만, 해당 모델의 예측에 관여하는 시간적 위치를 확인할 수 있는 분석 단서를 제공하였다.

### Real-Time Processing

<div align="center">

| Stage | Mean Latency |
| :--- | :---: |
| STFT Preprocessing | 3.347 ms |
| State Feature Computation | 1.718 ms |
| Tensor Transfer | 0.398 ms |
| Model Inference | 1.907 ms |
| **Total** | **7.370 ms** |

</div>

공개 측정 결과의 장치는 NVIDIA A100-SXM4-40GB이며, 평균 처리 시간은 실제 구간 발생 주기 39.30 ms보다 짧아 약 5.33배의 처리 여유를 확보하였다(P95: 7.620 ms). 이는 **신호 구간이 확보된 후** 전처리부터 추론까지의 처리 시간으로, 데이터 취득 시간과 현장 경보 전달·대피 시간을 포함하지 않는다.

[Attention and latency results](results/xai_latency.json)

### Discussion

현재 구간의 스펙트로그램뿐 아니라 이전 구간의 상태 이력을 결합하면 AE 기반 파괴 위험 예측을 개선할 수 있음을 확인하였다. 특히 제거 실험을 통해 입력 정보의 종류와 모델 구조의 기여를 분리하여 분석한 점에 의의가 있다.

실험실 규모의 TTF와 합성 잡음을 기반으로 한 연구이므로 3.0초의 라벨링 임계값은 현장의 대피 가능 시간을 의미하지 않는다. 향후 실제 굴착 환경에서 수집한 AE 및 소음 데이터를 활용한 검증과 경보 임계값 최적화로 확장할 수 있다.

## Repository Structure

```text
ACK2026_Rock-Burst-Early-Warning/
├── src/
│   ├── config.py                     # 실험 설정
│   ├── data.py                       # 데이터 로딩 및 전처리
│   ├── splitting.py                  # 파괴 사이클 기반 데이터 분할
│   ├── models.py                     # CTPF 및 비교 모델·손실 함수
│   ├── trainer.py                    # 학습 및 평가
│   ├── metrics.py                    # 평가 지표
│   ├── step0_download.py             # 데이터 준비
│   ├── step1_build_dataset.py        # 스펙트로그램 및 상태 특징 생성
│   ├── step2_tune.py                 # 하이퍼파라미터 탐색
│   ├── step2b_classical_baseline.py   # 고전 모델 비교
│   ├── step3_train_eval.py           # 모델 학습 및 성능 평가
│   ├── step4_stats.py                # 통계 검정
│   ├── step5_ablation.py             # 제거 실험
│   ├── step6_figures.py              # 결과 시각화
│   ├── step7_xai_latency.py          # 어텐션 및 지연시간 분석
│   ├── step8_diagnostics.py          # 추가 진단
│   ├── step9_operating_analysis.py   # 공통 FAR 비교
│   └── run_all.py                    # 전체 실험 파이프라인
├── Artifacts/                        # 학습 가중치 및 예측 캐시
├── results/                          # 실험·통계·민감도 결과
├── docs/figures/                     # 실험 결과 그림(PDF)
├── Image_Data/                       # README 설명 이미지
├── Reference/                        # 참고문헌
└── README.md
```

- [models.py](src/models.py): 이중 시간척도 모델, 교차 어텐션, 비교 네트워크 및 다중 과제 손실
- [step1_build_dataset.py](src/step1_build_dataset.py): STFT 및 RMS 이력 특징 생성
- [step5_ablation.py](src/step5_ablation.py): 특징 및 손실 함수 제거 실험
- [step7_xai_latency.py](src/step7_xai_latency.py): 판단 근거 분석 및 처리 지연 측정

## Publication & Citation

Jisung Jung, **Jaehoon Seol**, Gabeen Kim, Gyuwon Lee, JunSeok Oh, Younggyun Kim. *Rockburst Early Warning Model Using Windowed RMS History and Acoustic Emission Signals.* ACK 2026 학술발표대회 논문집, 33(2), 553–556, 2026. [Paper](https://kiss.kstudy.com/Detail/Ar?key=4291031)

```bibtex
@inproceedings{jung2026rockburst,
  title     = {Rockburst Early Warning Model Using Windowed RMS History and Acoustic Emission Signals},
  author    = {Jung, Jisung and Seol, Jaehoon and Kim, Gabeen and Lee, Gyuwon and Oh, JunSeok and Kim, Younggyun},
  booktitle = {ACK 2026 학술발표대회 논문집},
  volume    = {33},
  number    = {2},
  pages     = {553--556},
  year      = {2026},
  url       = {https://kiss.kstudy.com/Detail/Ar?key=4291031}
}
```

## References

- [Full reference list](Reference/reference.md)
