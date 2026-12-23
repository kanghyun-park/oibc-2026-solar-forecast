# OIBC 2026 태양광 발전량 예측

**전국 태양광 발전소 253곳을 두 그룹으로 묶고, 하루 전 오후 5시까지 공개된 정보만으로 다음 날 시간별 발전량을 예측했습니다.**

2026 POSTECH OIBC Big Data Challenge × 제6회 POSTECH-UNIST-KAIST AI & 데이터사이언스 경진대회에 팀으로 참가하며 만든 코드와 실험 기록입니다.

- 팀 최고 리더보드 정산금 **6,473,578,734원** (2026. 11. 13.)
- 단계별 독립 파이프라인 1개, 번호를 붙여 기록한 실험 묶음 258개와 후속 실험
- 대회 데이터와 예측 결과 파일은 포함하지 않습니다.

![주요 제출본의 리더보드 정산금](docs/leaderboard.png)

## 문제

예측이 빗나간 만큼 정산금에서 벌점이 빠집니다.

```text
정산금 = Σ SMP × 실제 발전량 − 0.10 × Σ SMP × k × |예측 − 실제|
k = 3 (11~15시), 그 밖의 시간은 1
```

- 오차는 발전소별이 아니라 **그룹 합계**로 계산합니다. 같은 그룹 안의 오차는 서로 상쇄됩니다.
- 낮 11~15시의 오차는 3배로 계산됩니다.
- 평가 기간은 2025년 6월부터 2026년 5월까지 1년입니다.

그래서 발전소 하나하나를 맞히는 것보다 **넓은 지역의 날씨를 함께 틀리지 않는 것**이 중요했습니다.

## 예측 구조

```mermaid
flowchart TD
    N["외부 기상 예보<br/>GFS · GEFS · ECMWF · CAMS · LDAPS"] --> A["층 A<br/>권역별 하늘 상태"]
    P["대회 제공 예보"] --> B["층 B<br/>관측 지점별 날씨"]
    A --> B
    A --> C["층 C<br/>발전소별 트리 모델"]
    B --> C
    H["태양 위치 · 패널 방향 추정"] --> C
    C --> D["신경망<br/>GRU + 발전소 간 어텐션"]
    C --> E["그룹 합계 직접 예측"]
    C --> F["그룹 합계 단위로 결합"]
    D --> F
    E --> F
```

| 파일 | 하는 일 |
|---|---|
| [`core.py`](src/core.py) | 시간 색인, 태양 위치, 데이터 읽기, 정산식 채점, 검증 구간 |
| [`ext.py`](src/ext.py) | 외부 예보를 고정 권역의 시간별 값으로 요약. 마감 이후 올라온 예보는 제외 |
| [`targets.py`](src/targets.py) | 지상 관측과 천리안 위성으로 권역별 하늘 상태 정답 만들기 |
| [`layer_a.py`](src/layer_a.py) | 외부 예보로 권역별 하늘 상태 예측 |
| [`layer_b.py`](src/layer_b.py) | 제공 예보를 지점별로 보정 |
| [`physics.py`](src/physics.py) | 발전 이력으로 패널 기울기와 방위를 추정하고 맑은 날 상한 계산 |
| [`layer_c.py`](src/layer_c.py) | 발전소 × 시간 단위 LightGBM, CatBoost |
| [`nn.py`](src/nn.py) | 하루 전체를 한 번에 보는 신경망. 손실 함수가 정산식과 같은 그룹 합계 오차 |
| [`topdown.py`](src/topdown.py) | 그룹 합계를 바로 예측하는 모델 |
| [`composition.py`](src/composition.py) | 오차가 잘 상쇄되도록 두 그룹 나누기 |
| [`combine.py`](src/combine.py) | 검증 구간에서 가중치를 정해 결합 |

최종 제출본은 이 파이프라인, 먼저 만든 1세대 모델, 팀원 모델의 예측을 섞은 결과입니다. 이 저장소에는 **제가 만든 두 번째 파이프라인**만 담았고, 팀원 코드와 1세대 코드는 넣지 않았습니다.

## 성능을 올린 것

| 시도 | 효과 |
|---|---|
| 처음부터 다시 만든 독립 파이프라인을 기존 모델과 절반씩 혼합 | 리더보드 **+224만 원** |
| 고장 등으로 발전이 멈춘 날을 학습에서 제외 | 검증 벌점 −7% (2025년 봄, 층 C 단독) |
| 외부 예보 원래 값을 발전소 모델에 직접 입력 | 검증 벌점 −7% (2025년 봄, 층 C 단독) |
| 해 뜰 무렵과 질 무렵에 0으로 나온 예측 바로잡기 | 리더보드 **+51만 원** |
| GFS 예보를 촘촘한 고정 격자로 입력 | 리더보드 +22만 원 |

## 배운 점

- **검증 점수가 좋아도 틀릴 수 있습니다.** 비 예보가 있는 날의 예측을 조정하는 규칙은 과거 네 구간에서 모두 좋았지만, 다른 변경과 함께 제출하자 정산금이 358만 원 줄었습니다. 규칙을 더하는 것보다 구조적인 오류를 고치는 편이 안전했습니다.
- **한 구간만 보고 고르면 안 됩니다.** 봄 구간에서 좋아진 모델이 겨울에는 나빠지는 일이 많아, 계절이 다른 세 구간에서 함께 판정했습니다.
- **비슷한 모델을 늘리는 것보다 다르게 만든 모델 하나가 낫습니다.** 가장 큰 상승은 독립 파이프라인을 섞었을 때 나왔습니다.
- **시간 맞춤을 의심해야 합니다.** ECMWF 예보가 3시간 늦게 들어가던 버그를 시각별 평균을 비교해 찾았습니다.

기각한 실험까지 포함한 요약은 [실험 기록](docs/experiments.md)에 있습니다.

## 실행 방법

Python 3.13에서 코드 검사를 확인했습니다. 대회 데이터가 없으면 전체 학습은 실행할 수 없습니다.

```bash
git clone https://github.com/kanghyun-park/oibc-2026-solar-forecast.git
cd oibc-2026-solar-forecast
pip install -r requirements.txt
python -m pytest -q tests      # 대회 데이터 없이 실행 가능
```

데이터가 있다면 `data/`에 두거나 환경 변수 `OIBC_DATA`로 위치를 지정합니다. 외부 예보는 `download/`의 스크립트로 받습니다. 기상청과 CAMS 인증키는 환경 변수 `KMA_API_KEY`, `KMA_BULK_API_KEY`, `ADS_API_KEY`에서 읽습니다.

```bash
cd src
python ext.py
python targets.py
python layer_a.py F1 F2 F3 F4 final
python layer_b.py F1 F2 F3 F4 final
python layer_c.py GB --dump --drop-outage 0.4
python layer_c.py GB --final --dump --drop-outage 0.4
python composition.py GB
python nn.py ../out/comp_v3.csv F1 F2 F3 F4 final
python topdown.py ../out/comp_v3.csv F1 F2 F3 F4 final
python combine.py GB,NN ../out/comp_v3.csv ../submissions/blend
```

기본 구성의 실행 순서입니다. 실제 제출에는 외부 변수 추가, 시드 평균 등 여러 옵션을 더 썼습니다. 지상 관측 정답을 만들려면 기상청 관측 지점 목록(`external/asos_meta/stn_sfc.txt`)도 따로 필요합니다.

## 폴더 구조

```text
oibc-2026-solar-forecast/
├── src/         # 예측 파이프라인
├── download/    # 외부 기상 예보와 관측 자료 내려받기
├── tests/       # 가상 데이터로 하는 검사
└── docs/        # 실험 기록, 그림
```

## 맡은 일

기획부터 외부 기상 자료 수집, 모델 설계와 구현, 검증, 결과 분석까지 맡았습니다. 이 저장소의 코드는 모두 제가 맡아 만든 부분입니다. 팀 최고 점수를 낸 제출본에는 팀원 모델의 예측도 25% 섞여 있습니다.

## 데이터와 AI 활용

- 대회 규정에 따라 원본 데이터, 발전소 정보, 발전소별 결과, 예측 파일은 공개하지 않습니다.
- 외부 예보는 NOAA, ECMWF, Copernicus, 기상청의 공개 자료를 사용했습니다.
- 코드 작성, 실험 자동화, 문서 정리에 Claude Code와 ChatGPT를 활용했습니다.
