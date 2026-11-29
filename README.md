# Image Stitching

OpenCV와 NumPy로 여러 사진을 평면·원통·구면 파노라마로 정합합니다. SIFT 특징점과 RootSIFT 기술자로 대응점을 찾고, MAGSAC++와 ray bundle adjustment로 전역 기하를 추정한 뒤 DIS로 국소 오차를 보정합니다. 구면 블렌딩 결과에는 DP 이음선 선택과 멀티밴드 블렌딩을 적용합니다.

## 방법론 비교

| 방법 | 기술자 | 강건 추정 | 다중 영상 BA | 국소 보정 | E2 이음선 |
| --- | --- | --- | --- | --- | --- |
| Baseline · B0 | SIFT | RANSAC | OpenCV ray BA | 없음 | 최대 거리 가중치 |
| Robust global · F06 | RootSIFT | MAGSAC++ | NumPy ray BA | 없음 | 최대 거리 가중치 |
| Local APAP · F07 | RootSIFT | MAGSAC++ | NumPy ray BA | APAP | 최대 거리 가중치 |
| DIS control · D03 | RootSIFT | MAGSAC++ | NumPy ray BA | DIS | 최대 거리 가중치 |
| **Final · FINAL** | **RootSIFT** | **MAGSAC++** | **NumPy ray BA** | **DIS** | **최소 비용 DP** |

검출기는 모두 SIFT입니다. Q1은 BA 없이 평면 호모그래피를 사용합니다. FINAL과 D03은 E2 이음선 선택만 다르며 Q1-E1 결과는 동일합니다. 현재 배포 코드는 FINAL을 구현하고, 비교 방법의 정의와 측정 결과는 문서로 제공합니다.

## 벤치마크 결과

각 셀은 **PSNR(dB) / SSIM**이며 높을수록 비교 영상과 유사합니다. 공식 데이터셋을 사용한 프로젝트 평가 규약의 결과입니다.

| 방법 | HPatches · 580쌍 | UDIS-D · 1,105쌍 |
| --- | ---: | ---: |
| B0 | 17.925 / 0.66113 | 22.165 / 0.72530 |
| F06 | 18.027 / 0.66597 | 22.363 / 0.73230 |
| F07 | 18.298 / 0.68352 | 22.885 / 0.75529 |
| **FINAL** | **18.798 / 0.70658** | **23.942 / 0.79400** |

외부 평가는 각 방법의 Q1 두 영상 경로입니다. DP 이음선이나 다중 영상 BA의 효과를 측정한 표가 아닙니다. D03과 FINAL의 Q1은 동일합니다. [평가 조건과 영상 쌍별 점수](docs/benchmark_results.md)

## 프로젝트 미션 결과

Baseline·Comparison_1·Comparison_2·Final 네 방법의 공통 영역에서 새로 평가한 Final의 원본 일치도입니다.

| 미션 | 입력 | 결과 | PSNR(dB) | SSIM |
| --- | --- | --- | ---: | ---: |
| Q1 | 2장 | 평면 | 48.387 | 0.98850 |
| Q2 | 3장 | 원통 | 25.265 | 0.88122 |
| Q3 | 8장 | 원통 | 18.568 | 0.70773 |
| E1 | 8장 | 구면 | 18.789 | 0.74245 |
| E2 | 8장 | 구면·블렌딩 | 17.486 | 0.68302 |

Final은 Q2-E2의 두 지표에서 가장 높고 Q1은 Comparison_1이 높습니다. PSNR·SSIM은 원본 일치도이며 시각적 품질을 직접 보장하지 않습니다. [미션별 비교 및 해석](docs/mission_results.md)

## 처리 흐름

```mermaid
flowchart TD
    A[입력 사진] --> B[SIFT / RootSIFT]
    B --> C[매칭 / MAGSAC++]
    C --> D[Q1: 평면 H · Q2-E2: ray BA]
    D --> E[공통 평면 또는 곡면 투영]
    E --> F[DIS 국소 보정]
    F --> G{미션}
    G -->|Q1-E1| H[덮어쓰기]
    G -->|E2| I[Gain 보정 → DP 이음선 → 멀티밴드]
    H --> J[평면 경로의 Q2-E2는 원통·구면 재투영]
    I --> J
    J --> K[파노라마 반환]
```

Q2는 평면에서 정합·합성한 뒤 원통으로 재투영합니다. Q3·E1·E2는 평면 투영이 가능한 경우 같은 순서를 따르고, 불가능하면 공통 원통·구면에서 정합합니다. [알고리즘 상세](docs/algorithm.md)

## 설치

Python 3.10 이상, CPU 환경을 사용합니다.

```bash
git clone https://github.com/jungejblue/IS_ws.git
cd IS_ws
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

측정 환경은 Python 3.10.12 / OpenCV 4.5.4 / NumPy 1.26.4입니다. OpenCV wheel은 한 종류만 설치하세요. 의존성 범위는 설치 조건이며 측정 환경의 완전한 잠금 파일은 아닙니다.

## 실행

```bash
python -B run.py --q all --out results/Final
python -B run.py --q 2
python -B run.py --q e2
python -B run.py --q 2 --input /path/to/images --out /path/to/output
```

기본 입력은 `data/Q1`, `data/Q2`, `data/Q3`이며 E1·E2도 Q3 입력을 사용합니다. 파일명의 숫자 순서로 읽습니다. Q3의 8장은 윗줄 왼쪽부터 1-4, 아랫줄 왼쪽부터 5-8인 2×4 raster 순서여야 합니다.

로컬 비교 결과는 `results/Baseline`, `results/Comparison_1`, `results/Comparison_2`, `results/Final`에 각각 PNG 5장으로 정리되어 있습니다. 루트의 `report.html`에서 점수와 미션별 이미지를 확인할 수 있습니다. 제공 실행기로 재실행하면 선택한 출력 폴더에 PNG와 상태 JSON이 생성됩니다. 결과·보고서·캐시·벤치마크 데이터는 Git에서 제외합니다.

Python에서 직접 사용할 수도 있습니다.

```python
import stitching

image_paths = [f"data/Q2/Q2_img_{i}.JPG" for i in range(1, 4)]
panorama = stitching.q2(image_paths)
```

`q1`, `q2`, `q3`, `e1`, `e2`는 이미지 경로 리스트 하나를 받아 BGR `uint8` 배열 한 장을 반환합니다. 함수 내부에서 파일을 저장하거나 GUI를 열지 않습니다. Q2는 평면 투영이 불가능하면 오류를 반환하며 Q3·E1·E2는 해당 기하 오류에서 곡면 처리로 전환합니다.

## 저장소 구성

```text
stitching.py                 최종 정합 구현
run.py                       실행 및 결과 저장
requirements.txt             의존성
Agents.md                    유지보수 규칙
data/Q1, Q2, Q3              입력 사진
data/README.md               입력 형식·벤치마크 준비
data/benchmark_sources.json  다운로드 출처·해시
docs/algorithm.md            방법론과 비교 조건
docs/benchmarks.md           평가 지표·데이터셋·계산 규약
docs/benchmark_results.md    외부 데이터셋 결과
docs/mission_results.md      미션별 결과
docs/assignment/             과제 명세 원본
third_party/README.md        공식 참조 저장소 안내
```

## 평가 범위와 재현성

- `run.py`로 FINAL의 미션 결과를 재생성할 수 있습니다. 현재 배포에는 비교군 구현과 외부 평가 실행기가 포함되지 않습니다.
- 외부 점수는 2026-11-29의 네 방법 비교 기록입니다. 미션 점수는 네 방법 공통 영역의 새 측정입니다. 다른 비교 집합의 점수와 직접 빼지 않습니다.
- 실패 처리와 PSNR·SSIM 계산 조건은 [평가 규약](docs/benchmarks.md)에 명시합니다. 논문 표의 공식 평가 수치와 직접 비교하지 않습니다.
- B0→F06은 기술자·추정기뿐 아니라 BA 구현도 다릅니다. F07→FINAL은 APAP를 DIS로 교체하는 비교입니다.
- 벤치마크 자료는 [데이터 준비 안내](data/README.md)를 따라 별도로 내려받습니다. 정합 실행에는 필요하지 않습니다.

논문·공식 구현 출처는 [알고리즘 문서](docs/algorithm.md#참고문헌)에 정리했습니다.
