# 프로젝트 미션 평가 결과

Baseline, Comparison_1, Comparison_2, Final의 미션 이미지를 2026-11-29에 생성하고 같은 평가 영역에서 PSNR·SSIM을 계산했습니다. 20개 모두 생성·평가에 성공했습니다. 환경은 Python 3.10.12 / OpenCV 4.5.4 / NumPy 1.26.4, OpenCV·OpenBLAS·OMP 각 1스레드입니다.

## 방법론

| 결과 폴더 | 방법 | 국소 보정 | E2 이음선 |
| --- | --- | --- | --- |
| Baseline | SIFT / RANSAC / OpenCV ray BA | 없음 | 최대 거리 가중치 |
| Comparison_1 | RootSIFT / MAGSAC++ / NumPy ray BA | 없음 | 최대 거리 가중치 |
| Comparison_2 | RootSIFT / MAGSAC++ / NumPy ray BA | APAP | 최대 거리 가중치 |
| Final | RootSIFT / MAGSAC++ / NumPy ray BA | DIS | DP 최소 비용 경로 |

## 미션별 PSNR·SSIM

각 셀은 PSNR(dB) / SSIM입니다. 원본별 점수를 동일 가중 평균합니다.

| 미션 | Baseline | Comparison_1 | Comparison_2 | Final |
| --- | ---: | ---: | ---: | ---: |
| Q1 | 49.775 / 0.98869 | 50.125 / 0.98871 | 49.527 / 0.98867 | 48.387 / 0.98850 |
| Q2 | 22.179 / 0.67462 | 22.093 / 0.66656 | 22.763 / 0.75784 | 25.265 / 0.88122 |
| Q3 | 17.647 / 0.62002 | 17.688 / 0.62050 | 17.900 / 0.66627 | 18.568 / 0.70773 |
| E1 | 17.605 / 0.61841 | 17.646 / 0.61889 | 17.913 / 0.67046 | 18.789 / 0.74245 |
| E2 | 16.084 / 0.56074 | 16.116 / 0.55708 | 16.708 / 0.60886 | 17.486 / 0.68302 |

Final은 Q2·Q3·E1·E2에서 두 지표가 가장 높고 Q1은 Comparison_1이 높습니다. PSNR·SSIM은 원본 일치도이며 기하 정확도·미관을 직접 보장하지 않습니다. Baseline→Comparison_1은 BA 구현도 달라지며 APAP→DIS는 대응 정보와 정렬 기준이 함께 바뀝니다.

## 평가 영역

네 방법의 원본 좌표 공통 영역을 사용하며 E1/E2는 여덟 결과가 함께 공유하는 영역입니다. 다른 비교 집합의 점수와 직접 뺄셈하지 않습니다. 상세 규약은 [평가 지표](benchmarks.md)를 참고하세요.

| 미션 | 포함 결과 | 제외 결과 | 원본별 SSIM 유효 중심 수 |
| --- | ---: | ---: | --- |
| Q1 | 4 | 0 | 288094, 281607 |
| Q2 | 4 | 0 | 434408, 665297, 465364 |
| Q3 | 4 | 0 | 296269, 504079, 521512, 351960, 272178, 423452, 447949, 336740 |
| E1,E2 | 8 | 0 | 297983, 502930, 520708, 351260, 271566, 422241, 447503, 335602 |

## 결과 파일과 실행

저장소의 `results/`에는 네 방법의 공개 비교 이미지 20장이 포함되어 있습니다. 각 폴더에는 Q1_result.png, Q2_result.png, Q3_result.png, E1_result.png, E2_result.png가 있습니다.

| 방법 | 결과 이미지 폴더 |
| --- | --- |
| Baseline | [results/Baseline](../results/Baseline/) |
| Comparison_1 | [results/Comparison_1](../results/Comparison_1/) |
| Comparison_2 | [results/Comparison_2](../results/Comparison_2/) |
| Final | [results/Final](../results/Final/) |

`report.html`은 로컬 보고서로 저장소에는 포함되지 않습니다. `.gitignore`가 유지되어 있어도 이미 추적 중인 비교 PNG 20장은 배포에 포함됩니다. 추가 실행 결과는 공개 이미지를 보존하도록 별도 경로에 저장합니다.

```bash
python -B run.py --q all --out /tmp/is-ws-output
```

위 실행기는 Final의 PNG와 상태 JSON을 생성합니다. 현재 `stitching.py`로 생성한 다섯 이미지가 평가에 사용한 Final의 출력과 픽셀 단위로 일치함을 확인했습니다. 세 비교군의 실행 코드와 평가 실행기는 배포에 포함되지 않으므로 위 명령으로 다른 방법의 결과나 점수를 재계산할 수는 없습니다.

외부 점수는 [벤치마크 결과](benchmark_results.md)의 6,740건 평가 기록을 집계한 값입니다. 외부 Q1 평가와 다중 영상 미션 평가는 구분합니다.
