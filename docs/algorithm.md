# 이미지 정합 방법론

## 비교 구성

| 단계 | Baseline | Comparison_1 | Comparison_2 | Final |
| --- | --- | --- | --- | --- |
| 특징점 검출 | SIFT | SIFT | SIFT | SIFT |
| 기술자 | SIFT | RootSIFT | RootSIFT | RootSIFT |
| 강건 추정 | RANSAC | MAGSAC++ | MAGSAC++ | MAGSAC++ |
| Q1 기하 | 평면 H | 평면 H | 평면 H | 평면 H |
| 다중 영상 BA | OpenCV ray BA | NumPy ray BA | NumPy ray BA | NumPy ray BA |
| 국소 보정 | 없음 | 없음 | APAP | DIS |
| E2 이음선 | 최대 거리 가중치 | 최대 거리 가중치 | 최대 거리 가중치 | DP 최소 비용 경로 |
| E2 합성 | global gain·멀티밴드 | 동일 | 동일 | 동일 |

Baseline은 Brown–Lowe 기반 참조이며 원 논문 전체의 재현은 아닙니다. Comparison_1은 기술자·강건 추정을 바꾼 전역 정합, Comparison_2는 Comparison_1에 APAP를 추가한 국소 정합, Final은 DIS와 E2 DP 이음선을 사용하는 최종 방법입니다. 네 이름은 결과 폴더와 일치합니다. 현재 `stitching.py`는 Final만 구현하고 비교군은 측정 결과와 방법 설명으로 제공합니다.

## Final 처리 순서

| 미션 | 기하·투영·합성 |
| --- | --- |
| Q1 | 평면 H → DIS → 덮어쓰기 |
| Q2 | 카메라 추정·ray BA → 평면 투영 → DIS·합성 → 원통 재투영 |
| Q3 | 평면 투영 가능 시 평면 DIS·합성 후 원통 재투영, 불가능 시 공통 원통에서 DIS·합성 |
| E1 | Q3와 같은 조건부 처리, 최종 투영은 구면 |
| E2 | E1과 같은 기하·DIS, 합성은 gain → DP 이음선 → 멀티밴드 |

평면 검사는 추정한 카메라 광선이 평면의 무한대 경계를 가로지르거나 뒤쪽에 놓이는지 확인합니다. 정합 품질을 비교해 모델을 선택하는 절차는 아닙니다. Q2는 평면 검사 실패 시 중단하고, Q3·E1·E2만 해당 기하 오류에서 곡면 처리로 전환합니다. 입력 일부를 제외한 결과를 성공으로 반환하지 않습니다.

## Final의 특징점과 강건 추정

SIFT 특징점을 최대 6,000개 추출합니다. RootSIFT는 SIFT 기술자를 L1 정규화한 뒤 각 성분의 제곱근을 취합니다. 기술자 사이에는 L2 거리를 사용합니다.

Q1은 BF 매칭과 비율 검사 0.75, `findHomography(USAC_MAGSAC)`을 사용합니다. 다중 영상은 OpenCV detail 매칭 후 MAGSAC++로 H와 inlier를 재추정합니다. Q2는 모든 영상 쌍을, Q3·E1·E2는 2×4 배치의 가로·세로·대각 이웃을 연결합니다. 최소 inlier 수는 10개입니다.

MAGSAC++에서 사용한 최대 반복 수는 5,000, 신뢰도는 0.995, 오차 상한은 작업 영상 기준 3px입니다. 임계값을 전혀 사용하지 않는 구현은 아닙니다.

## Final의 카메라 기하와 ray BA

Q1은 평면 H만 사용합니다. 다중 영상은 초기 카메라를 추정한 뒤 초점거리와 회전을 공동 최적화합니다. 대응하는 단위 광선을 r_i, r_j라 하면 잔차는 `sqrt(f_i*f_j) * (r_i-r_j)`입니다.

NumPy 구현은 log 초점거리와 첫 카메라를 제외한 회전 벡터를 LM 방식으로 최적화합니다. 첫 카메라 회전을 고정하고 전진 수치 미분으로 Jacobian을 계산하며 최대 70회 반복합니다. MAGSAC++ inlier를 별도 자료 구조로 전달하여 실제 최적화에 사용합니다. 기본 OpenCV Ray BA와 목적함수 계열은 같지만 변수화·수치 미분·종료 조건은 다릅니다. BA 이후 wave correction과 출력 축 정렬을 적용합니다.

## 국소 보정

Comparison_2의 APAP는 가까운 특징점 대응에 큰 가중치를 주는 Moving DLT로 위치별 변환을 계산합니다. 공통 투영 좌표에서 잔여 오차를 보정하는 적용이며 원 APAP 전체 파이프라인을 그대로 재현한 것은 아닙니다.

Final의 DIS는 투영된 영상 사이의 조밀한 변위를 추정합니다. Q1은 첫 영상을 고정하고, 다중 영상은 마지막 영상을 기준으로 역순 보정합니다. 양방향 일치 검사, 텍스처 신뢰도, 평활화, 경계 감쇠를 사용합니다. 이동 상한은 48px, 최소 Jacobian은 0.2입니다. 신뢰할 수 없는 광류는 적용하지 않고 전역 워프를 유지합니다.

DIS 대응 추정 중 밝기 정규화는 매칭용이며 출력 색을 바꾸지 않습니다. APAP와 DIS는 대응 정보의 밀도뿐 아니라 다중 영상 정렬 기준도 달라 단일 요소의 인과 효과로 해석할 수 없습니다.

## 합성과 E2 블렌딩

네 방법 모두 Q1-E1은 유효 마스크로 단순 덮어쓰기하고 E2만 global gain 보정과 멀티밴드 블렌딩을 적용합니다. E2 이음선은 Baseline·Comparison_1·Comparison_2에서 최대 거리 가중치로 선택하며, Final에서 DP 최소 비용 경로로 선택합니다. 다음 비용식은 Final의 DP 구현입니다.

DP 비용은 색 차이 + 0.5×기울기 차이 + 10×평활화한 DIS 크기 + 0.25×경계 크기입니다. 겹치는 영상 쌍마다 상하 또는 좌우 방향의 최소 비용 경로를 찾고, 쌍별 투표와 경계 거리 보조 가중치로 소유권을 정합니다. 전 영상의 단일 전역 최적해를 보장하는 방식은 아닙니다. 각 유효 픽셀에 소유자가 정확히 하나 있는지 확인합니다.

멀티밴드 블렌딩은 최대 5밴드를 사용합니다. 별도의 마스크 확장·비네팅 보정은 적용하지 않습니다.

## 비교 해석

Baseline→Comparison_1은 기술자·강건 추정·BA 구현이 함께 달라집니다. Comparison_1→Comparison_2는 APAP 추가 비교입니다. Comparison_2→Final은 APAP를 DIS로 교체하고 E2 이음선을 바꾼 비교입니다. 네 방법 비교에서는 국소 보정과 E2 이음선이 함께 달라지므로, Final의 결과 차이를 DP만의 효과로 해석할 수 없습니다. PSNR·SSIM 증가를 모든 장면의 기하 정확도나 시각 품질 우세로 일반화하지 않습니다.

## 참고문헌

- [Lowe, Distinctive Image Features from Scale-Invariant Keypoints, IJCV 2004](https://www.cs.ubc.ca/%7Elowe/papers/ijcv04.pdf)
- [Brown & Lowe, Automatic Panoramic Image Stitching using Invariant Features, IJCV 2007](https://www.cs.ubc.ca/%7Elowe/papers/07brown.pdf)
- [Arandjelović & Zisserman, Three things everyone should know to improve object retrieval, CVPR 2012](https://www.robots.ox.ac.uk/%7Evgg/publications/2012/Arandjelovic12/arandjelovic12.pdf)
- [Barath et al., MAGSAC++, CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/papers/Barath_MAGSAC_a_Fast_Reliable_and_Accurate_Robust_Estimator_CVPR_2020_paper.pdf)
- [Zaragoza et al., As-Projective-As-Possible Image Stitching with Moving DLT, CVPR 2013](https://openaccess.thecvf.com/content_cvpr_2013/html/Zaragoza_As-Projective-As-Possible_Image_Stitching_2013_CVPR_paper.html)
- [Kroeger et al., Fast Optical Flow using Dense Inverse Search, ECCV 2016](https://arxiv.org/abs/1603.03590)
- [OpenCV BundleAdjusterRay](https://docs.opencv.org/4.5.4/da/d7c/classcv_1_1detail_1_1BundleAdjusterRay.html)
