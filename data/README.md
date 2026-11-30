# 입력 데이터와 벤치마크 준비

## 프로젝트 입력

| 디렉터리 | 사진 수 | 사용 미션 | 순서 |
| --- | ---: | --- | --- |
| Q1 | 2 | Q1 | 파일명의 숫자 순서 |
| Q2 | 3 | Q2 | 파일명의 숫자 순서 |
| Q3 | 8 | Q3·E1·E2 | 윗줄 왼쪽→오른쪽 1-4, 아랫줄 5-8 |

Q3 파일명은 `Q3_img_1.jpg`부터 `Q3_img_8.jpg`까지입니다. 2×4 격자에서 이웃 사진이 겹치도록 촬영한 입력을 사용합니다. 다른 데이터는 해당 미션을 지정해 `python -B run.py --q 2 --input /path/to/images --out /tmp/is-ws-output`처럼 전달합니다. 정합 함수는 전달받은 경로만 읽습니다.

## 벤치마크 데이터

HPatches 전체 영상과 UDIS-D 시험 영상은 `data/benchmarks/`에 준비합니다. 이 데이터는 최종 미션 정합에 필요하지 않으며 Git에서 제외됩니다. 출처·파일 크기·SHA-256은 [benchmark_sources.json](benchmark_sources.json)에 기록되어 있습니다. 현재 배포에는 외부 평가 실행기가 포함되지 않습니다.

아래 명령은 저장소 루트에서 실행합니다.

## 벤치마크 참조 저장소를 로컬에 clone

새 환경에서 실행합니다. 이미 clone한 디렉터리에는 다시 clone하지 않습니다. 이 디렉터리들은 `.gitignore`로 제외되어 원격에 올라가지 않습니다.

```bash
git clone https://github.com/hpatches/hpatches-dataset.git third_party/hpatches-dataset
git clone https://github.com/nie-lang/UnsupervisedDeepImageStitching.git third_party/udis-d
git clone https://github.com/nie-lang/UDIS2.git third_party/udis2

# 본 프로젝트에서 확인한 참조 버전으로 고정
git -C third_party/hpatches-dataset checkout --detach fd79bca4dc755c9f623a5f129f3452fc663ee305
git -C third_party/udis-d checkout --detach 11ce1eb0c25e0e888533fb82ba16363aae375d05
git -C third_party/udis2 checkout --detach b4158950ab1411268c67a48169ba732a19d399d0
```

이 저장소들은 데이터 배포 안내와 평가 방법 참고용입니다. clone만으로 실제 데이터가 다운로드되지는 않습니다. 외부 저장소의 `requirements.txt`를 설치하거나 TensorFlow·PyTorch 모델을 실행할 필요는 없습니다. 정합 코드는 이 저장소들을 import하지 않습니다.

## 벤치마크 데이터 다운로드·검증·압축 해제

실제 이미지는 다음 위치에 준비합니다.

```text
data/benchmarks/                       # 전체 Git 제외
├── hpatches-sequences-release/
│   ├── i_ajuntament/
│   │   ├── 1.ppm ... 6.ppm
│   │   └── H_1_2 ... H_1_6
│   └── ...                           # 총 116개 시퀀스
└── testing/
    ├── input1/*.jpg
    └── input2/*.jpg
```

아래 명령은 기록된 배포본을 내려받고 SHA-256을 검사한 후 압축을 풉니다. HPatches URL은 기록된 미러이며 공식 안내는 [HPatches](https://github.com/hpatches/hpatches-dataset), UDIS-D 안내는 [공식 저장소](https://github.com/nie-lang/UnsupervisedDeepImageStitching)에 있습니다. URL과 해시는 [benchmark_sources.json](benchmark_sources.json)에도 보존합니다.

```bash
mkdir -p data/benchmarks

curl -fL --retry 3 \
  'https://huggingface.co/datasets/vbalnt/hpatches/resolve/main/hpatches-sequences-release.zip?download=true' \
  -o data/benchmarks/hpatches-sequences-release.zip

curl -fL --retry 3 \
  'https://drive.usercontent.google.com/download?id=1unnBdPg9Vi12-1xXoUdzMub_XUq7yZz0&export=download&confirm=t' \
  -o data/benchmarks/udis_testing.zip

# 해시 검사 성공 후에만 압축 해제
python - <<'PY'
import hashlib, json, pathlib, stat, zipfile
base = pathlib.Path('data/benchmarks').resolve()
metadata = json.loads(pathlib.Path('data/benchmark_sources.json').read_text())
for name, expected_root in [('hpatches-sequences-release.zip', 'hpatches-sequences-release'),
                            ('udis_testing.zip', 'testing')]:
    path = base / name
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != metadata['downloads'][name]['sha256']:
        raise SystemExit('SHA-256 mismatch: ' + name)
    with zipfile.ZipFile(path) as archive:
        for item in archive.infolist():
            relative = pathlib.PurePosixPath(item.filename)
            if (relative.is_absolute() or '..' in relative.parts or '\\' in item.filename
                    or ':' in item.filename or not relative.parts
                    or relative.parts[0] != expected_root
                    or stat.S_ISLNK(item.external_attr >> 16)):
                raise SystemExit('Unexpected archive path: ' + item.filename)
        archive.extractall(base)
    print('Verified and extracted:', name)
PY

# 검증 후 ZIP은 삭제하고 압축 해제 데이터만 유지
rm data/benchmarks/hpatches-sequences-release.zip data/benchmarks/udis_testing.zip
```

Google Drive가 HTML 확인 화면을 내려주면 해시 검사가 실패합니다. 이 경우 공식 배포 안내에서 시험 ZIP을 내려받아 같은 경로에 둔 뒤 다시 검사하세요. 해시가 다른 배포본을 기존 결과와 같은 데이터라고 간주하지 않습니다. 기록된 UDIS-D 배포본에는 `input1/000001.jpg`가 없어 완전한 영상 쌍은 1,105개이며, 이를 임의로 채우지 않습니다.
