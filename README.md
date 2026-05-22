# r_peak_detection

연구실에서 ECG(심전도) R-peak 검출 알고리즘을 공부하면서,
기존 대표 방법(Elgendi, Pan-Tompkins)을 직접 구현/비교하고
Kalman Filter 기반 방식도 실험한 프로젝트입니다.

## 프로젝트 목적
- MIT-BIH Arrhythmia DB 기반으로 R-peak 검출 성능 비교
- 고전 알고리즘(Elgendi, Pan-Tompkins) 재현
- Kalman Filter 기반 검출기 설계/튜닝
- 동일 데이터 분할에서 공정하게 평가(Se, PPV, F1, 오차 지표)

## 구현 알고리즘
- Elgendi 계열 검출기
- Pan-Tompkins 계열 검출기
- Kalman Filter 기반 제안 방식 (`kf_proposed`)
- 추가 비교 실험용 변형/비교 모드 포함

## 포트폴리오용 개인 기여 (최다온)
- Elgendi, Pan-Tompkins 구현 및 단계별 디버그/시각화 정리
- Kalman Filter 기반 R-peak 검출 로직 구현 및 파라미터 튜닝
- 공통 평가 파이프라인 구성
  - tolerance 기반 TP/FP/FN 매칭
  - Se(민감도), PPV(정밀도), F1 계산
  - 위치 오차(MAE/RMSE, ms)와 커버리지 지표 산출
- 실험 반복을 위한 grid search 스크립트 구성

## 브랜치 안내 (중요)
- `main`: 프로젝트 스켈레톤/기본 구조
- `test`: 실제 검출기/평가/시각화 구현 브랜치

현재 알고리즘 구현 코드는 `test` 브랜치에 있습니다.

```bash
git checkout test
```

## 폴더 구조
```text
r_peak_detection/
  configs/
    records.py
  scripts/
    download_mitdb.py
  src/
    detectors/
      elgendi.py
      pan_tompkins.py
      kf_proposed.py
      multievent_uncertainty.py
    evaluation/
      rpeak_eval.py
      kf_grid_search.py
      visualize_detector_stages.py
  data/
    raw/mitdb/
    splits/
  results/
```

## 환경 설정
```bash
pip install wfdb numpy scipy matplotlib
```

## 데이터 다운로드
샘플 레코드 다운로드:
```bash
python scripts/download_mitdb.py --subset sample
```

전체 MIT-BIH(48개) 다운로드:
```bash
python scripts/download_mitdb.py --subset all
```

커스텀 레코드:
```bash
python scripts/download_mitdb.py --subset custom --records 100,101,103,105
```

위 스크립트는 동일 비교를 위한 레코드 분할 파일도 생성합니다.
- `data/splits/train_records.txt`
- `data/splits/test_records.txt`

## 평가 실행 예시 (`test` 브랜치)
```bash
python src/evaluation/rpeak_eval.py \
  --data-dir data/raw/mitdb \
  --split-dir data/splits \
  --detectors pan_tompkins_original,elgendi,kf_proposed \
  --tol-ms 50 \
  --shift-calibration \
  --output-csv results/rpeak_eval.csv
```

## Kalman 기반 튜닝 예시 (`test` 브랜치)
```bash
python src/evaluation/kf_grid_search.py \
  --data-dir data/raw/mitdb \
  --split-dir data/splits \
  --objective test_f1 \
  --output-csv results/kf_grid_search.csv \
  --output-best-json results/kf_grid_search_best.json
```

## 단계별 시각화 예시 (`test` 브랜치)
```bash
python src/evaluation/visualize_detector_stages.py \
  --data-dir data/raw/mitdb \
  --record 100 \
  --beat-index 0 \
  --detectors elgendi,pan_tompkins,kf_proposed \
  --out-dir results/stage_viz
```

## 참고
- 본 저장소는 연구실 학습/실험 목적의 구현 기록입니다.
- 논문 수준 재현과 실험 편의를 위한 실무형 스크립트를 함께 정리했습니다.
