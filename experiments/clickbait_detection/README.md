# 낚시성 기사 탐지 (Clickbait Detection) 실험

## 개요
A.X-4.0-Light 모델을 사용하여 낚시성 기사를 탐지하는 실험입니다.

## 데이터셋
- **출처**: AIHub 낚시성 기사 탐지 데이터 (Dataset Key: 71338)
- **구성**:
  - Clickbait (낚시성): 자동수집(Auto) / 직접수집(Direct)
  - NonClickbait (비낚시성): 자동수집(Auto)
- **카테고리**: 경제(EC), 연예(ET), 정치(GB), IT/과학(IS), 라이프(LC), 사회(PO), 스포츠(SO)

## 사용 방법

### 1. 데이터 다운로드
AIHub API 키가 필요합니다.

```bash
# API 키 설정
export AIHUB_APIKEY='your_api_key_here'

# 데이터 다운로드
cd /data1/home/wngjs9155/workspace/TRAITHON2025/experiments/clickbait_detection
chmod +x download_data.sh
./download_data.sh
```

### 2. 평가 실행

```bash
# 기본 실행 (제목만 사용)
python evaluate_clickbait.py --sample_size 100

# 제목 + 본문 내용 사용
python evaluate_clickbait.py --sample_size 100 --use_content

# 전체 데이터 사용
python evaluate_clickbait.py
```

### 3. 옵션 설명

| 옵션 | 설명 | 기본값 |
|------|------|--------|
| `--data_dir` | 데이터 디렉토리 경로 | `../../data/clickbait` |
| `--output_dir` | 결과 저장 디렉토리 | 현재 디렉토리 |
| `--model_name` | 사용할 모델 | `skt/A.X-4.0-Light` |
| `--sample_size` | 샘플 크기 (균형 샘플링) | None (전체) |
| `--use_content` | 기사 본문도 사용 | False |
| `--seed` | 랜덤 시드 | 42 |

## 평가 지표
- **Accuracy**: 전체 정확도
- **Precision**: 정밀도 (낚시성으로 예측한 것 중 실제 낚시성)
- **Recall**: 재현율 (실제 낚시성 중 낚시성으로 예측)
- **F1 Score**: 정밀도와 재현율의 조화평균
- **ROC-AUC**: ROC 곡선 아래 면적
- **Confidence**: 모델 예측 확신도
- **Perplexity**: 텍스트 당혹도

## 결과 파일
- `results_clickbait_YYYYMMDD_HHMMSS.csv`: 개별 예측 결과
- `metrics_clickbait_YYYYMMDD_HHMMSS.json`: 전체 성능 지표

## 파일 구조
```
clickbait_detection/
├── README.md                    # 본 문서
├── download_data.sh             # 데이터 다운로드 스크립트
├── evaluate_clickbait.py        # 평가 스크립트
└── results_*.csv                # 결과 파일
```
