#!/bin/bash
# 낚시성 기사 탐지 데이터 다운로드 스크립트
# AIHub API 키가 필요합니다

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="/data1/home/wngjs9155/workspace/TRAITHON2025/data"
AIHUB_SHELL="$DATA_DIR/aihubshell"
DATASET_KEY="71338"

# 다운로드할 파일 (Validation 라벨링 데이터 - 작은 크기로 테스트)
# 낚시성 + 비낚시성 각 카테고리별 1개씩

echo "=========================================="
echo "낚시성 기사 탐지 데이터 다운로드"
echo "=========================================="

# API 키 확인
if [ -z "$AIHUB_APIKEY" ]; then
    echo "ERROR: AIHUB_APIKEY 환경변수를 설정해주세요."
    echo ""
    echo "설정 방법:"
    echo "  export AIHUB_APIKEY='your_api_key_here'"
    echo ""
    echo "API 키 발급: https://aihub.or.kr (회원가입 후 마이페이지에서 발급)"
    exit 1
fi

# 다운로드 디렉토리 생성
DOWNLOAD_DIR="$DATA_DIR/clickbait"
mkdir -p "$DOWNLOAD_DIR"
cd "$DOWNLOAD_DIR"

echo "다운로드 디렉토리: $DOWNLOAD_DIR"
echo ""

# 다운로드할 파일 키 목록 (Validation 라벨링 데이터 - 작은 크기)
# VL = Validation Labeling
declare -A FILE_KEYS=(
    # 낚시성 - 자동수집 (각 카테고리)
    ["VL_Clickbait_Auto_EC"]="488270"
    ["VL_Clickbait_Auto_ET"]="488271"
    ["VL_Clickbait_Auto_GB"]="488272"
    ["VL_Clickbait_Auto_IS"]="488273"
    ["VL_Clickbait_Auto_PO"]="488275"
    ["VL_Clickbait_Auto_SO"]="488276"
    # 비낚시성 - 자동수집 (각 카테고리)
    ["VL_NonClickbait_Auto_EC"]="488284"
    ["VL_NonClickbait_Auto_ET"]="488285"
    ["VL_NonClickbait_Auto_GB"]="488286"
    ["VL_NonClickbait_Auto_IS"]="488287"
    ["VL_NonClickbait_Auto_PO"]="488289"
    ["VL_NonClickbait_Auto_SO"]="488290"
)

echo "다운로드할 파일 수: ${#FILE_KEYS[@]}"
echo ""

# 파일 다운로드
for name in "${!FILE_KEYS[@]}"; do
    filekey="${FILE_KEYS[$name]}"
    echo "----------------------------------------"
    echo "다운로드 중: $name (filekey: $filekey)"
    
    $AIHUB_SHELL -aihubapikey "$AIHUB_APIKEY" -mode d -datasetkey "$DATASET_KEY" -filekey "$filekey"
    
    echo "완료: $name"
    echo ""
done

echo "=========================================="
echo "다운로드 완료!"
echo "=========================================="

# 다운로드된 파일 확인
echo ""
echo "다운로드된 파일 목록:"
find "$DOWNLOAD_DIR" -type f -name "*.json" | head -20
echo ""
echo "총 JSON 파일 수: $(find "$DOWNLOAD_DIR" -type f -name "*.json" | wc -l)"
