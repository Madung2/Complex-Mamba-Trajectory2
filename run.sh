#!/bin/bash
# ==========================================================
# Mamba-3 실험 실행 스크립트 (RTX 6000)
# Selection + Complex Rotation
# ==========================================================
set -e

echo "=========================================="
echo " Mamba-3 Selective Complex SSM 실험"
echo " RTX 6000 최적화 (epochs=500, patience=100)"
echo "=========================================="

# 디렉토리
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# 데이터 확인
DATA_FILE="../mamba_server_project/data/sdd_processed.npz"
if [ ! -f "$DATA_FILE" ]; then
    echo "[ERROR] 데이터 파일 없음: $DATA_FILE"
    echo "먼저 mamba_server_project/preprocess.py 실행 필요:"
    echo "  cd ../mamba_server_project && python preprocess.py"
    exit 1
fi
echo "[OK] 데이터 확인: $DATA_FILE"

# GPU 확인
python3 -c "
import torch
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    mem = getattr(props, 'total_memory', None) or getattr(props, 'total_mem', 0)
    print(f'GPU: {props.name} ({mem/1e9:.1f}GB)')
else:
    print('WARNING: No GPU detected!')
"

# 의존성 확인
echo ""
echo "의존성 확인..."
python3 -c "
import torch, numpy, scipy, sklearn, matplotlib
print(f'  PyTorch: {torch.__version__}')
print(f'  NumPy: {numpy.__version__}')
try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    print('  mamba_ssm: CUDA kernel 사용 가능')
except ImportError:
    print('  mamba_ssm: CUDA kernel 없음 → reference 구현 사용')
try:
    from einops import rearrange
    print('  einops: OK')
except ImportError:
    print('  einops: 설치 필요 → pip install einops')
    exit(1)
"

# Step 1: 학습
echo ""
echo "=========================================="
echo " Step 1: 학습 시작"
echo "=========================================="
python3 train.py 2>&1 | tee logs/train_log.txt

# Step 2: 분석
echo ""
echo "=========================================="
echo " Step 2: φ_t 분석"
echo "=========================================="
python3 analyze.py 2>&1 | tee logs/analyze_log.txt

echo ""
echo "=========================================="
echo " 완료!"
echo " 체크포인트: checkpoints/"
echo " 로그: logs/"
echo " 결과: results/"
echo "=========================================="
