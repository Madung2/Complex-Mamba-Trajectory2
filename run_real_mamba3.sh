#!/bin/bash
# ==========================================================
# 실제 mamba_ssm.Mamba3 실험
# ==========================================================
set -e

echo "=========================================="
echo " 실제 Mamba-3 (mamba_ssm) 궤적 예측 실험"
echo "=========================================="

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# 데이터 확인
DATA_FILE="../mamba_server_project/data/sdd_processed.npz"
if [ ! -f "$DATA_FILE" ]; then
    echo "[ERROR] 데이터 없음: $DATA_FILE"
    exit 1
fi

# mamba_ssm 설치 확인
echo ""
echo "mamba_ssm 확인..."
python3 -c "
from mamba_ssm import Mamba3
print('  Mamba3: OK')
import torch
print(f'  PyTorch: {torch.__version__}')
print(f'  CUDA: {torch.cuda.get_device_name(0)}')
print(f'  BFloat16: {torch.cuda.is_bf16_supported()}')
" || {
    echo ""
    echo "[ERROR] mamba_ssm.Mamba3 없음!"
    echo "설치:"
    echo "  MAMBA_FORCE_BUILD=TRUE pip install --no-cache-dir --force-reinstall \\"
    echo "    git+https://github.com/state-spaces/mamba.git --no-build-isolation"
    exit 1
}

# 학습
echo ""
echo "=========================================="
echo " 학습 시작"
echo "=========================================="
python3 train_real_mamba3.py 2>&1 | tee logs/train_real_mamba3_log.txt

echo ""
echo "=========================================="
echo " 완료!"
echo "=========================================="
