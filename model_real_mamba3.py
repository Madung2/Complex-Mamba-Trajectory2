"""
실제 mamba_ssm.Mamba3를 사용하는 궤적 예측 모델
================================================
기존 커스텀 구현과의 비교를 위해 동일한 데이터 파이프라인 사용

핵심:
- from mamba_ssm import Mamba3 (실제 라이브러리)
- data-dependent RoPE on B/C (논문의 핵심 메커니즘)
- exponential-trapezoidal 3항 재귀
- MIMO 지원

설치 필요:
  MAMBA_FORCE_BUILD=TRUE pip install --no-cache-dir --force-reinstall \
    git+https://github.com/state-spaces/mamba.git --no-build-isolation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# 실제 Mamba3 import
try:
    from mamba_ssm import Mamba3
    MAMBA3_AVAILABLE = True
    print("[INFO] mamba_ssm.Mamba3 import 성공!")
except ImportError:
    MAMBA3_AVAILABLE = False
    print("[ERROR] mamba_ssm.Mamba3 import 실패!")
    print("  설치: MAMBA_FORCE_BUILD=TRUE pip install --no-cache-dir \\")
    print("    --force-reinstall git+https://github.com/state-spaces/mamba.git \\")
    print("    --no-build-isolation")


# ============================================================
# Mamba3 Block with Residual + LayerNorm
# ============================================================

class Mamba3ResBlock(nn.Module):
    """실제 Mamba3 + Residual + LayerNorm"""

    def __init__(self, d_model, d_state=128, headdim=64, ngroups=1,
                 rope_fraction=0.5, is_mimo=False, mimo_rank=4,
                 chunk_size=64, dropout=0.0, dtype=torch.float32):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mamba3 = Mamba3(
            d_model=d_model,
            d_state=d_state,
            headdim=headdim,
            ngroups=ngroups,
            rope_fraction=rope_fraction,
            is_mimo=is_mimo,
            mimo_rank=mimo_rank if is_mimo else 1,
            chunk_size=chunk_size,
            is_outproj_norm=False,
            dropout=dropout,
            dtype=dtype,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        x = self.norm(x)
        # Mamba3는 내부적으로 bfloat16을 기대할 수 있음
        x = self.mamba3(x)
        x = self.dropout(x)
        return residual + x


# ============================================================
# Trajectory Prediction with Real Mamba3
# ============================================================

class TrajectoryRealMamba3(nn.Module):
    """
    실제 mamba_ssm.Mamba3를 사용하는 궤적 예측 모델

    기존 TrajectoryMamba3 (커스텀)과 동일한 구조:
    - 입력: (B, obs_len=8, 2) 좌표
    - 출력: (B, pred_len=12, 2) 예측 좌표
    - kinematics feature 추출
    - autoregressive prediction
    """

    def __init__(self, input_dim=4, d_model=128, d_state=128, n_layers=6,
                 headdim=64, ngroups=1, rope_fraction=0.5,
                 is_mimo=False, mimo_rank=4, chunk_size=64,
                 obs_len=8, pred_len=12, dropout=0.1,
                 dtype=torch.float32):
        super().__init__()

        assert MAMBA3_AVAILABLE, "mamba_ssm.Mamba3를 설치해야 합니다"

        self.obs_len = obs_len
        self.pred_len = pred_len
        self.d_model = d_model
        self.dtype = dtype

        # 입력 임베딩: (dx, dy, speed, heading) → d_model
        self.input_embed = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        # Positional encoding
        self.pos_embed = nn.Parameter(
            torch.randn(1, obs_len + pred_len, d_model) * 0.02
        )

        # 실제 Mamba3 layers
        self.layers = nn.ModuleList([
            Mamba3ResBlock(
                d_model=d_model,
                d_state=d_state,
                headdim=headdim,
                ngroups=ngroups,
                rope_fraction=rope_fraction,
                is_mimo=is_mimo,
                mimo_rank=mimo_rank,
                chunk_size=chunk_size,
                dropout=dropout,
                dtype=dtype,
            )
            for _ in range(n_layers)
        ])

        # 예측 헤드
        self.pred_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 2),
        )

    def _compute_input_features(self, positions):
        """좌표 → kinematics (dx, dy, speed, heading)"""
        vel = torch.zeros_like(positions)
        vel[:, 1:, :] = positions[:, 1:, :] - positions[:, :-1, :]
        speed = torch.sqrt((vel ** 2).sum(dim=-1, keepdim=True) + 1e-8)
        heading = torch.atan2(vel[:, :, 1:2], vel[:, :, 0:1])
        return torch.cat([vel, speed, heading], dim=-1)

    def forward(self, obs_seq):
        """
        obs_seq: (B, obs_len, 2)
        returns: pred_seq (B, pred_len, 2)
        """
        features = self._compute_input_features(obs_seq)
        x = self.input_embed(features)
        x = x + self.pos_embed[:, :self.obs_len, :]

        # Mamba3 layers
        for layer in self.layers:
            x = layer(x)

        # Autoregressive prediction
        predictions = []
        last_pos = obs_seq[:, -1:, :]
        current_hidden = x[:, -1:, :]

        for step in range(self.pred_len):
            delta = self.pred_head(current_hidden)
            next_pos = last_pos + delta
            predictions.append(next_pos)

            vel = next_pos - last_pos
            speed = torch.sqrt((vel ** 2).sum(dim=-1, keepdim=True) + 1e-8)
            heading = torch.atan2(vel[:, :, 1:2], vel[:, :, 0:1])
            next_feat = torch.cat([vel, speed, heading], dim=-1)

            next_embed = self.input_embed(next_feat)
            next_embed = next_embed + self.pos_embed[
                :, self.obs_len + step:self.obs_len + step + 1, :
            ]

            for layer in self.layers:
                next_embed = layer(next_embed)

            current_hidden = next_embed
            last_pos = next_pos

        return torch.cat(predictions, dim=1)


# ============================================================
# SISO vs MIMO 비교용
# ============================================================

def create_mamba3_siso(d_model=128, d_state=128, n_layers=6,
                        headdim=64, obs_len=8, pred_len=12,
                        dropout=0.1, dtype=torch.float32):
    """SISO (Single-Input Single-Output) Mamba3"""
    return TrajectoryRealMamba3(
        input_dim=4, d_model=d_model, d_state=d_state,
        n_layers=n_layers, headdim=headdim,
        is_mimo=False, chunk_size=64,
        obs_len=obs_len, pred_len=pred_len,
        dropout=dropout, dtype=dtype,
    )


def create_mamba3_mimo(d_model=128, d_state=128, n_layers=6,
                        headdim=64, mimo_rank=4, obs_len=8, pred_len=12,
                        dropout=0.1, dtype=torch.float32):
    """MIMO (Multi-Input Multi-Output) Mamba3"""
    return TrajectoryRealMamba3(
        input_dim=4, d_model=d_model, d_state=d_state,
        n_layers=n_layers, headdim=headdim,
        is_mimo=True, mimo_rank=mimo_rank,
        chunk_size=max(16, 64 // mimo_rank),
        obs_len=obs_len, pred_len=pred_len,
        dropout=dropout, dtype=dtype,
    )


# ============================================================
# Model Info
# ============================================================

def print_model_info(model, name):
    n_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[{name}]")
    print(f"  Total params: {n_params:,}")
    print(f"  Trainable:    {trainable:,}")
    return n_params
