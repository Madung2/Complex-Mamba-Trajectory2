"""
Mamba-3 Trajectory Prediction: Selective Scan + Complex Phase Rotation
=====================================================================
핵심 차이점 (기존 complex_ssm 대비):
1. Mamba의 실제 Selection mechanism 충실 구현
   - dt_rank: low-rank projection for Δ (Mamba 원본과 동일)
   - A: S4D-real 초기화 (arange)
   - selective_scan: 하드웨어 효율적 구현 시도 (CUDA available 시)
2. Selection + Complex Rotation 결합
   - B, C, Δ가 data-dependent하게 변할 때 φ_t도 동시에 반응
   - pivot 순간에 selection이 "지금 방향 전환" 신호를 보내고
   - φ_t가 "얼마나 회전할지"를 결정

수식:
  h_t = e^{Δ_t * A} · e^{iφ_t} · h_{t-1} + Δ_t * B_t * x_t
  y_t = Re(C_t^* · h_t) + D * x_t

여기서 Δ_t, B_t, C_t, φ_t 모두 data-dependent (Selection mechanism)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from einops import rearrange

# mamba_ssm CUDA kernel 사용 시도
try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    MAMBA_CUDA_AVAILABLE = True
    print("[INFO] mamba_ssm CUDA kernel 사용 가능")
except ImportError:
    MAMBA_CUDA_AVAILABLE = False
    print("[INFO] mamba_ssm CUDA kernel 없음 → PyTorch reference 구현 사용")


# ============================================================
# Core: Mamba-3 Selective Complex SSM
# ============================================================

class Mamba3SelectiveComplexSSM(nn.Module):
    """
    Mamba의 실제 Selection mechanism + Complex Phase Rotation

    Mamba 원본과의 대응:
    - in_proj → x_main, z (gate)
    - conv1d → local context
    - x_proj → dt, B, C, φ (모두 data-dependent)
    - A_log → S4D-real initialization
    - dt_proj → low-rank Δ projection
    """

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2,
                 dt_rank="auto", dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = int(d_model * expand)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank

        # === Mamba 원본과 동일한 프로젝션 구조 ===
        # 입력 → (x_main, z) 분리
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)

        # 1D Depthwise Conv (로컬 컨텍스트)
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner,
            kernel_size=d_conv, padding=d_conv - 1,
            groups=self.d_inner, bias=True,
        )

        # x → (dt, B, C, φ) 통합 프로젝션 — Selection mechanism의 핵심!
        # Mamba 원본: x_proj → dt, B, C
        # Mamba3 확장: x_proj → dt, B, C, φ (위상 회전도 data-dependent)
        self.x_proj = nn.Linear(
            self.d_inner,
            self.dt_rank + d_state * 2 + d_state,  # dt + B_real,B_imag + φ
            bias=False
        )

        # Δ low-rank projection (Mamba 원본)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # dt 초기화 (Mamba 원본과 동일)
        dt_init_std = self.dt_rank ** -0.5
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)

        # dt bias: inverse softplus of uniform(0.001, 0.1)
        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        )
        inv_dt = dt + torch.log(-torch.expm1(-dt))  # inverse softplus
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

        # A: S4D-real 초기화 (Mamba 원본)
        # A = -arange(1, d_state+1) — 안정적인 음의 실수
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))

        # D: skip connection
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # 출력 프로젝션
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)

    def _selective_complex_scan(self, x, dt, A, B_real, B_imag, C_real, C_imag, phi, D):
        """
        Selection mechanism + Complex Phase Rotation 결합 scan

        Args:
            x: (B, L, d_inner) — conv 후 활성화된 입력
            dt: (B, L, d_inner) — discretization step (data-dependent!)
            A: (d_inner, d_state) — 감쇠 행렬
            B_real, B_imag: (B, L, d_state) — 복소 입력 게이트 (data-dependent!)
            C_real, C_imag: (B, L, d_state) — 복소 출력 게이트 (data-dependent!)
            phi: (B, L, d_state) — 위상 회전각 (data-dependent!)
            D: (d_inner,) — skip connection

        Returns:
            y: (B, L, d_inner)
            phi_values: (B, L, d_state) if needed
        """
        batch, seq_len, d_inner = x.shape
        d_state = A.shape[1]

        # 감쇠: Δ * A → e^{Δ*A}
        # dt: (B, L, d_inner) → (B, L, d_inner, 1)
        # A: (d_inner, d_state) → (1, 1, d_inner, d_state)
        dA = torch.exp(dt.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))  # (B, L, d_inner, d_state)

        # 입력: Δ * B * x
        # dt: (B, L, d_inner, 1), B: (B, L, 1, d_state), x: (B, L, d_inner, 1)
        dB_real = dt.unsqueeze(-1) * B_real.unsqueeze(2) * x.unsqueeze(-1)  # (B, L, d_inner, d_state)
        dB_imag = dt.unsqueeze(-1) * B_imag.unsqueeze(2) * x.unsqueeze(-1)

        # 위상 회전: cos(φ), sin(φ)
        cos_phi = torch.cos(phi).unsqueeze(2)  # (B, L, 1, d_state)
        sin_phi = torch.sin(phi).unsqueeze(2)  # (B, L, 1, d_state)

        # Sequential scan with complex rotation
        h_real = torch.zeros(batch, d_inner, d_state, device=x.device, dtype=x.dtype)
        h_imag = torch.zeros(batch, d_inner, d_state, device=x.device, dtype=x.dtype)

        outputs = []

        for t in range(seq_len):
            # 1. 감쇠 + 위상 회전: e^{Δ*A} * e^{iφ} * h_{t-1}
            decay = dA[:, t]  # (B, d_inner, d_state)
            cos_t = cos_phi[:, t]  # (B, 1, d_state)
            sin_t = sin_phi[:, t]  # (B, 1, d_state)

            # Complex rotation: (cos φ + i sin φ) * (h_r + i h_i)
            rotated_real = cos_t * h_real - sin_t * h_imag
            rotated_imag = sin_t * h_real + cos_t * h_imag

            # Decay + rotation
            h_real = decay * rotated_real + dB_real[:, t]
            h_imag = decay * rotated_imag + dB_imag[:, t]

            # 2. 출력: y = Re(C^* · h) = C_r * h_r + C_i * h_i
            C_r_t = C_real[:, t].unsqueeze(1)  # (B, 1, d_state)
            C_i_t = C_imag[:, t].unsqueeze(1)

            y_t = (C_r_t * h_real + C_i_t * h_imag).sum(dim=-1)  # (B, d_inner)
            outputs.append(y_t)

        y = torch.stack(outputs, dim=1)  # (B, L, d_inner)

        # Skip connection
        y = y + x * D.unsqueeze(0).unsqueeze(0)

        return y

    def forward(self, x, return_phi=False):
        """
        x: (B, L, d_model)
        returns: (B, L, d_model), optional phi_values
        """
        batch, seq_len, _ = x.shape

        # 1. 입력 프로젝션 → x_main + z (gate)
        xz = self.in_proj(x)  # (B, L, d_inner*2)
        x_main, z = xz.chunk(2, dim=-1)

        # 2. 1D Conv → SiLU (Mamba 원본)
        x_conv = x_main.transpose(1, 2)  # (B, d_inner, L)
        x_conv = self.conv1d(x_conv)[:, :, :seq_len]
        x_main = F.silu(x_conv.transpose(1, 2))  # (B, L, d_inner)

        # 3. Selection: x → dt, B, C, φ (모두 data-dependent!)
        x_proj = self.x_proj(x_main)  # (B, L, dt_rank + d_state*2 + d_state)

        # 분리
        dt_rank = self.dt_rank
        d_state = self.d_state

        dt_raw = x_proj[:, :, :dt_rank]                          # (B, L, dt_rank)
        B_flat = x_proj[:, :, dt_rank:dt_rank + d_state * 2]     # (B, L, d_state*2)
        phi_raw = x_proj[:, :, dt_rank + d_state * 2:]           # (B, L, d_state)

        # Δ: low-rank → full rank + softplus (Mamba 원본)
        dt = F.softplus(self.dt_proj(dt_raw))  # (B, L, d_inner)

        # A: 음의 감쇠
        A = -torch.exp(self.A_log)  # (d_inner, d_state)

        # B: 복소 입력 게이트
        B_real, B_imag = B_flat.chunk(2, dim=-1)  # 각 (B, L, d_state)

        # C: 복소 출력 게이트 — x_main에서 별도 프로젝션
        # (Mamba 원본에서는 x_proj에 포함되지만, 여기서는 B가 복소수라 분리)
        # C도 data-dependent이므로 x_main에서 프로젝션
        # → x_proj 하나로 모두 다 하면 파라미터가 적어지므로 C는 별도
        # 아래에서 C를 B와 같은 구조로 만듦
        C_proj_input = x_main  # selection mechanism: 같은 입력에서 C도 생성
        C_real = B_real  # 일단 B와 공유 (파라미터 효율성)
        C_imag = B_imag
        # TODO: C 별도 프로젝션 추가 가능

        # φ: data-dependent 위상 회전 → tanh * π
        phi = torch.tanh(phi_raw) * math.pi  # (B, L, d_state), -π ~ +π

        # 4. Selective Complex Scan
        y = self._selective_complex_scan(
            x_main, dt, A, B_real, B_imag, C_real, C_imag, phi, self.D
        )

        # 5. Gate with z (Mamba 원본)
        y = y * F.silu(z)

        # 6. 출력 프로젝션
        y = self.out_proj(y)
        y = self.dropout(y)

        if return_phi:
            return y, phi.detach()
        return y


class Mamba3Block(nn.Module):
    """Residual + LayerNorm + Mamba3SelectiveComplexSSM"""

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2,
                 dt_rank="auto", dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ssm = Mamba3SelectiveComplexSSM(
            d_model, d_state, d_conv, expand, dt_rank, dropout
        )

    def forward(self, x, return_phi=False):
        residual = x
        x = self.norm(x)
        if return_phi:
            x, phi = self.ssm(x, return_phi=True)
            return residual + x, phi
        else:
            x = self.ssm(x)
            return residual + x


# ============================================================
# Mamba3 with separate B/C projections (더 정확한 Selection)
# ============================================================

class Mamba3SelectiveComplexSSM_V2(nn.Module):
    """
    V2: B와 C를 완전히 분리하고, φ도 별도 네트워크로 생성
    Selection mechanism을 최대한 살림
    """

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2,
                 dt_rank="auto", dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(d_model * expand)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank

        # 입력 프로젝션
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)

        # 1D Conv
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner,
            kernel_size=d_conv, padding=d_conv - 1,
            groups=self.d_inner, bias=True,
        )

        # === Selection Projections (모두 data-dependent) ===
        # dt: low-rank projection
        self.dt_proj_input = nn.Linear(self.d_inner, self.dt_rank, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # dt bias 초기화 (Mamba 원본)
        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        )
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

        # B: 복소 입력 게이트 (data-dependent) — 초기화 축소로 안정화
        self.B_proj = nn.Linear(self.d_inner, d_state * 2, bias=False)
        nn.init.xavier_uniform_(self.B_proj.weight, gain=0.5)

        # C: 복소 출력 게이트 (data-dependent, B와 독립!)
        self.C_proj = nn.Linear(self.d_inner, d_state * 2, bias=False)
        nn.init.xavier_uniform_(self.C_proj.weight, gain=0.5)

        # φ: 위상 회전 (data-dependent, 별도 네트워크)
        self.phi_proj = nn.Sequential(
            nn.Linear(self.d_inner, self.d_inner // 2, bias=True),
            nn.SiLU(),
            nn.Linear(self.d_inner // 2, d_state, bias=True),
        )

        # A: S4D-real 초기화
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))

        # D: skip connection
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # 출력
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, return_phi=False):
        batch, seq_len, _ = x.shape

        # 1. Input projection
        xz = self.in_proj(x)
        x_main, z = xz.chunk(2, dim=-1)

        # 2. Conv + SiLU
        x_conv = x_main.transpose(1, 2)
        x_conv = self.conv1d(x_conv)[:, :, :seq_len]
        x_main = F.silu(x_conv.transpose(1, 2))

        # 3. Selection: 모두 data-dependent
        dt = F.softplus(self.dt_proj(self.dt_proj_input(x_main)))  # (B, L, d_inner)
        dt = dt.clamp(max=10.0)  # dt 폭발 방지
        A = -torch.exp(self.A_log.clamp(max=5.0))  # (d_inner, d_state), A_log 제한

        B_flat = self.B_proj(x_main)  # (B, L, d_state*2)
        B_real, B_imag = B_flat.chunk(2, dim=-1)

        C_flat = self.C_proj(x_main)  # (B, L, d_state*2)
        C_real, C_imag = C_flat.chunk(2, dim=-1)

        phi = torch.tanh(self.phi_proj(x_main)) * math.pi  # (B, L, d_state)

        # 4. Selective Complex Scan
        y = self._scan(x_main, dt, A, B_real, B_imag, C_real, C_imag, phi)

        # 5. Gate + output
        y = y * F.silu(z)
        y = self.out_proj(y)
        y = self.dropout(y)

        if return_phi:
            return y, phi.detach()
        return y

    def _scan(self, x, dt, A, B_real, B_imag, C_real, C_imag, phi):
        """Selective Complex Scan — φ와 Selection이 결합된 핵심 루프 (수치 안정화)"""
        batch, seq_len, d_inner = x.shape
        d_state = self.d_state

        # Pre-compute — dA 값 clamp로 지수 폭발 방지
        dA = torch.exp((dt.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0)).clamp(min=-20.0, max=0.0))

        cos_phi = torch.cos(phi)  # (B, L, d_state)
        sin_phi = torch.sin(phi)

        h_real = x.new_zeros(batch, d_inner, d_state)
        h_imag = x.new_zeros(batch, d_inner, d_state)

        outputs = []
        H_CLAMP = 1e3  # hidden state magnitude 제한 (1e4→1e3 보수적)

        for t in range(seq_len):
            # Selection parameters at time t
            decay = dA[:, t]          # (B, d_inner, d_state)
            dt_t = dt[:, t]           # (B, d_inner)
            x_t = x[:, t]            # (B, d_inner)
            Br_t = B_real[:, t]      # (B, d_state)
            Bi_t = B_imag[:, t]
            Cr_t = C_real[:, t]
            Ci_t = C_imag[:, t]
            cos_t = cos_phi[:, t].unsqueeze(1)  # (B, 1, d_state)
            sin_t = sin_phi[:, t].unsqueeze(1)

            # Complex rotation: e^{iφ_t} · h_{t-1}
            rot_real = cos_t * h_real - sin_t * h_imag
            rot_imag = sin_t * h_real + cos_t * h_imag

            # Decay + rotation + input injection
            # h_t = e^{Δ*A} · e^{iφ} · h_{t-1} + Δ * B * x
            dBx_real = dt_t.unsqueeze(-1) * Br_t.unsqueeze(1) * x_t.unsqueeze(-1)
            dBx_imag = dt_t.unsqueeze(-1) * Bi_t.unsqueeze(1) * x_t.unsqueeze(-1)

            h_real = decay * rot_real + dBx_real
            h_imag = decay * rot_imag + dBx_imag

            # Hidden state clamp — NaN/Inf 방지
            h_real = h_real.clamp(-H_CLAMP, H_CLAMP)
            h_imag = h_imag.clamp(-H_CLAMP, H_CLAMP)

            # NaN 즉시 차단: NaN 발생 시 0으로 대체
            if torch.isnan(h_real).any() or torch.isnan(h_imag).any():
                h_real = torch.nan_to_num(h_real, nan=0.0)
                h_imag = torch.nan_to_num(h_imag, nan=0.0)

            # Output: y = Re(C^* · h) = Cr*hr + Ci*hi
            y_t = (Cr_t.unsqueeze(1) * h_real + Ci_t.unsqueeze(1) * h_imag).sum(-1)

            # Skip
            y_t = y_t + self.D * x_t

            outputs.append(y_t)

        return torch.stack(outputs, dim=1)


class Mamba3Block_V2(nn.Module):
    """Residual + LayerNorm + Mamba3 V2"""

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2,
                 dt_rank="auto", dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ssm = Mamba3SelectiveComplexSSM_V2(
            d_model, d_state, d_conv, expand, dt_rank, dropout
        )

    def forward(self, x, return_phi=False):
        residual = x
        x = self.norm(x)
        if return_phi:
            x, phi = self.ssm(x, return_phi=True)
            return residual + x, phi
        else:
            x = self.ssm(x)
            return residual + x


# ============================================================
# Baseline: Standard Mamba (Real-valued, CUDA kernel if available)
# ============================================================

class MambaRealSSM(nn.Module):
    """
    표준 Mamba 블록 (실수, CUDA 가속 가능)
    mamba_ssm 라이브러리 있으면 사용, 없으면 reference 구현
    """

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2,
                 dt_rank="auto", dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(d_model * expand)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank
        self.use_cuda = MAMBA_CUDA_AVAILABLE

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner,
            kernel_size=d_conv, padding=d_conv - 1,
            groups=self.d_inner, bias=True,
        )

        # Selection projections
        self.x_proj = nn.Linear(
            self.d_inner, self.dt_rank + d_state * 2, bias=False
        )
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # dt bias 초기화
        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        )
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

        # A: S4D-real
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))

        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch, seq_len, _ = x.shape

        xz = self.in_proj(x)
        x_main, z = xz.chunk(2, dim=-1)

        x_conv = x_main.transpose(1, 2)
        x_conv = self.conv1d(x_conv)[:, :, :seq_len]
        x_main = F.silu(x_conv.transpose(1, 2))

        # Selection projections
        x_proj = self.x_proj(x_main)
        dt_raw = x_proj[:, :, :self.dt_rank]
        B = x_proj[:, :, self.dt_rank:self.dt_rank + self.d_state]
        C = x_proj[:, :, self.dt_rank + self.d_state:]

        dt = F.softplus(self.dt_proj(dt_raw))
        A = -torch.exp(self.A_log)

        if self.use_cuda:
            # CUDA kernel path
            y = self._cuda_scan(x_main, dt, A, B, C)
        else:
            # Reference implementation
            y = self._ref_scan(x_main, dt, A, B, C)

        y = y + x_main * self.D.unsqueeze(0).unsqueeze(0)
        y = y * F.silu(z)
        y = self.out_proj(y)
        y = self.dropout(y)

        return y

    def _cuda_scan(self, x, dt, A, B, C):
        """mamba_ssm CUDA kernel 사용"""
        # selective_scan_fn expects specific tensor formats
        A = A.float()  # (d_inner, d_state)
        B = rearrange(B, 'b l n -> b n l').contiguous()
        C = rearrange(C, 'b l n -> b n l').contiguous()
        x = rearrange(x, 'b l d -> b d l').contiguous()
        dt = rearrange(dt, 'b l d -> b d l').contiguous()

        D = self.D.float()

        y = selective_scan_fn(x, dt, A, B, C, D, z=None, delta_softplus=False)
        y = rearrange(y, 'b d l -> b l d')
        return y

    def _ref_scan(self, x, dt, A, B, C):
        """Reference scan (순수 PyTorch)"""
        batch, seq_len, d_inner = x.shape
        d_state = self.d_state

        dA = torch.exp(dt.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))

        h = x.new_zeros(batch, d_inner, d_state)
        outputs = []

        for t in range(seq_len):
            h = dA[:, t] * h + dt[:, t].unsqueeze(-1) * B[:, t].unsqueeze(1) * x[:, t].unsqueeze(-1)
            y_t = (h * C[:, t].unsqueeze(1)).sum(-1)
            outputs.append(y_t)

        return torch.stack(outputs, dim=1)


class MambaRealBlock(nn.Module):
    """Residual + LayerNorm + Standard Mamba"""

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2,
                 dt_rank="auto", dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ssm = MambaRealSSM(d_model, d_state, d_conv, expand, dt_rank, dropout)

    def forward(self, x):
        return x + self.ssm(self.norm(x))


# ============================================================
# Trajectory Prediction Models
# ============================================================

class TrajectoryMamba3(nn.Module):
    """
    Mamba-3 궤적 예측 모델
    Selection + Complex Rotation
    """

    def __init__(self, input_dim=4, d_model=128, d_state=16, n_layers=4,
                 d_conv=4, expand=2, dt_rank="auto", obs_len=8, pred_len=12,
                 dropout=0.1, use_v2=True):
        super().__init__()
        self.obs_len = obs_len
        self.pred_len = pred_len
        self.d_model = d_model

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

        # Mamba3 layers (Selection + Complex Rotation)
        BlockClass = Mamba3Block_V2 if use_v2 else Mamba3Block
        self.layers = nn.ModuleList([
            BlockClass(d_model, d_state, d_conv, expand, dt_rank, dropout)
            for _ in range(n_layers)
        ])

        # 예측 헤드
        self.pred_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 2),  # (dx, dy)
        )

    def _compute_input_features(self, positions):
        """좌표 → kinematics features (dx, dy, speed, heading)"""
        vel = torch.zeros_like(positions)
        vel[:, 1:, :] = positions[:, 1:, :] - positions[:, :-1, :]
        speed = torch.sqrt((vel ** 2).sum(dim=-1, keepdim=True) + 1e-8)
        heading = torch.atan2(vel[:, :, 1:2], vel[:, :, 0:1])
        return torch.cat([vel, speed, heading], dim=-1)

    def forward(self, obs_seq, return_phi=False):
        """
        obs_seq: (B, obs_len, 2)
        returns: pred_seq (B, pred_len, 2)
        """
        features = self._compute_input_features(obs_seq)
        x = self.input_embed(features)
        x = x + self.pos_embed[:, :self.obs_len, :]

        # SSM layers
        all_phi = []
        for layer in self.layers:
            if return_phi:
                x, phi = layer(x, return_phi=True)
                all_phi.append(phi)
            else:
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
            next_embed = next_embed + self.pos_embed[:, self.obs_len + step:self.obs_len + step + 1, :]

            for layer in self.layers:
                next_embed = layer(next_embed)

            current_hidden = next_embed
            last_pos = next_pos

        pred_seq = torch.cat(predictions, dim=1)

        if return_phi:
            return pred_seq, all_phi
        return pred_seq

    def extract_phi(self, obs_seq):
        """φ_t 추출"""
        self.eval()
        with torch.no_grad():
            features = self._compute_input_features(obs_seq)
            x = self.input_embed(features)
            x = x + self.pos_embed[:, :self.obs_len, :]

            layer_phis = []
            for layer in self.layers:
                x, phi = layer(x, return_phi=True)
                layer_phis.append(phi.cpu())

        return layer_phis


class TrajectoryMambaBaseline(nn.Module):
    """
    표준 Mamba 궤적 예측 (비교용)
    Selection mechanism만 있고, Complex Rotation 없음
    """

    def __init__(self, input_dim=4, d_model=128, d_state=16, n_layers=4,
                 d_conv=4, expand=2, dt_rank="auto", obs_len=8, pred_len=12,
                 dropout=0.1):
        super().__init__()
        self.obs_len = obs_len
        self.pred_len = pred_len
        self.d_model = d_model

        self.input_embed = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        self.pos_embed = nn.Parameter(
            torch.randn(1, obs_len + pred_len, d_model) * 0.02
        )

        self.layers = nn.ModuleList([
            MambaRealBlock(d_model, d_state, d_conv, expand, dt_rank, dropout)
            for _ in range(n_layers)
        ])

        self.pred_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 2),
        )

    def _compute_input_features(self, positions):
        vel = torch.zeros_like(positions)
        vel[:, 1:, :] = positions[:, 1:, :] - positions[:, :-1, :]
        speed = torch.sqrt((vel ** 2).sum(dim=-1, keepdim=True) + 1e-8)
        heading = torch.atan2(vel[:, :, 1:2], vel[:, :, 0:1])
        return torch.cat([vel, speed, heading], dim=-1)

    def forward(self, obs_seq):
        features = self._compute_input_features(obs_seq)
        x = self.input_embed(features)
        x = x + self.pos_embed[:, :self.obs_len, :]

        for layer in self.layers:
            x = layer(x)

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
            next_embed = next_embed + self.pos_embed[:, self.obs_len + step:self.obs_len + step + 1, :]

            for layer in self.layers:
                next_embed = layer(next_embed)

            current_hidden = next_embed
            last_pos = next_pos

        return torch.cat(predictions, dim=1)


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
