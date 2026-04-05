"""
복소수 위상(φ_t)이 보행자 궤적에 어떻게 작용하는지 시각화
==========================================================
- 관측 궤적 + 예측 궤적 + GT
- 각 시점에서의 φ_t 크기를 화살표/색상으로 overlay
- pivot(방향전환) 시점에서 φ_t가 어떻게 반응하는지
"""

import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch
import os

from model import TrajectoryMamba3, print_model_info

BASE_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = BASE_DIR.parent / "mamba_server_project" / "data"
CKPT_DIR = BASE_DIR / "checkpoints"
RESULT_DIR = BASE_DIR / "results"
RESULT_DIR.mkdir(exist_ok=True)


def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def load_model_and_data(device):
    ckpt_path = CKPT_DIR / "mamba3_complex_best.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = ckpt['config']

    model = TrajectoryMamba3(
        input_dim=4,
        d_model=config['d_model'],
        d_state=config['d_state'],
        n_layers=config['n_layers'],
        d_conv=config['d_conv'],
        expand=config['expand'],
        dt_rank=config.get('dt_rank', 'auto'),
        obs_len=config['obs_len'],
        pred_len=config['pred_len'],
        dropout=config['dropout'],
        use_v2=True,
    ).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    print(f"모델 로드: epoch {ckpt['epoch']}, ADE {ckpt['val_ade']:.4f}")

    # 데이터
    data = np.load(DATA_DIR / "sdd_processed.npz")
    sequences = data['sequences']
    theta = data['theta']
    pivot_labels = data['pivot_labels']

    N = len(sequences)
    indices = np.random.RandomState(42).permutation(N)
    test_idx = indices[int(0.85 * N):]

    obs_len = config['obs_len']
    obs = torch.FloatTensor(sequences[test_idx, :obs_len, :])
    target = torch.FloatTensor(sequences[test_idx, obs_len:, :])
    th = theta[test_idx, :obs_len]
    piv = pivot_labels[test_idx]

    return model, obs, target, th, piv, config


def extract_phi_and_predict(model, obs, device):
    """φ_t 추출 + 예측"""
    model.eval()
    with torch.no_grad():
        obs_dev = obs.to(device)
        layer_phis = model.extract_phi(obs_dev)
        pred = model(obs_dev, return_phi=False)
    return [p.numpy() for p in layer_phis], pred.cpu().numpy()


def plot_trajectory_with_phase(ax, obs_xy, pred_xy, gt_xy, phi_seq, theta_seq,
                                sample_idx, is_pivot):
    """단일 궤적 + φ_t overlay 그리기"""
    obs_len = len(obs_xy)

    # --- 궤적 ---
    # 관측 궤적 (φ_t 크기로 색상 매핑)
    phi_mean = np.mean(np.abs(phi_seq), axis=-1)  # 시점별 평균 |φ|
    phi_norm = phi_mean / (np.max(phi_mean) + 1e-8)

    # 관측 구간: 색상으로 φ 크기 표현
    points = obs_xy.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    cmap = cm.hot_r
    colors = cmap(phi_norm[:-1])
    lc = LineCollection(segments, colors=colors, linewidths=3, alpha=0.9)
    ax.add_collection(lc)

    # GT 미래 궤적
    full_gt = np.vstack([obs_xy[-1:], gt_xy])
    ax.plot(full_gt[:, 0], full_gt[:, 1], 'b-o', markersize=3,
            linewidth=1.5, alpha=0.6, label='GT future', zorder=2)

    # 예측 궤적
    full_pred = np.vstack([obs_xy[-1:], pred_xy])
    ax.plot(full_pred[:, 0], full_pred[:, 1], 'r--s', markersize=3,
            linewidth=1.5, alpha=0.8, label='Predicted', zorder=3)

    # --- φ_t 화살표: 각 시점에서 위상 방향을 화살표로 ---
    # φ_t의 대표값 (d_state 차원 중 가장 큰 것)
    phi_dominant = phi_seq[:, np.argmax(np.std(phi_seq, axis=0))]
    arrow_scale = 0.15 * np.max(np.ptp(obs_xy, axis=0))  # 궤적 크기에 비례

    for t in range(obs_len):
        x, y = obs_xy[t]
        phi_val = phi_dominant[t]
        # φ 방향으로 화살표
        dx = arrow_scale * np.cos(phi_val) * phi_norm[t]
        dy = arrow_scale * np.sin(phi_val) * phi_norm[t]
        color_intensity = phi_norm[t]
        ax.annotate('', xy=(x + dx, y + dy), xytext=(x, y),
                     arrowprops=dict(arrowstyle='->', color=cmap(color_intensity),
                                      lw=1.5, alpha=0.7))

    # 시작/끝 마커
    ax.plot(obs_xy[0, 0], obs_xy[0, 1], 'g^', markersize=10, zorder=5, label='Start')
    ax.plot(obs_xy[-1, 0], obs_xy[-1, 1], 'ks', markersize=8, zorder=5, label='Obs end')

    # θ_t 변화가 큰 시점 마킹 (pivot moment)
    dtheta = np.abs(np.diff(theta_seq))
    strong_turns = np.where(dtheta > np.radians(20))[0]
    for t in strong_turns:
        ax.plot(obs_xy[t, 0], obs_xy[t, 1], 'mo', markersize=12, alpha=0.4,
                markeredgewidth=2, fillstyle='none', zorder=4)

    title = f'#{sample_idx}'
    if is_pivot:
        title += ' [PIVOT]'
    # ADE 계산
    ade = np.sqrt(((pred_xy - gt_xy) ** 2).sum(axis=-1)).mean()
    title += f' ADE={ade:.2f}'
    ax.set_title(title, fontsize=10, fontweight='bold' if is_pivot else 'normal')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.2)


def plot_phi_timeline(ax, phi_seq, theta_seq, sample_idx):
    """φ_t와 θ_t의 시간 변화를 겹쳐 그리기"""
    T = len(theta_seq)
    t_range = np.arange(T)

    # θ_t
    ax.plot(t_range, np.degrees(theta_seq), 'b-o', markersize=4,
            label='θ_t (heading)', linewidth=2)

    # φ_t: top-3 active dimensions
    phi_std = np.std(phi_seq, axis=0)
    top_dims = np.argsort(phi_std)[-3:][::-1]
    colors_phi = ['#e74c3c', '#e67e22', '#f39c12']

    for i, d in enumerate(top_dims):
        phi_deg = np.degrees(phi_seq[:, d])
        ax.plot(t_range, phi_deg, '--', color=colors_phi[i], markersize=3,
                label=f'φ_t[{d}]', linewidth=1.5, alpha=0.8)

    ax.set_xlabel('Time step', fontsize=9)
    ax.set_ylabel('Angle (degrees)', fontsize=9)
    ax.legend(fontsize=7, loc='upper left')
    ax.grid(True, alpha=0.2)
    ax.set_title(f'φ_t vs θ_t (#{sample_idx})', fontsize=9)


def plot_phase_polar(ax, phi_seq, theta_seq, sample_idx):
    """극좌표에서 φ_t 분포 시각화"""
    # 가장 활성화된 dim의 φ
    phi_std = np.std(phi_seq, axis=0)
    best_dim = np.argmax(phi_std)
    phi_best = phi_seq[:, best_dim]

    T = len(phi_best)
    colors = cm.viridis(np.linspace(0, 1, T))

    # 각 시점의 φ를 극좌표에 표시 (반경 = |Δθ|)
    dtheta = np.abs(np.diff(theta_seq))
    dtheta = np.concatenate([[0], dtheta])

    for t in range(T):
        ax.scatter(phi_best[t], dtheta[t], c=[colors[t]], s=40 + t * 10,
                   alpha=0.7, edgecolors='black', linewidths=0.5, zorder=3)

    # 시간 순서 연결
    ax.plot(phi_best, dtheta, 'k-', alpha=0.3, linewidth=1)

    ax.set_xlabel(f'φ_t[{best_dim}] (rad)', fontsize=9)
    ax.set_ylabel('|Δθ_t| (rad)', fontsize=9)
    ax.set_title(f'Phase vs Turn (#{sample_idx})', fontsize=9)
    ax.grid(True, alpha=0.2)


def main():
    print("=" * 60)
    print("복소수 위상(φ_t) 보행자 궤적 시각화")
    print("=" * 60)

    device = get_device()
    model, obs, target, theta, pivot_labels, config = load_model_and_data(device)

    # φ_t 추출 + 예측
    batch_size = 128
    all_phis = None
    all_preds = []
    for i in range(0, len(obs), batch_size):
        batch_obs = obs[i:i+batch_size]
        phis, preds = extract_phi_and_predict(model, batch_obs, device)
        if all_phis is None:
            all_phis = [[] for _ in range(len(phis))]
        for li, p in enumerate(phis):
            all_phis[li].append(p)
        all_preds.append(preds)

    for li in range(len(all_phis)):
        all_phis[li] = np.concatenate(all_phis[li], axis=0)
    all_preds = np.concatenate(all_preds, axis=0)

    obs_np = obs.numpy()
    target_np = target.numpy()

    pivot_idx = np.where(pivot_labels == 1)[0]
    nonpivot_idx = np.where(pivot_labels == 0)[0]

    print(f"테스트 샘플: {len(obs_np)} (pivot: {len(pivot_idx)}, non-pivot: {len(nonpivot_idx)})")
    print(f"φ_t shape: layer0={all_phis[0].shape}")

    # ============================================================
    # Figure 1: 궤적 + φ_t overlay (3x4 grid)
    # ============================================================
    rng = np.random.RandomState(77)

    # pivot 6개 + non-pivot 6개
    n_pivot_samples = min(6, len(pivot_idx))
    n_nonpivot_samples = min(6, len(nonpivot_idx))
    pivot_samples = rng.choice(pivot_idx, n_pivot_samples, replace=False)
    nonpivot_samples = rng.choice(nonpivot_idx, n_nonpivot_samples, replace=False)
    all_samples = np.concatenate([pivot_samples, nonpivot_samples])

    fig, axes = plt.subplots(3, 4, figsize=(24, 18))
    fig.suptitle('Mamba-3 Complex Phase: How phi_t Acts on Pedestrian Trajectories\n'
                 '(Arrows: phi direction/magnitude, Color: |phi| intensity, Purple circle: sharp turn)',
                 fontsize=14, y=0.98)

    # 첫 번째 레이어의 φ 사용 (입력에 가장 가까운 반응)
    layer_idx = 0
    phi_data = all_phis[layer_idx]

    for i, idx in enumerate(all_samples):
        row, col = divmod(i, 4)
        ax = axes[row, col]
        is_pivot = pivot_labels[idx] == 1

        plot_trajectory_with_phase(
            ax,
            obs_np[idx, :, :2],
            all_preds[idx, :, :2],
            target_np[idx, :, :2],
            phi_data[idx],
            theta[idx],
            idx,
            is_pivot
        )

    # legend
    axes[0, 0].legend(fontsize=7, loc='upper left')

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_path = RESULT_DIR / 'phase_trajectory_overview.png'
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"저장: {save_path}")

    # ============================================================
    # Figure 2: φ_t 상세 분석 (pivot 케이스 4개)
    # ============================================================
    detail_samples = pivot_samples[:4] if len(pivot_samples) >= 4 else all_samples[:4]

    fig, axes = plt.subplots(4, 3, figsize=(24, 24))
    fig.suptitle('Mamba-3: Complex Phase (phi_t) Detail Analysis -- Pivot Trajectories\n'
                 'Left: Trajectory + phi overlay | Middle: phi_t vs theta_t timeline | Right: phi-turn correlation',
                 fontsize=14, y=0.98)

    for i, idx in enumerate(detail_samples):
        # 좌: 궤적 + φ overlay
        plot_trajectory_with_phase(
            axes[i, 0],
            obs_np[idx, :, :2],
            all_preds[idx, :, :2],
            target_np[idx, :, :2],
            phi_data[idx],
            theta[idx],
            idx,
            pivot_labels[idx] == 1
        )
        if i == 0:
            axes[i, 0].legend(fontsize=7)

        # 중앙: φ_t vs θ_t 시계열
        plot_phi_timeline(axes[i, 1], phi_data[idx], theta[idx], idx)

        # 우: φ vs Δθ 상관
        plot_phase_polar(axes[i, 2], phi_data[idx], theta[idx], idx)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_path = RESULT_DIR / 'phase_detail_analysis.png'
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"저장: {save_path}")

    # ============================================================
    # Figure 3: 레이어별 φ_t 반응 비교
    # ============================================================
    n_layers = len(all_phis)
    sample_idx = pivot_samples[0] if len(pivot_samples) > 0 else 0

    fig, axes = plt.subplots(2, 3, figsize=(24, 14))
    fig.suptitle(f'Layer-wise phi_t Response Comparison (Sample #{sample_idx}, Pivot={pivot_labels[sample_idx]==1})\n'
                 f'How each layer captures heading changes (theta_t) via phase rotation',
                 fontsize=14, y=0.98)

    for li in range(min(n_layers, 6)):
        row, col = divmod(li, 3)
        ax = axes[row, col]

        phi_layer = all_phis[li][sample_idx]
        T = phi_layer.shape[0]
        t_range = np.arange(T)

        # θ_t
        ax.plot(t_range, np.degrees(theta[sample_idx]), 'b-o', markersize=5,
                linewidth=2, label='θ_t', zorder=3)

        # φ_t: 각 dim별 (상위 5개)
        phi_std = np.std(phi_layer, axis=0)
        top_dims = np.argsort(phi_std)[-5:][::-1]
        cmap_dims = cm.Set1(np.linspace(0, 1, 5))

        for j, d in enumerate(top_dims):
            phi_scaled = np.degrees(phi_layer[:, d])
            ax.plot(t_range, phi_scaled, '--', color=cmap_dims[j],
                    linewidth=1.2, alpha=0.7, label=f'φ[{d}]')

        # Δθ가 큰 시점 마킹
        dtheta = np.abs(np.diff(theta[sample_idx]))
        strong = np.where(dtheta > np.radians(15))[0]
        for t in strong:
            ax.axvspan(t, t + 1, alpha=0.15, color='red')

        ax.set_title(f'Layer {li}', fontsize=11, fontweight='bold')
        ax.set_xlabel('Time step')
        ax.set_ylabel('Angle (deg)')
        ax.legend(fontsize=6, ncol=3, loc='upper right')
        ax.grid(True, alpha=0.2)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    save_path = RESULT_DIR / 'phase_layer_comparison.png'
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"저장: {save_path}")

    # ============================================================
    # Figure 4: φ_t 통계 — pivot vs non-pivot
    # ============================================================
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle('Complex Phase (phi_t) Statistics: Pivot vs Non-Pivot Trajectories', fontsize=14, y=1.02)

    # |φ_t| 분포
    ax = axes[0]
    phi_abs_pivot = np.abs(phi_data[pivot_idx]).flatten()
    phi_abs_nonpivot = np.abs(phi_data[nonpivot_idx]).flatten()
    ax.hist(phi_abs_pivot, bins=80, alpha=0.6, color='red',
            label=f'Pivot (n={len(pivot_idx)})', density=True)
    ax.hist(phi_abs_nonpivot, bins=80, alpha=0.6, color='blue',
            label=f'Non-Pivot (n={len(nonpivot_idx)})', density=True)
    ax.set_xlabel('|φ_t| (rad)')
    ax.set_ylabel('Density')
    ax.set_title('|φ_t| Distribution')
    ax.legend()

    # Δ|φ_t| (시간적 변화량)
    ax = axes[1]
    dphi_pivot = np.abs(np.diff(phi_data[pivot_idx], axis=1)).mean(axis=-1).flatten()
    dphi_nonpivot = np.abs(np.diff(phi_data[nonpivot_idx], axis=1)).mean(axis=-1).flatten()
    ax.hist(dphi_pivot, bins=80, alpha=0.6, color='red',
            label=f'Pivot Δ|φ|', density=True)
    ax.hist(dphi_nonpivot, bins=80, alpha=0.6, color='blue',
            label=f'Non-Pivot Δ|φ|', density=True)
    ax.set_xlabel('Δ|φ_t| (temporal change)')
    ax.set_ylabel('Density')
    ax.set_title('Phase Change Rate')
    ax.legend()
    ax.axvline(dphi_pivot.mean(), color='red', linestyle='--', alpha=0.5)
    ax.axvline(dphi_nonpivot.mean(), color='blue', linestyle='--', alpha=0.5)

    # 레이어별 평균 |φ|
    ax = axes[2]
    pivot_means = [np.abs(all_phis[li][pivot_idx]).mean() for li in range(n_layers)]
    nonpivot_means = [np.abs(all_phis[li][nonpivot_idx]).mean() for li in range(n_layers)]
    x = np.arange(n_layers)
    w = 0.35
    ax.bar(x - w/2, pivot_means, w, color='red', alpha=0.7, label='Pivot')
    ax.bar(x + w/2, nonpivot_means, w, color='blue', alpha=0.7, label='Non-Pivot')
    ax.set_xlabel('Layer')
    ax.set_ylabel('Mean |φ_t|')
    ax.set_title('Layer-wise Phase Magnitude')
    ax.legend()
    ax.set_xticks(x)

    plt.tight_layout()
    save_path = RESULT_DIR / 'phase_statistics.png'
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"저장: {save_path}")

    print(f"\n모든 시각화 저장 완료: {RESULT_DIR}")
    print("  1. phase_trajectory_overview.png  — 궤적 + φ overlay 전체")
    print("  2. phase_detail_analysis.png      — pivot 상세 분석")
    print("  3. phase_layer_comparison.png      — 레이어별 φ 비교")
    print("  4. phase_statistics.png            — pivot/non-pivot φ 통계")


if __name__ == "__main__":
    main()
