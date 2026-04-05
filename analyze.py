"""
Mamba-3 φ_t vs θ_t 상관분석 + Selection 반응 분석
===================================================
1. φ_t 추출 (모든 레이어, 모든 hidden dim)
2. φ_t vs θ_t 상관분석 (Pearson, Spearman, MI)
3. Selection 반응 분석: pivot 시점에서 Δ, B, C, φ가 어떻게 변하는지
4. 시각화: 궤적 + φ_t overlay + pivot 마킹
"""

import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from scipy import stats
from sklearn.metrics import mutual_info_score
from sklearn.feature_selection import mutual_info_regression
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
import os

from model import TrajectoryMamba3, TrajectoryMambaBaseline, print_model_info

BASE_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = BASE_DIR.parent / "mamba_server_project" / "data"
CKPT_DIR = BASE_DIR / "checkpoints"
LOG_DIR = BASE_DIR / "logs"
RESULT_DIR = BASE_DIR / "results"
RESULT_DIR.mkdir(exist_ok=True)


def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def load_model_and_data(device):
    """학습된 Mamba3 모델 + 테스트 데이터"""
    ckpt_path = CKPT_DIR / "mamba3_complex_best.pt"
    if not ckpt_path.exists():
        print(f"[ERROR] 체크포인트 없음: {ckpt_path}")
        print("먼저 train.py 실행 필요")
        return None, None, None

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

    print(f"모델 로드 완료 (epoch {ckpt['epoch']}, ADE {ckpt['val_ade']:.4f})")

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
    th = torch.FloatTensor(theta[test_idx, :obs_len])
    piv = pivot_labels[test_idx]

    test_loader = DataLoader(
        TensorDataset(obs, target, th, torch.LongTensor(piv)),
        batch_size=128, shuffle=False
    )

    return model, test_loader, config, piv


def extract_all_phi(model, test_loader, device):
    """모든 레이어에서 φ_t 추출"""
    model.eval()

    all_layer_phis = None
    all_theta = []
    all_pivot = []
    all_obs = []
    all_pred = []
    all_target = []

    with torch.no_grad():
        for obs, target, theta, piv in test_loader:
            obs = obs.to(device)

            # φ_t 추출
            layer_phis = model.extract_phi(obs)

            # 예측도 함께
            pred = model(obs, return_phi=False)

            if all_layer_phis is None:
                all_layer_phis = [[] for _ in range(len(layer_phis))]

            for i, phi in enumerate(layer_phis):
                all_layer_phis[i].append(phi.numpy())

            all_theta.append(theta.numpy())
            all_pivot.append(piv.numpy())
            all_obs.append(obs.cpu().numpy())
            all_pred.append(pred.cpu().numpy())
            all_target.append(target.numpy())

    for i in range(len(all_layer_phis)):
        all_layer_phis[i] = np.concatenate(all_layer_phis[i], axis=0)

    all_theta = np.concatenate(all_theta, axis=0)
    all_pivot = np.concatenate(all_pivot, axis=0)
    all_obs = np.concatenate(all_obs, axis=0)
    all_pred = np.concatenate(all_pred, axis=0)
    all_target = np.concatenate(all_target, axis=0)

    print(f"\nφ_t 추출 완료:")
    print(f"  레이어 수: {len(all_layer_phis)}")
    print(f"  Shape per layer: {all_layer_phis[0].shape}")
    print(f"  θ_t shape: {all_theta.shape}")
    print(f"  테스트: {len(all_pivot)} (pivot: {all_pivot.sum()})")

    return all_layer_phis, all_theta, all_pivot, all_obs, all_pred, all_target


def analyze_correlations(layer_phis, theta, pivot_labels):
    """φ_t vs θ_t 상관분석"""
    print("\n" + "=" * 60)
    print("φ_t vs θ_t 상관분석")
    print("=" * 60)

    results = {}
    n_layers = len(layer_phis)

    for layer_idx in range(n_layers):
        phi = layer_phis[layer_idx]
        d_state = phi.shape[2]

        print(f"\n--- Layer {layer_idx} ---")

        # 각 dim별 상관
        dim_correlations = []
        for d in range(d_state):
            fp = phi[:, :, d].flatten()
            ft = theta.flatten()
            valid = ~(np.isnan(fp) | np.isnan(ft) | np.isinf(fp) | np.isinf(ft))
            if valid.sum() > 100:
                r, p = stats.spearmanr(fp[valid], ft[valid])
                dim_correlations.append({'dim': d, 'spearman_r': r, 'p_value': p})

        dim_correlations.sort(key=lambda x: abs(x['spearman_r']), reverse=True)

        print(f"  Top 5:")
        for dc in dim_correlations[:5]:
            print(f"    dim {dc['dim']}: Spearman r={dc['spearman_r']:.4f}")

        # Best dim 분석
        if not dim_correlations:
            continue
        best_dim = dim_correlations[0]['dim']
        phi_best = phi[:, :, best_dim]

        fp = phi_best.flatten()
        ft = theta.flatten()
        valid = ~(np.isnan(fp) | np.isnan(ft) | np.isinf(fp) | np.isinf(ft))
        fp, ft = fp[valid], ft[valid]

        pearson_r, _ = stats.pearsonr(fp, ft)
        spearman_r, _ = stats.spearmanr(fp, ft)

        # MI
        n_bins = 50
        phi_binned = np.digitize(fp, np.linspace(fp.min(), fp.max(), n_bins))
        theta_binned = np.digitize(ft, np.linspace(ft.min(), ft.max(), n_bins))
        mi = mutual_info_score(phi_binned, theta_binned)

        try:
            mi_reg = mutual_info_regression(
                fp.reshape(-1, 1), ft, n_neighbors=5, random_state=42
            )[0]
        except:
            mi_reg = 0.0

        print(f"\n  Best dim {best_dim}:")
        print(f"    Pearson:  r={pearson_r:.4f}")
        print(f"    Spearman: r={spearman_r:.4f}")
        print(f"    MI (disc): {mi:.4f}, MI (cont): {mi_reg:.4f}")

        # 조건부 분석
        for label, name in [(1, 'Pivot'), (0, 'Non-Pivot')]:
            mask = pivot_labels == label
            if mask.sum() < 10:
                continue
            fp_c = phi_best[mask].flatten()
            ft_c = theta[mask].flatten()
            valid = ~(np.isnan(fp_c) | np.isnan(ft_c) | np.isinf(fp_c) | np.isinf(ft_c))
            if valid.sum() > 100:
                sr, _ = stats.spearmanr(fp_c[valid], ft_c[valid])
                pr, _ = stats.pearsonr(fp_c[valid], ft_c[valid])
                print(f"    {name} (n={mask.sum()}): Pearson={pr:.4f}, Spearman={sr:.4f}")

        results[f'layer_{layer_idx}'] = {
            'best_dim': int(best_dim),
            'dim_correlations': dim_correlations[:10],
            'pearson_r': float(pearson_r),
            'spearman_r': float(spearman_r),
            'mi': float(mi),
            'mi_reg': float(mi_reg),
        }

    return results


def analyze_phi_response_at_pivot(layer_phis, theta, pivot_labels, obs_data):
    """
    핵심 분석: pivot 시점에서 φ_t가 어떻게 반응하는지
    Selection mechanism이 작동하면 pivot 시점에서 φ_t가 급변해야 함
    """
    print("\n" + "=" * 60)
    print("Selection 반응 분석: pivot 시점에서 φ_t 변화")
    print("=" * 60)

    pivot_idx = np.where(pivot_labels == 1)[0]
    nonpivot_idx = np.where(pivot_labels == 0)[0]

    results = {}

    for layer_idx, phi in enumerate(layer_phis):
        # φ_t의 시간적 변화량 (Δφ = |φ_{t+1} - φ_t|)
        dphi = np.abs(np.diff(phi, axis=1))  # (N, obs_len-1, d_state)
        dphi_mean = dphi.mean(axis=2)  # (N, obs_len-1) — dim 평균

        # θ_t의 시간적 변화량
        dtheta = np.abs(np.diff(theta, axis=1))  # (N, obs_len-1)

        # pivot vs non-pivot에서의 φ_t 변화량
        pivot_dphi = dphi_mean[pivot_idx].mean() if len(pivot_idx) > 0 else 0
        nonpivot_dphi = dphi_mean[nonpivot_idx].mean() if len(nonpivot_idx) > 0 else 0

        # 강한 회전이 있는 시점에서의 φ_t 변화량
        strong_turn_mask = dtheta > np.radians(30)
        weak_turn_mask = dtheta < np.radians(5)

        dphi_at_strong_turn = dphi_mean[strong_turn_mask].mean() if strong_turn_mask.sum() > 0 else 0
        dphi_at_weak_turn = dphi_mean[weak_turn_mask].mean() if weak_turn_mask.sum() > 0 else 0

        ratio = dphi_at_strong_turn / (dphi_at_weak_turn + 1e-8)

        print(f"\n  Layer {layer_idx}:")
        print(f"    Pivot sequences Δφ: {pivot_dphi:.4f}")
        print(f"    Non-pivot sequences Δφ: {nonpivot_dphi:.4f}")
        print(f"    Strong turn (>30°) Δφ: {dphi_at_strong_turn:.4f}")
        print(f"    Weak turn (<5°) Δφ: {dphi_at_weak_turn:.4f}")
        print(f"    Response ratio (strong/weak): {ratio:.2f}x")

        if ratio > 1.5:
            print(f"    → ✓ Selection이 pivot에 반응하고 있음!")
        elif ratio > 1.1:
            print(f"    → △ 약한 반응")
        else:
            print(f"    → ✗ Selection 반응 미미")

        results[f'layer_{layer_idx}'] = {
            'pivot_dphi': float(pivot_dphi),
            'nonpivot_dphi': float(nonpivot_dphi),
            'strong_turn_dphi': float(dphi_at_strong_turn),
            'weak_turn_dphi': float(dphi_at_weak_turn),
            'response_ratio': float(ratio),
        }

    return results


def create_visualizations(layer_phis, theta, pivot_labels,
                          obs_data, pred_data, target_data,
                          corr_results, response_results):
    """종합 시각화"""
    n_layers = len(layer_phis)

    fig = plt.figure(figsize=(28, 24))
    fig.suptitle('Mamba-3: Selection + Complex Rotation Analysis', fontsize=16, y=0.98)

    # ===== 1. φ_t vs θ_t scatter (레이어별) =====
    for i in range(min(n_layers, 4)):
        ax = fig.add_subplot(5, 4, i + 1)
        if f'layer_{i}' not in corr_results:
            continue
        best_dim = corr_results[f'layer_{i}']['best_dim']
        phi = layer_phis[i][:, :, best_dim]

        fp = phi.flatten()
        ft = theta.flatten()
        pivot_mask = np.repeat(pivot_labels, theta.shape[1])

        ax.scatter(ft[pivot_mask == 0], fp[pivot_mask == 0],
                   c='blue', alpha=0.02, s=1, rasterized=True)
        ax.scatter(ft[pivot_mask == 1], fp[pivot_mask == 1],
                   c='red', alpha=0.05, s=2, rasterized=True)

        r = corr_results[f'layer_{i}']['spearman_r']
        ax.set_title(f'Layer {i} (dim {best_dim}, r={r:.4f})', fontsize=10)
        ax.set_xlabel('θ_t')
        ax.set_ylabel('φ_t')

    # ===== 2. 시간축 overlay (pivot 시퀀스) =====
    pivot_idx = np.where(pivot_labels == 1)[0]
    if len(pivot_idx) > 0:
        samples = np.random.RandomState(42).choice(
            pivot_idx, min(8, len(pivot_idx)), replace=False
        )
        best_layer = 0
        best_dim = corr_results.get('layer_0', {}).get('best_dim', 0)

        for si, idx in enumerate(samples[:8]):
            ax = fig.add_subplot(5, 4, 5 + si)
            t_range = np.arange(theta.shape[1])
            theta_seq = theta[idx]
            phi_seq = layer_phis[best_layer][idx, :, best_dim]

            ax.plot(t_range, theta_seq, 'b-o', markersize=3,
                    label='θ_t (actual)', linewidth=1.5)

            if phi_seq.std() > 1e-8:
                phi_scaled = phi_seq * (theta_seq.std() / (phi_seq.std() + 1e-8))
                phi_scaled = phi_scaled - phi_scaled.mean() + theta_seq.mean()
            else:
                phi_scaled = phi_seq

            ax.plot(t_range, phi_scaled, 'r--s', markersize=3,
                    label='φ_t (scaled)', linewidth=1.5)
            ax.set_title(f'Pivot #{idx}', fontsize=9)
            ax.legend(fontsize=6)
            ax.set_xlabel('t')

    # ===== 3. Spearman r 히트맵 =====
    ax = fig.add_subplot(5, 2, 7)
    d_state = layer_phis[0].shape[2]
    heatmap = np.zeros((n_layers, d_state))
    for i in range(n_layers):
        for d in range(d_state):
            fp = layer_phis[i][:, :, d].flatten()
            ft = theta.flatten()
            valid = ~(np.isnan(fp) | np.isnan(ft) | np.isinf(fp) | np.isinf(ft))
            if valid.sum() > 100:
                r, _ = stats.spearmanr(fp[valid], ft[valid])
                heatmap[i, d] = r
    im = ax.imshow(heatmap, aspect='auto', cmap='RdBu_r', vmin=-0.15, vmax=0.15)
    ax.set_xlabel('Hidden Dimension')
    ax.set_ylabel('Layer')
    ax.set_title('Spearman r: φ_t vs θ_t')
    plt.colorbar(im, ax=ax)

    # ===== 4. Selection 반응: response ratio per layer =====
    ax = fig.add_subplot(5, 2, 8)
    layers_list = list(range(n_layers))
    ratios = [response_results.get(f'layer_{i}', {}).get('response_ratio', 1.0)
              for i in layers_list]
    colors = ['green' if r > 1.5 else 'orange' if r > 1.1 else 'red' for r in ratios]
    ax.bar(layers_list, ratios, color=colors, edgecolor='black')
    ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5)
    ax.axhline(y=1.5, color='green', linestyle='--', alpha=0.3, label='Good threshold')
    ax.set_xlabel('Layer')
    ax.set_ylabel('Response Ratio (strong/weak turn)')
    ax.set_title('Selection Response at Pivot')
    ax.legend()

    # ===== 5. 궤적 시각화 (예측 vs 실제) =====
    if len(pivot_idx) >= 4:
        samples = np.random.RandomState(123).choice(pivot_idx, min(4, len(pivot_idx)), replace=False)
        for si, idx in enumerate(samples):
            ax = fig.add_subplot(5, 4, 17 + si)

            obs = obs_data[idx]
            pred = pred_data[idx]
            target = target_data[idx]

            ax.plot(obs[:, 0], obs[:, 1], 'g-o', markersize=3, label='Obs', linewidth=1.5)
            ax.plot(target[:, 0], target[:, 1], 'b-o', markersize=3, label='GT', linewidth=1.5)
            ax.plot(pred[:, 0], pred[:, 1], 'r--s', markersize=3, label='Pred', linewidth=1.5)

            # 연결선
            ax.plot([obs[-1, 0], target[0, 0]], [obs[-1, 1], target[0, 1]],
                    'b:', alpha=0.3)
            ax.plot([obs[-1, 0], pred[0, 0]], [obs[-1, 1], pred[0, 1]],
                    'r:', alpha=0.3)

            ax.set_title(f'Trajectory #{idx}', fontsize=9)
            ax.legend(fontsize=6)
            ax.set_aspect('equal')

    # ===== 6. 학습 곡선 =====
    ax = fig.add_subplot(5, 2, 9)
    for name, color, label in [('mamba3_complex', 'blue', 'Mamba3 (Selection+Complex)'),
                                ('mamba_baseline', 'red', 'Mamba Baseline (Selection only)')]:
        hist_path = LOG_DIR / f"{name}_history.json"
        if hist_path.exists():
            with open(hist_path) as f:
                hist = json.load(f)
            ax.plot(hist['val_ade'], color=color, label=label, linewidth=1.5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Validation ADE')
    ax.set_title('Training Progress')
    ax.legend(fontsize=8)

    # ===== 7. 모델 비교 =====
    test_path = LOG_DIR / "test_results.json"
    if test_path.exists():
        with open(test_path) as f:
            test_results = json.load(f)

        ax = fig.add_subplot(5, 2, 10)
        categories = ['Overall', 'Pivot', 'Non-Pivot']
        x = np.arange(len(categories))
        w = 0.3

        for i, (name, color, label) in enumerate([
            ('mamba3_complex', '#2196F3', 'Mamba3'),
            ('mamba_baseline', '#FF9800', 'Baseline'),
        ]):
            if name in test_results:
                vals = [test_results[name]['overall_ade'],
                       test_results[name]['pivot_ade'],
                       test_results[name]['nonpivot_ade']]
                ax.bar(x + (i - 0.5) * w, vals, w, label=label, color=color)

        ax.set_xticks(x)
        ax.set_xticklabels(categories)
        ax.set_ylabel('ADE')
        ax.set_title('ADE Comparison')
        ax.legend()

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(RESULT_DIR / 'mamba3_analysis.png', dpi=200, bbox_inches='tight')
    plt.close()
    print(f"\n시각화 저장: {RESULT_DIR / 'mamba3_analysis.png'}")


def save_summary(corr_results, response_results):
    """결과 요약"""
    lines = []
    lines.append("=" * 60)
    lines.append("MAMBA-3 EXPERIMENT SUMMARY")
    lines.append("Selection + Complex Rotation")
    lines.append("=" * 60)

    # 테스트 결과
    test_path = LOG_DIR / "test_results.json"
    if test_path.exists():
        with open(test_path) as f:
            test_results = json.load(f)
        lines.append(f"\n--- Model Comparison ---")
        lines.append(f"{'Metric':<15} {'Mamba3':>12} {'Baseline':>12} {'Diff':>10}")
        lines.append("-" * 50)
        for metric in ['overall_ade', 'overall_fde', 'pivot_ade', 'pivot_fde',
                       'nonpivot_ade', 'nonpivot_fde']:
            m3 = test_results.get('mamba3_complex', {}).get(metric, 0)
            bl = test_results.get('mamba_baseline', {}).get(metric, 0)
            diff = ((m3 - bl) / bl * 100) if bl > 0 else 0
            lines.append(f"{metric:<15} {m3:>12.4f} {bl:>12.4f} {diff:>+9.1f}%")

    # 상관분석
    lines.append(f"\n--- φ_t Correlation ---")
    for key, val in corr_results.items():
        if isinstance(val, dict) and 'spearman_r' in val:
            lines.append(f"\n[{key}] best_dim={val.get('best_dim', '?')}")
            lines.append(f"  Pearson:  r={val['pearson_r']:.4f}")
            lines.append(f"  Spearman: r={val['spearman_r']:.4f}")
            lines.append(f"  MI: {val.get('mi', 0):.4f} / {val.get('mi_reg', 0):.4f}")

    # Selection 반응
    lines.append(f"\n--- Selection Response ---")
    for key, val in response_results.items():
        ratio = val.get('response_ratio', 1.0)
        status = "✓" if ratio > 1.5 else "△" if ratio > 1.1 else "✗"
        lines.append(f"  {key}: ratio={ratio:.2f}x {status}")

    summary = "\n".join(lines)
    print(f"\n{summary}")

    with open(RESULT_DIR / "mamba3_summary.txt", 'w') as f:
        f.write(summary)

    def convert(obj):
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return obj

    with open(RESULT_DIR / "correlation_results.json", 'w') as f:
        json.dump(corr_results, f, indent=2, default=convert)

    with open(RESULT_DIR / "response_results.json", 'w') as f:
        json.dump(response_results, f, indent=2, default=convert)


def main():
    print("=" * 60)
    print("Mamba-3 φ_t 분석 (Selection + Complex Rotation)")
    print("=" * 60)

    device = get_device()

    # 모델 & 데이터
    result = load_model_and_data(device)
    if result[0] is None:
        return
    model, test_loader, config, pivot_labels = result

    # φ_t 추출
    layer_phis, theta, pivot_arr, obs_data, pred_data, target_data = \
        extract_all_phi(model, test_loader, device)

    # 상관분석
    corr_results = analyze_correlations(layer_phis, theta, pivot_arr)

    # Selection 반응 분석
    response_results = analyze_phi_response_at_pivot(
        layer_phis, theta, pivot_arr, obs_data
    )

    # 시각화
    create_visualizations(
        layer_phis, theta, pivot_arr,
        obs_data, pred_data, target_data,
        corr_results, response_results
    )

    # 요약
    save_summary(corr_results, response_results)

    print(f"\n모든 결과: {RESULT_DIR}")


if __name__ == "__main__":
    main()
