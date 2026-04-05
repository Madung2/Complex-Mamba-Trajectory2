"""
Mamba-3 학습 스크립트 (RTX 6000 최적화)
========================================
RTX 6000 (48GB VRAM) 활용:
- 배치 사이즈 증가 (512)
- 모델 규모 확대 가능
- Mixed precision (FP16) 학습

실험:
1. Mamba3 (Selection + Complex Rotation) — 핵심 모델
2. Mamba Baseline (Selection only, Real) — 비교 모델
3. 기존 Complex SSM (Rotation only, No Selection) — 추가 비교
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
try:
    from torch.amp import autocast, GradScaler
except ImportError:
    from torch.cuda.amp import autocast, GradScaler
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json
import time
import os
import sys

from model import (
    TrajectoryMamba3,
    TrajectoryMambaBaseline,
    print_model_info,
)

# ===== 경로 =====
BASE_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
# 데이터는 기존 프로젝트에서 가져옴
DATA_DIR = BASE_DIR.parent / "mamba_server_project" / "data"
CKPT_DIR = BASE_DIR / "checkpoints"
LOG_DIR = BASE_DIR / "logs"
RESULT_DIR = BASE_DIR / "results"
CKPT_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

# ===== RTX 6000 최적화 설정 =====
CONFIG = {
    # 모델
    'd_model': 128,
    'd_state': 64,        # Mamba3: 복소수 state → 실질 128차원
    'n_layers': 6,        # RTX 6000이면 레이어 더 쌓을 수 있음
    'd_conv': 4,
    'expand': 2,
    'dt_rank': 'auto',
    'dropout': 0.1,

    # 데이터
    'obs_len': 8,
    'pred_len': 12,

    # 학습 (RTX 6000 최적화)
    'batch_size': 512,    # RTX 6000 VRAM 활용
    'epochs': 500,
    'lr': 3e-4,           # 배치 커지니 lr 약간 낮춤
    'weight_decay': 1e-5,
    'grad_clip': 1.0,
    'patience': 100,      # RTX 6000이니까 끝까지 돌려보자
    'lr_patience': 20,
    'lr_factor': 0.5,
    'min_lr': 1e-6,

    # RTX 6000 전용
    'use_amp': True,      # Mixed precision
    'num_workers': 8,
}


def get_device():
    if torch.cuda.is_available():
        device = torch.device('cuda')
        props = torch.cuda.get_device_properties(0)
        print(f"CUDA: {props.name}")
        total_mem = getattr(props, 'total_memory', None) or getattr(props, 'total_mem', 0)
        print(f"  Memory: {total_mem / 1e9:.1f} GB")
        print(f"  Compute Capability: {props.major}.{props.minor}")

        # RTX 6000 확인
        # Check free memory, not just total
        free_mem = total_mem - torch.cuda.memory_reserved(0)
        try:
            free_mem = torch.cuda.mem_get_info(0)[0]  # actual free
        except Exception:
            pass
        print(f"  Free: {free_mem / 1e9:.1f} GB")

        if free_mem > 40e9:
            print(f"  → 대형 배치 + AMP 활성화")
        elif free_mem > 10e9:
            print(f"  → 중형 배치 256으로 조정")
            CONFIG['batch_size'] = 256
        elif free_mem > 4e9:
            print(f"  → 소형 배치 32로 조정")
            CONFIG['batch_size'] = 32
            CONFIG['use_amp'] = False
        else:
            print(f"  → 매우 제한된 메모리. 배치 8, 모델 축소")
            CONFIG['batch_size'] = 8
            CONFIG['d_model'] = 64
            CONFIG['d_state'] = 32
            CONFIG['n_layers'] = 4
            CONFIG['epochs'] = 50
            CONFIG['patience'] = 15
            CONFIG['lr_patience'] = 5
            CONFIG['use_amp'] = False
            CONFIG['num_workers'] = 0
            CONFIG['max_samples'] = 10000  # subsample for speed
    else:
        device = torch.device('cpu')
        print("CPU 사용 (경고: 매우 느림)")
        CONFIG['batch_size'] = 64
        CONFIG['use_amp'] = False
    return device


def load_data():
    """기존 전처리 데이터 로드"""
    data_path = DATA_DIR / "sdd_processed.npz"
    if not data_path.exists():
        print(f"[ERROR] 데이터 없음: {data_path}")
        print(f"먼저 mamba_server_project/preprocess.py 실행 필요")
        sys.exit(1)

    data = np.load(data_path)
    sequences = data['sequences']
    theta = data['theta']
    pivot_labels = data['pivot_labels']

    # Subsample if configured
    max_samples = CONFIG.get('max_samples', None)
    if max_samples and len(sequences) > max_samples:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(sequences), max_samples, replace=False)
        sequences = sequences[idx]
        theta = theta[idx]
        pivot_labels = pivot_labels[idx]
        print(f"  Subsampled to {max_samples} sequences")

    return sequences, theta, pivot_labels


def prepare_dataloaders(sequences, theta, pivot_labels, config):
    N = len(sequences)
    indices = np.random.RandomState(42).permutation(N)
    obs_len = config['obs_len']

    train_end = int(0.7 * N)
    val_end = int(0.85 * N)

    splits = {}
    for name, idx in [('train', indices[:train_end]),
                       ('val', indices[train_end:val_end]),
                       ('test', indices[val_end:])]:

        obs = torch.FloatTensor(sequences[idx, :obs_len, :])
        target = torch.FloatTensor(sequences[idx, obs_len:, :])
        th = torch.FloatTensor(theta[idx])
        piv = torch.LongTensor(pivot_labels[idx])

        dataset = TensorDataset(obs, target, th, piv)
        shuffle = (name == 'train')
        nw = config['num_workers']
        splits[name] = DataLoader(
            dataset, batch_size=config['batch_size'],
            shuffle=shuffle, num_workers=nw,
            pin_memory=True, persistent_workers=(nw > 0),
        )

        print(f"  {name}: {len(idx)} (pivot: {piv.sum().item()}, "
              f"{100*piv.float().mean().item():.1f}%)")

    return splits


def compute_ade_fde(pred, target):
    """ADE/FDE 계산"""
    disp = torch.sqrt(((pred - target) ** 2).sum(dim=-1) + 1e-8)
    ade = disp.mean(dim=-1)
    fde = disp[:, -1]
    return ade, fde


def train_one_epoch(model, loader, optimizer, device, grad_clip, scaler=None, use_amp=False):
    model.train()
    total_loss = 0
    n_batches = 0

    for obs, target, _, _ in loader:
        obs, target = obs.to(device, non_blocking=True), target.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)  # 메모리 효율

        if use_amp and scaler is not None:
            with autocast('cuda'):
                if hasattr(model, 'extract_phi'):
                    pred = model(obs, return_phi=False)
                else:
                    pred = model(obs)
                loss = nn.MSELoss()(pred, target)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            if hasattr(model, 'extract_phi'):
                pred = model(obs, return_phi=False)
            else:
                pred = model(obs)
            loss = nn.MSELoss()(pred, target)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / n_batches


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_ade, all_fde = [], []
    pivot_ade, pivot_fde = [], []
    nonpivot_ade, nonpivot_fde = [], []

    for obs, target, _, piv in loader:
        obs, target = obs.to(device), target.to(device)

        if hasattr(model, 'extract_phi'):
            pred = model(obs, return_phi=False)
        else:
            pred = model(obs)

        ade, fde = compute_ade_fde(pred, target)

        for i in range(len(piv)):
            a, f = ade[i].item(), fde[i].item()
            all_ade.append(a)
            all_fde.append(f)
            if piv[i] == 1:
                pivot_ade.append(a)
                pivot_fde.append(f)
            else:
                nonpivot_ade.append(a)
                nonpivot_fde.append(f)

    return {
        'overall_ade': np.mean(all_ade),
        'overall_fde': np.mean(all_fde),
        'pivot_ade': np.mean(pivot_ade) if pivot_ade else 0,
        'pivot_fde': np.mean(pivot_fde) if pivot_fde else 0,
        'nonpivot_ade': np.mean(nonpivot_ade) if nonpivot_ade else 0,
        'nonpivot_fde': np.mean(nonpivot_fde) if nonpivot_fde else 0,
    }


def train_model(model, train_loader, val_loader, device, config, model_name):
    print(f"\n{'='*60}")
    print(f"학습: {model_name}")
    n_params = print_model_info(model, model_name)
    print(f"{'='*60}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config['lr'], weight_decay=config['weight_decay']
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=config['lr_patience'],
        factor=config['lr_factor'], min_lr=config['min_lr']
    )

    use_amp = config['use_amp'] and torch.cuda.is_available()
    scaler = GradScaler('cuda') if use_amp else None

    best_val_ade = float('inf')
    best_state = None
    patience_counter = 0
    history = {
        'train_loss': [], 'val_ade': [], 'val_fde': [],
        'pivot_ade': [], 'nonpivot_ade': [], 'lr': [],
    }

    start_time = time.time()

    pbar = tqdm(range(config['epochs']), desc=model_name)
    for epoch in pbar:
        train_loss = train_one_epoch(
            model, train_loader, optimizer, device,
            config['grad_clip'], scaler, use_amp
        )

        val_results = evaluate(model, val_loader, device)
        val_ade = val_results['overall_ade']

        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_ade)

        history['train_loss'].append(train_loss)
        history['val_ade'].append(val_ade)
        history['val_fde'].append(val_results['overall_fde'])
        history['pivot_ade'].append(val_results['pivot_ade'])
        history['nonpivot_ade'].append(val_results['nonpivot_ade'])
        history['lr'].append(current_lr)

        if val_ade < best_val_ade:
            best_val_ade = val_ade
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0

            torch.save({
                'model_state': best_state,
                'epoch': epoch,
                'val_ade': val_ade,
                'val_results': val_results,
                'config': config,
            }, CKPT_DIR / f"{model_name}_best.pt")
        else:
            patience_counter += 1

        pbar.set_postfix({
            'loss': f'{train_loss:.2f}',
            'ADE': f'{val_ade:.2f}',
            'best': f'{best_val_ade:.2f}',
            'piv': f'{val_results["pivot_ade"]:.2f}',
            'lr': f'{current_lr:.1e}',
        })

        if patience_counter >= config['patience']:
            print(f"\n  Early stopping at epoch {epoch+1}")
            break

    elapsed = time.time() - start_time
    print(f"  학습 완료: {elapsed/60:.1f}분, Best ADE: {best_val_ade:.4f}")

    model.load_state_dict(best_state)
    model.to(device)

    with open(LOG_DIR / f"{model_name}_history.json", 'w') as f:
        json.dump(history, f)

    return model, history


def main():
    print("=" * 60)
    print("Mamba-3 Selective Complex SSM 궤적 예측 실험")
    print("Selection + Complex Rotation")
    print("=" * 60)

    device = get_device()

    # 데이터
    sequences, theta, pivot_labels = load_data()
    print(f"\n데이터: {sequences.shape[0]} sequences, "
          f"pivot {pivot_labels.sum()} ({100*pivot_labels.mean():.1f}%)")

    print("\n데이터 분할:")
    splits = prepare_dataloaders(sequences, theta, pivot_labels, CONFIG)

    # ===== 모델 1: Mamba3 (Selection + Complex Rotation) =====
    mamba3_model = TrajectoryMamba3(
        input_dim=4,
        d_model=CONFIG['d_model'],
        d_state=CONFIG['d_state'],
        n_layers=CONFIG['n_layers'],
        d_conv=CONFIG['d_conv'],
        expand=CONFIG['expand'],
        dt_rank=CONFIG['dt_rank'],
        obs_len=CONFIG['obs_len'],
        pred_len=CONFIG['pred_len'],
        dropout=CONFIG['dropout'],
        use_v2=True,
    ).to(device)

    mamba3_model, mamba3_history = train_model(
        mamba3_model, splits['train'], splits['val'],
        device, CONFIG, 'mamba3_complex'
    )

    # ===== 모델 2: Mamba Baseline (Selection only) =====
    baseline_model = TrajectoryMambaBaseline(
        input_dim=4,
        d_model=CONFIG['d_model'],
        d_state=CONFIG['d_state'] * 2,  # 파라미터 수 맞추기
        n_layers=CONFIG['n_layers'],
        d_conv=CONFIG['d_conv'],
        expand=CONFIG['expand'],
        dt_rank=CONFIG['dt_rank'],
        obs_len=CONFIG['obs_len'],
        pred_len=CONFIG['pred_len'],
        dropout=CONFIG['dropout'],
    ).to(device)

    baseline_model, baseline_history = train_model(
        baseline_model, splits['train'], splits['val'],
        device, CONFIG, 'mamba_baseline'
    )

    # ===== 테스트 =====
    print("\n" + "=" * 60)
    print("테스트 평가")
    print("=" * 60)

    test_results = {}
    for name, model in [('mamba3_complex', mamba3_model),
                        ('mamba_baseline', baseline_model)]:
        results = evaluate(model, splits['test'], device)
        test_results[name] = results
        print(f"\n[{name}]")
        print(f"  Overall: ADE={results['overall_ade']:.4f}, FDE={results['overall_fde']:.4f}")
        print(f"  Pivot:   ADE={results['pivot_ade']:.4f}, FDE={results['pivot_fde']:.4f}")
        print(f"  Non-Piv: ADE={results['nonpivot_ade']:.4f}, FDE={results['nonpivot_fde']:.4f}")

    # 결과 저장
    with open(LOG_DIR / "test_results.json", 'w') as f:
        json.dump(test_results, f, indent=2)

    # 개선율 계산
    print("\n" + "=" * 60)
    print("비교 (Mamba3 vs Baseline)")
    print("=" * 60)
    m3 = test_results['mamba3_complex']
    bl = test_results['mamba_baseline']
    for metric in ['overall_ade', 'overall_fde', 'pivot_ade', 'pivot_fde']:
        m3_val = m3[metric]
        bl_val = bl[metric]
        diff_pct = (m3_val - bl_val) / bl_val * 100 if bl_val > 0 else 0
        better = "✓" if m3_val < bl_val else "✗"
        print(f"  {metric:<15}: Mamba3={m3_val:.4f}, Baseline={bl_val:.4f} "
              f"({diff_pct:+.1f}%) {better}")

    print(f"\n체크포인트: {CKPT_DIR}")
    print(f"로그: {LOG_DIR}")
    print("다음 단계: python analyze.py")


if __name__ == "__main__":
    main()
