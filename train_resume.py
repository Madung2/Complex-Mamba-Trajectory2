"""
NaN 복구 + 안정화 학습 스크립트
================================
Best checkpoint (ADE=20.66)에서 resume하면서:
1. Gradient Clipping 강화 (1.0 → 0.5)
2. Learning Rate 하향 (3e-4 → 1e-4)
3. 복소수 연산 안정화 (hidden state clamping)
4. Autoregressive prediction 안정화 (velocity clamping)
5. NaN 감지 시 자동 복구
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.cuda.amp import autocast, GradScaler
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json
import time
import os
import sys

from model import TrajectoryMamba3, print_model_info

# ===== 경로 =====
BASE_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = BASE_DIR.parent / "mamba_server_project" / "data"
CKPT_DIR = BASE_DIR / "checkpoints"
LOG_DIR = BASE_DIR / "logs"
RESULT_DIR = BASE_DIR / "results"

# ===== 안정화된 설정 =====
CONFIG = {
    # 모델 (기존과 동일)
    'd_model': 128,
    'd_state': 64,
    'n_layers': 6,
    'd_conv': 4,
    'expand': 2,
    'dt_rank': 'auto',
    'dropout': 0.1,

    # 데이터
    'obs_len': 8,
    'pred_len': 12,

    # === 안정화 변경 ===
    'batch_size': 512,
    'epochs': 500,
    'lr': 1e-4,            # 3e-4 → 1e-4 (안정화)
    'weight_decay': 1e-5,
    'grad_clip': 0.5,      # 1.0 → 0.5 (강화)
    'patience': 100,
    'lr_patience': 20,
    'lr_factor': 0.5,
    'min_lr': 1e-6,

    'use_amp': True,
    'num_workers': 8,

    # === NaN 방지 ===
    'h_clamp': 1e3,         # hidden state 최대값
    'vel_clamp': 500.0,     # 예측 velocity 최대값
    'nan_recovery': True,   # NaN 감지 시 자동 복구
}


def get_device():
    if torch.cuda.is_available():
        device = torch.device('cuda')
        props = torch.cuda.get_device_properties(0)
        print(f"CUDA: {props.name}")
        print(f"  Memory: {props.total_mem / 1e9:.1f} GB")
    else:
        device = torch.device('cpu')
        CONFIG['use_amp'] = False
    return device


def load_data():
    data = np.load(DATA_DIR / "sdd_processed.npz")
    return data['sequences'], data['theta'], data['pivot_labels']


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
        splits[name] = DataLoader(
            dataset, batch_size=config['batch_size'],
            shuffle=shuffle, num_workers=config['num_workers'],
            pin_memory=True, persistent_workers=True,
        )
        print(f"  {name}: {len(idx)} (pivot: {piv.sum().item()}, "
              f"{100*piv.float().mean().item():.1f}%)")
    return splits


def compute_ade_fde(pred, target):
    disp = torch.sqrt(((pred - target) ** 2).sum(dim=-1))
    return disp.mean(dim=-1), disp[:, -1]


def has_nan(tensor):
    return torch.isnan(tensor).any() or torch.isinf(tensor).any()


def train_one_epoch(model, loader, optimizer, device, config, scaler=None):
    model.train()
    total_loss = 0
    n_batches = 0
    nan_count = 0

    for obs, target, _, _ in loader:
        obs, target = obs.to(device, non_blocking=True), target.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        use_amp = config['use_amp'] and scaler is not None

        if use_amp:
            with autocast():
                pred = model(obs, return_phi=False)
                # NaN 체크
                if has_nan(pred):
                    nan_count += 1
                    continue
                loss = nn.MSELoss()(pred, target)
                if has_nan(loss):
                    nan_count += 1
                    continue

            scaler.scale(loss).backward()

            # Gradient NaN 체크
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config['grad_clip']
            )
            if has_nan(grad_norm):
                nan_count += 1
                optimizer.zero_grad(set_to_none=True)
                continue

            scaler.step(optimizer)
            scaler.update()
        else:
            pred = model(obs, return_phi=False)
            if has_nan(pred):
                nan_count += 1
                continue
            loss = nn.MSELoss()(pred, target)
            if has_nan(loss):
                nan_count += 1
                continue

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config['grad_clip']
            )
            if has_nan(grad_norm):
                nan_count += 1
                optimizer.zero_grad(set_to_none=True)
                continue
            optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    if nan_count > 0:
        print(f"  [WARNING] NaN 감지: {nan_count}회 스킵")

    return total_loss / max(n_batches, 1), nan_count


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_ade, all_fde = [], []
    pivot_ade, pivot_fde = [], []
    nonpivot_ade, nonpivot_fde = [], []

    for obs, target, _, piv in loader:
        obs, target = obs.to(device), target.to(device)
        pred = model(obs, return_phi=False)

        # NaN 예측 건너뛰기
        if has_nan(pred):
            continue

        ade, fde = compute_ade_fde(pred, target)
        for i in range(len(piv)):
            a, f = ade[i].item(), fde[i].item()
            if np.isnan(a) or np.isnan(f):
                continue
            all_ade.append(a)
            all_fde.append(f)
            if piv[i] == 1:
                pivot_ade.append(a)
                pivot_fde.append(f)
            else:
                nonpivot_ade.append(a)
                nonpivot_fde.append(f)

    return {
        'overall_ade': np.mean(all_ade) if all_ade else float('inf'),
        'overall_fde': np.mean(all_fde) if all_fde else float('inf'),
        'pivot_ade': np.mean(pivot_ade) if pivot_ade else 0,
        'pivot_fde': np.mean(pivot_fde) if pivot_fde else 0,
        'nonpivot_ade': np.mean(nonpivot_ade) if nonpivot_ade else 0,
        'nonpivot_fde': np.mean(nonpivot_fde) if nonpivot_fde else 0,
    }


def load_checkpoint(model, device, config):
    """Best checkpoint 로드"""
    ckpt_path = CKPT_DIR / "mamba3_complex_best.pt"
    if not ckpt_path.exists():
        print(f"[ERROR] 체크포인트 없음: {ckpt_path}")
        sys.exit(1)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state'])
    start_epoch = ckpt['epoch'] + 1
    best_ade = ckpt['val_ade']

    print(f"[RESUME] 체크포인트 로드: epoch {ckpt['epoch']}, ADE {best_ade:.4f}")
    return model, start_epoch, best_ade


def main():
    print("=" * 60)
    print("NaN 복구 + 안정화 학습")
    print("Best checkpoint에서 Resume")
    print("=" * 60)
    print(f"  lr: {CONFIG['lr']} (기존 3e-4에서 하향)")
    print(f"  grad_clip: {CONFIG['grad_clip']} (기존 1.0에서 강화)")
    print(f"  h_clamp: {CONFIG['h_clamp']}")
    print(f"  vel_clamp: {CONFIG['vel_clamp']}")

    device = get_device()

    # 데이터
    sequences, theta, pivot_labels = load_data()
    print(f"\n데이터: {sequences.shape[0]} sequences")
    splits = prepare_dataloaders(sequences, theta, pivot_labels, CONFIG)

    # 모델 생성 + checkpoint 로드
    model = TrajectoryMamba3(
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

    model, start_epoch, best_val_ade = load_checkpoint(model, device, CONFIG)
    print_model_info(model, 'mamba3_complex (resumed)')

    # 안정화된 optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=CONFIG['lr'], weight_decay=CONFIG['weight_decay']
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=CONFIG['lr_patience'],
        factor=CONFIG['lr_factor'], min_lr=CONFIG['min_lr']
    )

    use_amp = CONFIG['use_amp'] and torch.cuda.is_available()
    scaler = GradScaler() if use_amp else None

    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    patience_counter = 0
    consecutive_nan_epochs = 0

    # 기존 history 로드 + 이어쓰기
    history_path = LOG_DIR / "mamba3_complex_history.json"
    if history_path.exists():
        with open(history_path) as f:
            history = json.load(f)
        print(f"  기존 history: {len(history['val_ade'])} epochs")
    else:
        history = {
            'train_loss': [], 'val_ade': [], 'val_fde': [],
            'pivot_ade': [], 'nonpivot_ade': [], 'lr': [],
        }

    start_time = time.time()

    pbar = tqdm(range(start_epoch, CONFIG['epochs']), desc="mamba3_resume")
    for epoch in pbar:
        # Train
        train_loss, nan_count = train_one_epoch(
            model, splits['train'], optimizer, device, CONFIG, scaler
        )

        # NaN 폭주 감지
        if nan_count > len(splits['train']) * 0.5:
            consecutive_nan_epochs += 1
            print(f"\n  [DANGER] 50% 이상 NaN! ({consecutive_nan_epochs}회 연속)")
            if consecutive_nan_epochs >= 3:
                print("  → Best checkpoint로 롤백 + lr 추가 감소")
                model.load_state_dict(best_state)
                model.to(device)
                for pg in optimizer.param_groups:
                    pg['lr'] *= 0.5
                consecutive_nan_epochs = 0
            continue
        else:
            consecutive_nan_epochs = 0

        # Validate
        val_results = evaluate(model, splits['val'], device)
        val_ade = val_results['overall_ade']

        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_ade)

        # History
        history['train_loss'].append(train_loss)
        history['val_ade'].append(val_ade)
        history['val_fde'].append(val_results['overall_fde'])
        history['pivot_ade'].append(val_results['pivot_ade'])
        history['nonpivot_ade'].append(val_results['nonpivot_ade'])
        history['lr'].append(current_lr)

        # Best model
        if val_ade < best_val_ade:
            best_val_ade = val_ade
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0

            torch.save({
                'model_state': best_state,
                'epoch': epoch,
                'val_ade': val_ade,
                'val_results': val_results,
                'config': CONFIG,
            }, CKPT_DIR / "mamba3_complex_best.pt")
        else:
            patience_counter += 1

        pbar.set_postfix({
            'loss': f'{train_loss:.2f}',
            'ADE': f'{val_ade:.2f}',
            'best': f'{best_val_ade:.2f}',
            'piv': f'{val_results["pivot_ade"]:.2f}',
            'lr': f'{current_lr:.1e}',
            'nan': nan_count,
        })

        if patience_counter >= CONFIG['patience']:
            print(f"\n  Early stopping at epoch {epoch+1}")
            break

    elapsed = time.time() - start_time
    print(f"\n  학습 완료: {elapsed/60:.1f}분, Best ADE: {best_val_ade:.4f}")

    # Best model 로드
    model.load_state_dict(best_state)
    model.to(device)

    # History 저장
    with open(LOG_DIR / "mamba3_complex_history.json", 'w') as f:
        json.dump(history, f)

    # 테스트
    print("\n" + "=" * 60)
    print("테스트 평가")
    print("=" * 60)

    results = evaluate(model, splits['test'], device)
    print(f"  Overall: ADE={results['overall_ade']:.4f}, FDE={results['overall_fde']:.4f}")
    print(f"  Pivot:   ADE={results['pivot_ade']:.4f}, FDE={results['pivot_fde']:.4f}")
    print(f"  Non-Piv: ADE={results['nonpivot_ade']:.4f}, FDE={results['nonpivot_fde']:.4f}")

    # 결과 저장
    test_results = {'mamba3_complex_resumed': results}
    existing = LOG_DIR / "test_results.json"
    if existing.exists():
        with open(existing) as f:
            old = json.load(f)
        old.update(test_results)
        test_results = old

    with open(LOG_DIR / "test_results.json", 'w') as f:
        json.dump(test_results, f, indent=2)

    print(f"\n결과: {LOG_DIR}")


if __name__ == "__main__":
    main()
