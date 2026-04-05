"""
실제 mamba_ssm.Mamba3 학습 스크립트
====================================
기존 커스텀 Mamba3와 동일한 조건에서 비교

실험:
1. Real Mamba3 SISO — 실제 라이브러리, data-dependent RoPE
2. Real Mamba3 MIMO — MIMO rank=4
3. (비교) 기존 커스텀 mamba3_complex 결과 참조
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

from model_real_mamba3 import (
    TrajectoryRealMamba3,
    create_mamba3_siso,
    create_mamba3_mimo,
    print_model_info,
    MAMBA3_AVAILABLE,
)

# ===== 경로 =====
BASE_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = BASE_DIR.parent / "mamba_server_project" / "data"
CKPT_DIR = BASE_DIR / "checkpoints"
LOG_DIR = BASE_DIR / "logs"
RESULT_DIR = BASE_DIR / "results"
CKPT_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

# ===== 설정 (기존 train.py와 동일 조건) =====
CONFIG = {
    # 모델
    'd_model': 128,
    'd_state': 128,       # Mamba3 default
    'n_layers': 6,
    'headdim': 64,        # Mamba3 default
    'dropout': 0.1,

    # 데이터
    'obs_len': 8,
    'pred_len': 12,

    # 학습 (기존과 동일)
    'batch_size': 512,
    'epochs': 500,
    'lr': 3e-4,
    'weight_decay': 1e-5,
    'grad_clip': 1.0,
    'patience': 100,
    'lr_patience': 20,
    'lr_factor': 0.5,
    'min_lr': 1e-6,

    # RTX 6000
    'use_amp': True,
    'num_workers': 8,
    'dtype': 'bfloat16',   # Mamba3는 bfloat16 선호
}


def get_device():
    if torch.cuda.is_available():
        device = torch.device('cuda')
        props = torch.cuda.get_device_properties(0)
        print(f"CUDA: {props.name}")
        print(f"  Memory: {props.total_mem / 1e9:.1f} GB")

        # BFloat16 지원 확인
        if props.major >= 8:  # Ampere 이상
            print(f"  BFloat16: 지원 (compute capability {props.major}.{props.minor})")
            CONFIG['dtype'] = 'bfloat16'
        else:
            print(f"  BFloat16: 미지원 → Float32 사용")
            CONFIG['dtype'] = 'float32'
            CONFIG['use_amp'] = False

        if props.total_mem < 20e9:
            CONFIG['batch_size'] = 128
    else:
        device = torch.device('cpu')
        CONFIG['batch_size'] = 64
        CONFIG['use_amp'] = False
        CONFIG['dtype'] = 'float32'
    return device


def load_data():
    data_path = DATA_DIR / "sdd_processed.npz"
    if not data_path.exists():
        print(f"[ERROR] 데이터 없음: {data_path}")
        sys.exit(1)
    data = np.load(data_path)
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
    ade = disp.mean(dim=-1)
    fde = disp[:, -1]
    return ade, fde


def train_one_epoch(model, loader, optimizer, device, grad_clip, scaler=None, use_amp=False):
    model.train()
    total_loss = 0
    n_batches = 0

    for obs, target, _, _ in loader:
        obs, target = obs.to(device, non_blocking=True), target.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        if use_amp and scaler is not None:
            with autocast():
                pred = model(obs)
                loss = nn.MSELoss()(pred, target)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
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
    scaler = GradScaler() if use_amp else None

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
    if not MAMBA3_AVAILABLE:
        print("mamba_ssm.Mamba3를 설치해주세요:")
        print("  MAMBA_FORCE_BUILD=TRUE pip install --no-cache-dir \\")
        print("    --force-reinstall git+https://github.com/state-spaces/mamba.git \\")
        print("    --no-build-isolation")
        sys.exit(1)

    print("=" * 60)
    print("실제 Mamba-3 궤적 예측 실험")
    print("from mamba_ssm import Mamba3")
    print("=" * 60)

    device = get_device()
    torch_dtype = torch.bfloat16 if CONFIG['dtype'] == 'bfloat16' else torch.float32

    # 데이터
    sequences, theta, pivot_labels = load_data()
    print(f"\n데이터: {sequences.shape[0]} sequences, "
          f"pivot {pivot_labels.sum()} ({100*pivot_labels.mean():.1f}%)")

    print("\n데이터 분할:")
    splits = prepare_dataloaders(sequences, theta, pivot_labels, CONFIG)

    # ===== 모델 1: Real Mamba3 SISO =====
    print("\n--- Real Mamba3 SISO ---")
    siso_model = create_mamba3_siso(
        d_model=CONFIG['d_model'],
        d_state=CONFIG['d_state'],
        n_layers=CONFIG['n_layers'],
        headdim=CONFIG['headdim'],
        obs_len=CONFIG['obs_len'],
        pred_len=CONFIG['pred_len'],
        dropout=CONFIG['dropout'],
        dtype=torch_dtype,
    ).to(device)

    siso_model, siso_history = train_model(
        siso_model, splits['train'], splits['val'],
        device, CONFIG, 'real_mamba3_siso'
    )

    # ===== 모델 2: Real Mamba3 MIMO =====
    print("\n--- Real Mamba3 MIMO (rank=4) ---")
    try:
        mimo_model = create_mamba3_mimo(
            d_model=CONFIG['d_model'],
            d_state=CONFIG['d_state'],
            n_layers=CONFIG['n_layers'],
            headdim=CONFIG['headdim'],
            mimo_rank=4,
            obs_len=CONFIG['obs_len'],
            pred_len=CONFIG['pred_len'],
            dropout=CONFIG['dropout'],
            dtype=torch_dtype,
        ).to(device)

        mimo_model, mimo_history = train_model(
            mimo_model, splits['train'], splits['val'],
            device, CONFIG, 'real_mamba3_mimo'
        )
    except Exception as e:
        print(f"\n  MIMO 모델 실패: {e}")
        print("  (MIMO는 특정 하드웨어/드라이버가 필요할 수 있음)")
        mimo_model = None

    # ===== 테스트 =====
    print("\n" + "=" * 60)
    print("테스트 평가")
    print("=" * 60)

    test_results = {}
    models_to_test = [('real_mamba3_siso', siso_model)]
    if mimo_model is not None:
        models_to_test.append(('real_mamba3_mimo', mimo_model))

    for name, model in models_to_test:
        results = evaluate(model, splits['test'], device)
        test_results[name] = results
        print(f"\n[{name}]")
        print(f"  Overall: ADE={results['overall_ade']:.4f}, FDE={results['overall_fde']:.4f}")
        print(f"  Pivot:   ADE={results['pivot_ade']:.4f}, FDE={results['pivot_fde']:.4f}")
        print(f"  Non-Piv: ADE={results['nonpivot_ade']:.4f}, FDE={results['nonpivot_fde']:.4f}")

    # 기존 커스텀 결과와 비교
    custom_results_path = LOG_DIR / "test_results.json"
    if custom_results_path.exists():
        with open(custom_results_path) as f:
            custom_results = json.load(f)
        test_results.update(custom_results)

    with open(LOG_DIR / "test_results_real_mamba3.json", 'w') as f:
        json.dump(test_results, f, indent=2)

    # 비교 출력
    print("\n" + "=" * 60)
    print("전체 비교")
    print("=" * 60)
    print(f"{'모델':<25} {'ADE':>8} {'FDE':>8} {'Pivot ADE':>10}")
    print("-" * 55)
    for name, res in test_results.items():
        print(f"{name:<25} {res['overall_ade']:>8.4f} {res['overall_fde']:>8.4f} "
              f"{res['pivot_ade']:>10.4f}")

    print(f"\n결과 저장: {LOG_DIR / 'test_results_real_mamba3.json'}")


if __name__ == "__main__":
    main()
