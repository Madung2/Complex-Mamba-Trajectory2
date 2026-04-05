"""
Mamba-3 학습 재개 스크립트
==========================
best_model.pth (ADE 20.66) 체크포인트에서 재개
- LR: 1e-4 (기존 3e-4에서 하향)
- Gradient Clipping: max_norm=1.0
- 수치 안정화 적용된 model.py 사용
- AMP를 scan 루프에서는 float32 강제 (FP16 overflow 방지)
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
import argparse

from model import TrajectoryMamba3, TrajectoryMambaBaseline, print_model_info

# ===== 경로 =====
BASE_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = BASE_DIR.parent / "mamba_server_project" / "data"
CKPT_DIR = BASE_DIR / "checkpoints"
LOG_DIR = BASE_DIR / "logs"
RESULT_DIR = BASE_DIR / "results"
CKPT_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)


def get_device():
    if torch.cuda.is_available():
        device = torch.device('cuda')
        props = torch.cuda.get_device_properties(0)
        total_mem = getattr(props, 'total_memory', None) or getattr(props, 'total_mem', 0)
        try:
            free_mem = torch.cuda.mem_get_info(0)[0]
        except Exception:
            free_mem = total_mem - torch.cuda.memory_reserved(0)
        print(f"GPU: {props.name} ({total_mem/1e9:.1f}GB, Free: {free_mem/1e9:.1f}GB)")
        return device, free_mem
    else:
        print("WARNING: CPU only")
        return torch.device('cpu'), 0


def load_data(config):
    data_path = DATA_DIR / "sdd_processed.npz"
    if not data_path.exists():
        print(f"[ERROR] 데이터 없음: {data_path}")
        sys.exit(1)

    data = np.load(data_path)
    sequences = data['sequences']
    theta = data['theta']
    pivot_labels = data['pivot_labels']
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
        nw = config.get('num_workers', 4)
        splits[name] = DataLoader(
            dataset, batch_size=config['batch_size'],
            shuffle=shuffle, num_workers=nw,
            pin_memory=True, persistent_workers=(nw > 0),
        )

        print(f"  {name}: {len(idx)} samples")

    return splits


def compute_ade_fde(pred, target):
    disp = torch.sqrt(((pred - target) ** 2).sum(dim=-1) + 1e-8)
    ade = disp.mean(dim=-1)
    fde = disp[:, -1]
    return ade, fde


def train_one_epoch(model, loader, optimizer, device, grad_clip, scaler=None, use_amp=False):
    model.train()
    total_loss = 0
    n_batches = 0
    nan_count = 0

    for obs, target, _, _ in loader:
        obs, target = obs.to(device, non_blocking=True), target.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if use_amp and scaler is not None:
            with autocast('cuda'):
                pred = model(obs, return_phi=False)
                loss = nn.MSELoss()(pred, target)

            # NaN 감지
            if torch.isnan(loss) or torch.isinf(loss):
                nan_count += 1
                scaler.update()  # scaler state 업데이트만
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            pred = model(obs, return_phi=False)
            loss = nn.MSELoss()(pred, target)

            if torch.isnan(loss) or torch.isinf(loss):
                nan_count += 1
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    if nan_count > 0:
        print(f"  [WARN] NaN/Inf detected in {nan_count} batches (skipped)")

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


def main():
    parser = argparse.ArgumentParser(description='Mamba-3 Resume Training')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Checkpoint path (default: auto-detect best)')
    parser.add_argument('--lr', type=float, default=5e-5,
                        help='Learning rate (default: 5e-5)')
    parser.add_argument('--epochs', type=int, default=500,
                        help='Total epochs from resume point')
    parser.add_argument('--patience', type=int, default=100,
                        help='Early stopping patience')
    parser.add_argument('--grad_clip', type=float, default=1.0,
                        help='Gradient clipping max norm')
    parser.add_argument('--batch_size', type=int, default=512,
                        help='Batch size')
    parser.add_argument('--reset_optimizer', action='store_true',
                        help='Reset optimizer & scheduler (fresh start from checkpoint weights)')
    parser.add_argument('--no_amp', action='store_true',
                        help='Disable AMP (use FP32 only for maximum stability)')
    args = parser.parse_args()

    print("=" * 60)
    print("Mamba-3 Resume Training (수치 안정화)")
    print("=" * 60)

    device, free_mem = get_device()

    # 배치 크기 자동 조정
    batch_size = args.batch_size
    if free_mem < 10e9:
        batch_size = min(batch_size, 64)
        print(f"  GPU 메모리 제한 → batch_size={batch_size}")

    # === 체크포인트 로드 ===
    ckpt_path = args.checkpoint
    if ckpt_path is None:
        # 자동 탐색: mamba3_complex_best.pt
        candidates = [
            CKPT_DIR / "mamba3_complex_best.pt",
            CKPT_DIR / "best_model.pth",
        ]
        for c in candidates:
            if c.exists():
                ckpt_path = str(c)
                break

    if ckpt_path is None or not Path(ckpt_path).exists():
        print(f"[ERROR] 체크포인트를 찾을 수 없음")
        print(f"  탐색 경로: {[str(c) for c in candidates]}")
        sys.exit(1)

    print(f"\n체크포인트 로드: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    config = ckpt['config']
    prev_epoch = ckpt.get('epoch', 0)
    prev_ade = ckpt.get('val_ade', float('inf'))
    prev_results = ckpt.get('val_results', {})

    print(f"  이전 epoch: {prev_epoch}")
    print(f"  이전 best ADE: {prev_ade:.4f}")
    if prev_results:
        print(f"  이전 pivot ADE: {prev_results.get('pivot_ade', 'N/A')}")

    # Config 업데이트 (resume용)
    config['lr'] = args.lr
    config['grad_clip'] = args.grad_clip
    config['batch_size'] = batch_size
    config['epochs'] = args.epochs
    config['patience'] = args.patience
    config['use_amp'] = not args.no_amp and torch.cuda.is_available()
    config['num_workers'] = config.get('num_workers', 4)

    print(f"\n재개 설정:")
    print(f"  LR: {config['lr']} (기존: {ckpt['config'].get('lr', 'N/A')})")
    print(f"  Grad Clip: {config['grad_clip']}")
    print(f"  AMP: {config['use_amp']}")
    print(f"  Epochs: {config['epochs']}")
    print(f"  Patience: {config['patience']}")
    print(f"  Optimizer Reset: {args.reset_optimizer}")

    # === 데이터 ===
    sequences, theta, pivot_labels = load_data(config)
    print(f"\n데이터: {sequences.shape[0]} sequences")
    splits = prepare_dataloaders(sequences, theta, pivot_labels, config)

    # === 모델 로드 ===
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
    print(f"\n모델 weights 로드 완료")
    print_model_info(model, 'mamba3_complex_resume')

    # 로드 후 검증
    val_results = evaluate(model, splits['val'], device)
    print(f"\n로드 직후 검증: ADE={val_results['overall_ade']:.4f}, "
          f"FDE={val_results['overall_fde']:.4f}")

    # === Optimizer & Scheduler ===
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config['lr'],
        weight_decay=config.get('weight_decay', 1e-5)
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        patience=config.get('lr_patience', 20),
        factor=config.get('lr_factor', 0.5),
        min_lr=config.get('min_lr', 1e-6),
    )

    if not args.reset_optimizer:
        # Optimizer state가 체크포인트에 있으면 로드
        if 'optimizer_state' in ckpt:
            optimizer.load_state_dict(ckpt['optimizer_state'])
            # LR은 새 값으로 강제 덮어쓰기
            for pg in optimizer.param_groups:
                pg['lr'] = config['lr']
            print("  Optimizer state 로드 (LR은 새 값으로 설정)")
        else:
            print("  Optimizer state 없음 → 새로 초기화 (weights만 재개)")

        if 'scheduler_state' in ckpt:
            scheduler.load_state_dict(ckpt['scheduler_state'])
            print("  Scheduler state 로드")
    else:
        print("  Optimizer/Scheduler 초기화 (fresh)")

    use_amp = config['use_amp']
    scaler = GradScaler('cuda') if use_amp else None

    # === 학습 루프 ===
    best_val_ade = val_results['overall_ade']  # 현재 로드된 모델의 ADE부터 시작
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    patience_counter = 0
    total_nan_epochs = 0

    history = {
        'train_loss': [], 'val_ade': [], 'val_fde': [],
        'pivot_ade': [], 'nonpivot_ade': [], 'lr': [],
        'nan_batches': [],
    }

    # 기존 history 로드 시도
    prev_history_path = LOG_DIR / "mamba3_complex_history.json"
    if prev_history_path.exists():
        with open(prev_history_path) as f:
            prev_history = json.load(f)
        print(f"  기존 history 로드 ({len(prev_history.get('val_ade', []))} epochs)")

    start_time = time.time()
    print(f"\n{'='*60}")
    print(f"학습 재개 (from epoch {prev_epoch}, target ADE < 19.xx)")
    print(f"{'='*60}")

    pbar = tqdm(range(config['epochs']), desc='Resume')
    for epoch in pbar:
        actual_epoch = prev_epoch + 1 + epoch

        train_loss, nan_count = train_one_epoch(
            model, splits['train'], optimizer, device,
            config['grad_clip'], scaler, use_amp
        )

        # NaN 에폭이 연속으로 많으면 AMP 끄기
        if nan_count > 0:
            total_nan_epochs += 1
            if total_nan_epochs >= 3 and use_amp:
                print(f"\n  [!] NaN 반복 → AMP 비활성화 (FP32 전환)")
                use_amp = False
                scaler = None
                total_nan_epochs = 0

        val_results = evaluate(model, splits['val'], device)
        val_ade = val_results['overall_ade']

        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_ade)

        history['train_loss'].append(train_loss)
        history['val_ade'].append(val_ade)
        history['val_fde'].append(val_results['overall_fde'])
        history['pivot_ade'].append(val_results['pivot_ade'])
        history['nonpivot_ade'].append(val_results['nonpivot_ade'])
        history['lr'].append(current_lr)
        history['nan_batches'].append(nan_count)

        if val_ade < best_val_ade:
            best_val_ade = val_ade
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0

            torch.save({
                'model_state': best_state,
                'optimizer_state': optimizer.state_dict(),
                'scheduler_state': scheduler.state_dict(),
                'epoch': actual_epoch,
                'val_ade': val_ade,
                'val_results': val_results,
                'config': config,
            }, CKPT_DIR / "mamba3_complex_best.pt")
        else:
            patience_counter += 1

        pbar.set_postfix({
            'ep': actual_epoch,
            'loss': f'{train_loss:.1f}',
            'ADE': f'{val_ade:.2f}',
            'best': f'{best_val_ade:.2f}',
            'piv': f'{val_results["pivot_ade"]:.2f}',
            'lr': f'{current_lr:.1e}',
            'nan': nan_count,
        })

        # 주기적 체크포인트
        if (epoch + 1) % 50 == 0:
            torch.save({
                'model_state': {k: v.cpu().clone() for k, v in model.state_dict().items()},
                'optimizer_state': optimizer.state_dict(),
                'scheduler_state': scheduler.state_dict(),
                'epoch': actual_epoch,
                'val_ade': val_ade,
                'val_results': val_results,
                'config': config,
            }, CKPT_DIR / f"mamba3_complex_ep{actual_epoch}.pt")

        if patience_counter >= config['patience']:
            print(f"\n  Early stopping at epoch {actual_epoch}")
            break

    elapsed = time.time() - start_time
    print(f"\n학습 완료: {elapsed/60:.1f}분")
    print(f"Best ADE: {best_val_ade:.4f}")

    # Best model 로드 & 테스트
    model.load_state_dict(best_state)
    model.to(device)

    test_results = evaluate(model, splits['test'], device)
    print(f"\n{'='*60}")
    print(f"테스트 결과 (Resume)")
    print(f"{'='*60}")
    print(f"  Overall: ADE={test_results['overall_ade']:.4f}, FDE={test_results['overall_fde']:.4f}")
    print(f"  Pivot:   ADE={test_results['pivot_ade']:.4f}, FDE={test_results['pivot_fde']:.4f}")
    print(f"  Non-Piv: ADE={test_results['nonpivot_ade']:.4f}, FDE={test_results['nonpivot_fde']:.4f}")

    # History 저장
    with open(LOG_DIR / "mamba3_complex_resume_history.json", 'w') as f:
        json.dump(history, f)

    # 테스트 결과 저장
    with open(LOG_DIR / "test_results_resume.json", 'w') as f:
        json.dump(test_results, f, indent=2)

    print(f"\n체크포인트: {CKPT_DIR}")
    print(f"로그: {LOG_DIR}")


if __name__ == "__main__":
    main()
