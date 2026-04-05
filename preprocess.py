"""
SDD kinematics CSV -> sdd_processed.npz
Converts raw trajectory data into sliding window sequences for training.

Expected CSV columns: agent_id, frame, x, y, speed, heading, dtheta, scene, video, pivot_15deg, ...
Output npz:
  sequences: (N, 20, 2)  — 8 obs + 12 pred positions (x, y)
  theta: (N, 20)          — heading angle per timestep
  pivot_labels: (N,)      — 1 if any pivot in the sequence, 0 otherwise
"""

import numpy as np
import pandas as pd
from pathlib import Path

OBS_LEN = 8
PRED_LEN = 12
SEQ_LEN = OBS_LEN + PRED_LEN

BASE_DIR = Path(__file__).parent
CSV_PATH = BASE_DIR / "sdd_kinematics.csv"
OUT_DIR = BASE_DIR.parent / "mamba_server_project" / "data"


def main():
    print(f"Loading {CSV_PATH} ...")
    df = pd.read_csv(CSV_PATH)
    print(f"  Rows: {len(df)}, Agents: {df['agent_id'].nunique()}")

    # Sort by agent and frame
    df = df.sort_values(['agent_id', 'frame']).reset_index(drop=True)

    sequences = []
    thetas = []
    pivot_labels = []

    for agent_id, group in df.groupby('agent_id'):
        group = group.sort_values('frame').reset_index(drop=True)
        n = len(group)
        if n < SEQ_LEN:
            continue

        xy = group[['x', 'y']].values.astype(np.float32)
        heading = group['heading'].values.astype(np.float32)

        # Use pivot_30deg if available, else pivot_15deg
        if 'pivot_30deg' in group.columns:
            piv = group['pivot_30deg'].values
        elif 'pivot_15deg' in group.columns:
            piv = group['pivot_15deg'].values
        else:
            piv = np.zeros(n)

        # Sliding window
        for start in range(n - SEQ_LEN + 1):
            end = start + SEQ_LEN
            seq_xy = xy[start:end]           # (20, 2)
            seq_theta = heading[start:end]   # (20,)
            seq_pivot = piv[start:end]

            # Label: 1 if any pivot in the observation window
            has_pivot = int(seq_pivot[:OBS_LEN].max() > 0)

            sequences.append(seq_xy)
            thetas.append(seq_theta)
            pivot_labels.append(has_pivot)

    sequences = np.array(sequences, dtype=np.float32)
    thetas = np.array(thetas, dtype=np.float32)
    pivot_labels = np.array(pivot_labels, dtype=np.int64)

    print(f"\nGenerated:")
    print(f"  sequences: {sequences.shape}")
    print(f"  theta: {thetas.shape}")
    print(f"  pivot_labels: {pivot_labels.shape} "
          f"(pivot: {pivot_labels.sum()}, {100*pivot_labels.mean():.1f}%)")

    # Save to both expected location and local data/
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "sdd_processed.npz"
    np.savez(out_path, sequences=sequences, theta=thetas, pivot_labels=pivot_labels)
    print(f"\nSaved: {out_path}")

    # Also save locally
    local_dir = BASE_DIR / "data"
    local_dir.mkdir(exist_ok=True)
    local_path = local_dir / "sdd_processed.npz"
    np.savez(local_path, sequences=sequences, theta=thetas, pivot_labels=pivot_labels)
    print(f"Saved: {local_path}")


if __name__ == "__main__":
    main()
