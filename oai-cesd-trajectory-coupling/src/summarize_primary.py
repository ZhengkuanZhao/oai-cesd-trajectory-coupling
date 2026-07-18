#!/usr/bin/env python3
"""Add Benjamini–Hochberg q values to the eight primary RI-CLPM paths."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def bh_adjust(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    ranked = values[order] * len(values) / np.arange(1, len(values) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    result = np.empty_like(ranked)
    result[order] = np.minimum(ranked, 1.0)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--key-paths', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = pd.read_csv(args.key_paths)
    selected = data[(data['sample'] == 'kl2') & data['parameter'].isin(['knee_to_mood', 'mood_to_knee'])].copy()
    if len(selected) != 8:
        raise ValueError(f'Expected eight primary paths, found {len(selected)}')
    selected['q'] = bh_adjust(selected['p'].to_numpy(float))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(args.output, index=False)


if __name__ == '__main__':
    main()
