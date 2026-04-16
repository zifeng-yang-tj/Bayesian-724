from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('LOKY_MAX_CPU_COUNT', '1')
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.mplconfig'))
sys.path.insert(0, str(ROOT))

from src.project_pipeline import run_preprocessing_outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Load the sklearn diabetes data and create preprocessing plus EDA outputs.')
    parser.add_argument('--drop_duplicates', action='store_true')
    parser.add_argument('--restandardize', action='store_true')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_preprocessing_outputs(
        drop_duplicates=args.drop_duplicates,
        restandardize=args.restandardize,
    )
    print('Preprocessing complete.')
    print(summary)


if __name__ == '__main__':
    main()
