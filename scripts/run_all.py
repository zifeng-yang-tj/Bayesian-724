from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('LOKY_MAX_CPU_COUNT', '1')
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.mplconfig'))
sys.path.insert(0, str(ROOT))

from src.comparison import build_model_comparison_table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run preprocessing plus Model A and Model B on the diabetes data for several K values.')
    parser.add_argument('--k_list', nargs='+', type=int, default=[2, 3])
    parser.add_argument('--n_iter', type=int, default=5000)
    parser.add_argument('--burn_in', type=int, default=2000)
    parser.add_argument('--thin', type=int, default=1)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--drop_duplicates', action='store_true')
    parser.add_argument('--restandardize', action='store_true')
    parser.add_argument('--include_student_t', action='store_true')
    return parser.parse_args()


def run_script(script_name: str, extra_args: list[str]) -> None:
    cmd = [sys.executable, str(ROOT / 'scripts' / script_name), *extra_args]
    print('Running:', ' '.join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    common = ['--n_iter', str(args.n_iter), '--burn_in', str(args.burn_in), '--thin', str(args.thin), '--seed', str(args.seed)]
    if args.drop_duplicates:
        common.append('--drop_duplicates')
    if args.restandardize:
        common.append('--restandardize')

    preprocess_args: list[str] = []
    if args.drop_duplicates:
        preprocess_args.append('--drop_duplicates')
    if args.restandardize:
        preprocess_args.append('--restandardize')

    run_script('preprocess_data.py', preprocess_args)
    for k in args.k_list:
        run_script('run_model_a.py', common + ['--k', str(k)])
        run_script('run_model_b.py', common + ['--k', str(k)])
        if args.include_student_t:
            run_script(
                'run_student_t_extension.py',
                ['--k', str(k), '--n_iter', str(args.n_iter), '--burn_in', str(args.burn_in), '--thin', str(args.thin), '--seed', str(args.seed)]
                + (['--drop_duplicates'] if args.drop_duplicates else [])
                + (['--restandardize'] if args.restandardize else [])
            )
    comparison = build_model_comparison_table(ROOT / 'outputs' / 'tables')
    if not comparison.empty:
        comparison.to_csv(ROOT / 'outputs' / 'tables' / 'model_comparison_summary.csv', index=False)
        print('Saved comparison table to outputs/tables/model_comparison_summary.csv')


if __name__ == '__main__':
    main()
