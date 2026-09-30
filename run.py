"""Stable repository entrypoint. Execute from any working directory."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
COMMANDS = {
    'reproduction': ['-m', 'reproduction.entrypoints.generate_paper_figures_v2'],
    'train': ['-m', 'reproduction.entrypoints.train_cmappo_aligned'],
    'verify': ['-m', 'reproduction.entrypoints.verify_results'],
    'extensions': ['-m', 'extensions.legacy_5g.tools.run_templateB_repro'],
    'tests': ['-m', 'unittest', 'discover', '-s', 'tests', '-v'],
    'migration': ['-m', 'r20_6g_tsn.check_migration'],
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ['-h', '--help']:
        print('Usage: python run.py {' + ','.join(COMMANDS) + '} [arguments]')
        return 0
    name = sys.argv[1]
    if name not in COMMANDS:
        print(f'Unknown command: {name}', file=sys.stderr)
        return 2
    return subprocess.call([sys.executable, *COMMANDS[name], *sys.argv[2:]], cwd=ROOT)


if __name__ == '__main__':
    raise SystemExit(main())
