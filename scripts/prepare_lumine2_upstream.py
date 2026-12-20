"""Export the upstream client from Git, leaving the installed working tree alone."""
import argparse
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from uga.stock_lumine2 import COMMIT, SOURCE, STOCK, verify_client


def prepare(source=SOURCE, target=STOCK):
    if not target.exists():
        target.parent.mkdir(exist_ok=True, parents=True)
        archive = target.parent / 'client.zip'
        subprocess.run(['git', '-C', str(source.parent), 'archive', '--format=zip',
                        '-o', str(archive), COMMIT, 'client'], check=True)
        with ZipFile(archive) as zipped:
            zipped.extractall(target.parent)
    verify_client(target)
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--client', type=Path, default=SOURCE, help='Lumine2 Git checkout client directory')
    print(prepare(parser.parse_args().client))
