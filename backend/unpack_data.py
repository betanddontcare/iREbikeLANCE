"""
Unpack the raw data of Warsaw, needed only by the article mode (about 1.3 GB):

    python unpack_data.py
"""

import glob
import os
import zipfile

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

if __name__ == '__main__':
    for path in sorted(glob.glob(os.path.join(DATA_DIR, '*.zip')) + glob.glob(os.path.join(DATA_DIR, 'snapshots_json_data', '*.zip'))):
        print(os.path.relpath(path, DATA_DIR))
        with zipfile.ZipFile(path) as archive:
            archive.extractall(os.path.dirname(path))
