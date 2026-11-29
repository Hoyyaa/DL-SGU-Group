"""Create the FER2013 CSV files used by the two 3_Emotion_Reg_CNN notebooks.

The Google Drive link in the notebooks is dead, so the files are rebuilt from the
FER2013 cache of BTL02 (BTL02/Fer2013/data/processed/fer2013_raw.npz).

Output format (same as the original course files), one image per row:
    2304 pixel values (48x48, 0-255) followed by 7 one-hot label columns
Labels follow the original FER2013 order:
    0=Angry, 1=Disgust, 2=Fear, 3=Happy, 4=Sad, 5=Surprise, 6=Neutral

Usage (from the BTL03 folder):
    python prepare_fer2013_csv.py
"""
import os
import shutil

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', 'BTL02', 'Fer2013', 'data', 'processed', 'fer2013_raw.npz')
OUT_DIRS = [os.path.join(HERE, 'CNN+MLP'), os.path.join(HERE, 'Training Utilities')]
SPLITS = {'Training': 'fer2013_training_onehot.csv',
          'PublicTest': 'fer2013_publictest_onehot.csv'}
N_CLASSES = 7

if not os.path.exists(SRC):
    raise SystemExit('Not found: %s\nRun BTL02/Fer2013/scripts/download_data.py first '
                     '(then load the data once in BTL02 to build the cache).' % SRC)

data = np.load(SRC)
images, labels, usage = data['images'], data['labels'], data['usage']

for split, name in SPLITS.items():
    mask = usage == split
    x = images[mask].reshape(-1, 48 * 48).astype(np.int64)
    y = np.eye(N_CLASSES, dtype=np.int64)[labels[mask]]
    first = os.path.join(OUT_DIRS[0], name)
    np.savetxt(first, np.hstack([x, y]), fmt='%d', delimiter=',')
    for d in OUT_DIRS[1:]:
        shutil.copyfile(first, os.path.join(d, name))
    print('%-11s %5d rows -> %s' % (split, mask.sum(), name),
          '| class counts:', np.bincount(labels[mask], minlength=N_CLASSES).tolist())
print('Done. Files written to:', ', '.join(OUT_DIRS))
