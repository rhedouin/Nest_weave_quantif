"""Model prediction at existing validation points, read from a folder of label maps.

    python scripts/repredict_validation.py --points validation_points_top/points.csv \
        --seg outputs/top/seg_v7f --out validation_points_top/predictions.csv

The points (full-resolution x, y on the photo) and the blind answers stay as they are; only
the prediction column is recomputed, e.g. after re-segmenting (make_validation.py draws the
points and writes the first predictions.csv).
"""
import argparse
import sys
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_validation import CLASSES  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--points", required=True)
    p.add_argument("--seg", required=True)
    p.add_argument("--images", default=str(ROOT / "05_Top"))
    p.add_argument("--out", required=True)
    a = p.parse_args()
    pts = pd.read_csv(a.points)
    preds = []
    for name, g in pts.groupby("image", sort=False):
        lab = iio.imread(Path(a.seg) / f"{name}_labels.png")
        full_w = iio.improps(Path(a.images) / f"{name}.JPG").shape[1]
        fr = lab.shape[1] / full_w
        # make_validation: X = int((x + 0.5) / fr) from label-map x -> back: x = floor(X * fr)
        for r in g.itertuples():
            x = min(int(np.floor(r.x * fr)), lab.shape[1] - 1)
            y = min(int(np.floor(r.y * fr)), lab.shape[0] - 1)
            preds.append({"id": r.id, "pred": CLASSES[int(lab[y, x])]})
    out = pd.DataFrame(preds).set_index("id").loc[pts.id].reset_index()
    out.to_csv(a.out, index=False)
    print(f"{len(out)} predictions -> {a.out}")


if __name__ == "__main__":
    main()
