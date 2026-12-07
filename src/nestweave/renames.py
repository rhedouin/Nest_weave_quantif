"""Old -> new names of top-view photos after Marie's update of 05_Top (2026-12-04).

The pixels did not change, only the names (cohort 1 round 1 photo codes -> pair numbers,
two dates of pair 304 corrected) and some EXIF tags: see metadata/top_renames_20261204.csv.
Annotation files made before the update keep their original names (they are the
annotators' work and are not rewritten); readers pass every image key through canonical().
"""
from functools import lru_cache
from pathlib import Path

import pandas as pd

MAP = Path(__file__).resolve().parents[2] / "metadata/top_renames_20261204.csv"


@lru_cache(maxsize=1)
def _table():
    d = pd.read_csv(MAP, dtype=str).fillna("")
    d = d[(d.new_path != "") & (d.old_path != d.new_path)]
    paths = dict(zip(d.old_path, d.new_path))
    stems = {Path(a).stem: Path(b).stem for a, b in paths.items()}
    return paths, stems


def canonical(key):
    """Current name of a photo given as '05_Top/x.JPG', any '.../05_Top/x.JPG' or a bare stem."""
    paths, stems = _table()
    if key in stems:
        return stems[key]
    for old, new in paths.items():
        if key == old or key.endswith("/" + old):
            return key[: len(key) - len(old)] + new
    return key
