"""Parcellation handling.

Two jobs: get Schaefer-400 (7 networks) and split it into the two fields.

The split is done on *column positions after the background is removed*, never on
raw label values. Mixing the two is the classic off-by-one in this kind of
pipeline: the atlas image contains label 0 for background, extracted time series
often keep or drop that column depending on the tool, and an index array built
against the wrong one shifts every region by one while still running without
error.
"""

from typing import List, Sequence, Tuple

import numpy as np


def load_labels(path: str) -> List[str]:
    """Read a Schaefer label file (one name per line, background first)."""
    with open(path, "r", encoding="utf-8") as handle:
        names = [line.strip() for line in handle if line.strip()]
    return names


def drop_background(names: Sequence[str]) -> Tuple[List[str], int]:
    """Return the names without the background entry and the number dropped.

    Schaefer label files start with ``Background``; the parcel image uses 0 for
    it. Everything downstream indexes the returned list.
    """
    names = list(names)
    n_dropped = 0
    while names and names[0].strip().lower().startswith("background"):
        names.pop(0)
        n_dropped += 1
    return names, n_dropped


def split_fields(names: Sequence[str], dmn_token: str = "Default",
                 cen_token: str = "Cont") -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Split parcel names into the two functional fields.

    Returns ``(idx_a, idx_b, kept_names)`` where the indices are positions in
    ``kept_names``. The two sets are disjoint by construction; a shared region
    would make the boundary undefined (see ``topology.analyse_run``).
    """
    kept, _ = drop_background(names)
    idx_a, idx_b = [], []
    for position, name in enumerate(kept):
        if dmn_token in name:
            idx_a.append(position)
        elif cen_token in name:
            idx_b.append(position)
    if not idx_a or not idx_b:
        raise ValueError(
            f"no parcel matched the field tokens ({dmn_token!r}, {cen_token!r}); "
            f"first labels were {kept[:3]}"
        )
    return np.asarray(idx_a, dtype=int), np.asarray(idx_b, dtype=int), kept


def fetch_schaefer(n_rois: int = 400, networks: int = 7, resolution_mm: int = 2):
    """Download (once, cached) the Schaefer atlas and its label names.

    Requires ``nilearn``. Returns ``(maps_img, names)``.
    """
    from nilearn.datasets import fetch_atlas_schaefer_2018

    atlas = fetch_atlas_schaefer_2018(
        n_rois=n_rois, yeo_networks=networks, resolution_mm=resolution_mm
    )
    names = [str(x) for x in atlas.labels]
    return atlas.maps, names


def field_indices_from_values(labels, names, dmn_token: str = "Default",
                              cen_token: str = "Cont"):
    """Same split, but starting from parcel *values* rather than names.

    ``series.roi_means`` returns ascending positive parcel values; Schaefer names
    are zero-based with the background first, so value ``v`` is ``names[v]``.
    Mismatch between the two orders is the failure this function exists to make
    impossible.
    """
    column_names = []
    for value in labels:
        v = int(value)
        if v <= 0 or v >= len(names):
            raise ValueError(f"parcel value {v} has no name; atlas and labels disagree")
        column_names.append(names[v])
    return split_fields(column_names, dmn_token, cen_token)
