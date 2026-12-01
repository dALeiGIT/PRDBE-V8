"""Loading and preprocessing.

The order is fixed and documented because the sign of dA_intra is not invariant
to preprocessing: detrend, band-pass, optional global-signal regression, then
z-score per region. The resting data were regressed against the global mean and
the task data were not; that asymmetry is a property of the published analysis
and is reproduced here on purpose (see README, 'Reproducibility notes').
"""

import numpy as np
from scipy.signal import butter, detrend as _detrend, filtfilt

from .config import FilterConfig, WindowConfig


def detrend_series(ts: np.ndarray) -> np.ndarray:
    return _detrend(ts, axis=0, type="linear")


def bandpass(ts: np.ndarray, t_r: float, low_hz: float, high_hz: float,
             order: int = 5) -> np.ndarray:
    sfreq = 1.0 / t_r
    nyq = sfreq / 2.0
    low = max(low_hz / nyq, 1e-6)
    high = min(high_hz / nyq, 0.99)
    if low >= high:
        raise ValueError("band-pass edges are inverted after Nyquist scaling")
    b, a = butter(order, [low, high], btype="band")
    return filtfilt(b, a, ts, axis=0)


def regress_global(ts: np.ndarray) -> np.ndarray:
    """Remove the global mean signal by least squares, intercept included."""
    g = ts.mean(axis=1)
    design = np.column_stack([g, np.ones_like(g)])
    beta, *_ = np.linalg.lstsq(design, ts, rcond=None)
    return ts - design @ beta


def zscore(ts: np.ndarray) -> np.ndarray:
    mu = ts.mean(axis=0, keepdims=True)
    sd = ts.std(axis=0, keepdims=True, ddof=1)
    sd[sd == 0] = 1.0
    return (ts - mu) / sd


def preprocess(ts: np.ndarray, cfg: FilterConfig, wcfg: WindowConfig,
               gsr: bool) -> np.ndarray:
    out = np.asarray(ts, dtype=float)
    if cfg.detrend:
        out = detrend_series(out)
    out = bandpass(out, wcfg.t_r, cfg.low_hz, cfg.high_hz)
    if gsr:
        out = regress_global(out)
    if cfg.zscore:
        out = zscore(out)
    return out


def roi_means(bold_path: str, atlas_img, dtype: str = "float32"):
    """Mean time series per parcel, computed directly rather than through a
    masker, so that the parcel-to-column mapping is explicit.

    Returns ``(ts, labels)`` with ``labels`` the positive parcel values in
    ascending order; column ``k`` of ``ts`` belongs to ``labels[k]``.
    """
    import nibabel as nib
    from nilearn.image import resample_to_img

    bold = nib.load(bold_path)
    data = bold.get_fdata(dtype=dtype)
    if data.ndim != 4:
        raise ValueError(f"expected a 4-D BOLD image, got {data.shape}")

    atlas = resample_to_img(atlas_img, bold, interpolation="nearest")
    labels_img = np.asarray(atlas.get_fdata()).astype(int)
    if labels_img.shape != data.shape[:3]:
        raise ValueError("atlas and BOLD grids differ after resampling")

    keep = np.unique(labels_img)
    keep = keep[keep > 0]

    flat_data = data.reshape(-1, data.shape[-1])
    flat_labels = labels_img.reshape(-1)
    out = np.empty((data.shape[-1], keep.size), dtype=np.float64)
    for k, value in enumerate(keep):
        out[:, k] = flat_data[flat_labels == value].mean(axis=0)
    return out, keep


def resolve_bold(root: str, subject: str, task: str, run: str) -> str:
    """Build the BIDS path and refuse the duplicate-download trap.

    macOS appends `` 2`` to a second copy of the same file; the name still looks
    like a BOLD image, ``nibabel`` fails on it, and the error points at the wrong
    place. Failing here instead saves an hour.
    """
    import os

    folder = os.path.join(root, f"sub-{subject}", "func")
    stem = f"sub-{subject}_task-{task}_run-{run}_bold"
    for suffix in (".nii.gz", ".nii"):
        candidate = os.path.join(folder, stem + suffix)
        if os.path.exists(candidate):
            return candidate
    near = [f for f in sorted(os.listdir(folder)) if stem in f] if os.path.isdir(folder) else []
    raise FileNotFoundError(
        f"no BOLD for sub-{subject} task-{task} run-{run} under {folder}; "
        f"names containing the stem: {near}. A trailing ' 2' means a duplicate "
        f"download, not a second run."
    )


def load_events(events_tsv: str):
    """Read a BIDS events file. Returns a list of ``(onset_s, duration_s)``."""
    import csv

    blocks = []
    with open(events_tsv, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if not row.get("onset"):
                continue
            on = float(row["onset"])
            dur = float(row.get("duration") or 0.0)
            if dur <= 0:
                continue
            blocks.append((on, on + dur))
    return blocks


def events_to_windows(blocks, t_r: float, window_tr: int, step_tr: int, n_time: int):
    """Window indices touched by any event block.

    Clipped at both ends; an event running past the last complete window is
    dropped rather than wrapping to a negative index.
    """
    n_windows = max(0, (n_time - window_tr) // step_tr + 1)
    covered = set()
    for onset, offset in blocks:
        lo = int(np.floor(onset / t_r))
        hi = int(np.ceil(offset / t_r)) - 1
        for w in range(n_windows):
            start = w * step_tr
            stop = start + window_tr - 1
            if start <= hi and stop >= lo:
                covered.add(w)
    return sorted(covered)


def read_repetition_time(bold_path: str, default: float = None) -> float:
    """Repetition time from the BIDS sidecar, falling back to ``default``.

    Guessing a TR is a silent way to filter the wrong band: the windowing is in
    TR units and unaffected, but the band-pass is in hertz.
    """
    import json
    import os

    for suffix in ("_bold.nii.gz", "_bold.nii"):
        if bold_path.endswith(suffix):
            sidecar = bold_path[: -len(suffix)] + "_bold.json"
            break
    else:
        sidecar = os.path.splitext(bold_path)[0] + ".json"

    if os.path.exists(sidecar):
        with open(sidecar, "r", encoding="utf-8") as handle:
            meta = json.load(handle)
        for key in ("RepetitionTime", "RepetitionTimeSeconds"):
            if key in meta:
                return float(meta[key])
    if default is None:
        raise ValueError(
            f"no RepetitionTime in {sidecar}; pass --tr explicitly rather than "
            f"letting a default decide the filter band"
        )
    return float(default)
