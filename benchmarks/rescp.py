"""Read the pinned ResCP forecast caches without importing its training code."""

import hashlib
import io
import json
from pathlib import Path
from time import sleep
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np


REVISION = "1d8e560b77890ee1fc7acad591d33b7b3e4b694f"
SOURCE = f"https://raw.githubusercontent.com/RobertoNeglia/reservoir-conformal-prediction/{REVISION}"
CONFIG = Path(__file__).resolve().parents[1] / "configs" / "scenarios.json"
SCENARIOS = json.loads(CONFIG.read_text(encoding="utf-8"))


def _download(path):
    for attempt in range(3):
        try:
            with urlopen(f"{SOURCE}/{path}", timeout=60) as response:
                return response.read()
        except HTTPError as exc:
            if exc.code not in (502, 503, 504) or attempt == 2:
                raise
            sleep(2 ** attempt)


def _read(spec, filename, root):
    path = f"{spec['directory']}/{filename}"
    if root is None:
        data = _download(path)
    else:
        data = (Path(root) / path).read_bytes()
    if hashlib.sha256(data).hexdigest() != spec["sha256"][filename]:
        raise ValueError(f"Checksum mismatch for {path}. Use ResCP revision {REVISION}.")
    return io.BytesIO(data)


def _columns(group):
    # Each stored frame has one numeric block, with one column per series.
    names = group["block0_items_level0"][:][group["block0_items_label0"][:]]
    return np.char.upper(names.astype(str))


def _split(indices, spec):
    """Retain one-step windows with both an input and a delayed target."""
    positions = indices["valid_input_indices"]
    targets = indices["valid_target_indices"]
    if not np.array_equal(positions, targets) or np.any(np.diff(positions) <= 0):
        raise ValueError("Expected aligned, strictly increasing cache indices.")

    def eligible(rows):
        has_input = np.isin(rows, positions)
        has_target = np.isin(rows + 1 + spec["delay"], targets)
        return rows[has_input & has_target]

    calibration = eligible(indices["calib_indices"])
    test = eligible(indices["test_indices"])
    offset = spec["offset"]
    if (len(calibration) < 2 or calibration[1] != offset
            or len(test) != spec["test_steps"]
            or test[0] != offset + spec["test_start"]
            or test[-1] + 1 != offset + spec["test_stop"]):
        raise ValueError("The upstream split differs from the configured window.")
    score = np.zeros(spec["test_stop"], dtype=bool)
    score[test - offset] = True
    return positions - offset, score


def load_scenario(spec, root=None):
    """Return signed errors, valid targets and test membership on the full timeline."""
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError("Install pip dependencies from benchmarks/requirements.txt.") from exc

    with np.load(_read(spec, "indices.npz", root), allow_pickle=False) as indices:
        positions, score = _split(indices, spec)

    with h5py.File(_read(spec, "residuals.h5", root), "r") as store:
        inputs, masks = store["input"], store["target_mask"]
        names = _columns(inputs)
        if (not np.array_equal(names, _columns(masks))
                or not np.array_equal(inputs["axis1"][:], masks["axis1"][:])):
            raise ValueError("Residuals and masks must share series and timestamps.")
        # Stable series order matters for the 60,000-row quantile fit.
        order = np.argsort(names)
        values = inputs["block0_values"][:, :][:, order]
        observed = masks["block0_values"][:, :][:, order].astype(bool)

    if values.shape != (len(positions), spec["series"]) or observed.shape != values.shape:
        raise ValueError("Unexpected dimensions in the forecast cache.")

    # Gaps retain their time slots, with zero errors and no valid targets.
    errors = np.zeros((spec["test_stop"], spec["series"]), dtype=np.float32)
    valid = np.zeros_like(errors, dtype=bool)
    use = (positions >= 0) & (positions < len(errors))
    rows = positions[use]
    finite = np.isfinite(values[use])
    errors[rows] = np.where(finite, values[use], 0.0)
    valid[rows] = finite & (observed[use] | (rows[:, None] < spec["warm"]))
    if np.any(valid[spec["test_start"]:] & ~score[spec["test_start"]:, None]):
        raise ValueError("Valid observations outside the designated test indices.")
    return errors, valid, score
