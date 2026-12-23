"""Partial-volume correction of ROI means with the geometric transfer matrix (GTM). No Qt here.

The limited resolution of PET and SPECT spreads the activity of a small lesion over its surroundings, so the mean in
its ROI is too low (spill-out), and activity from the neighbourhood enters it (spill-in). When the resolution is known
(a Gaussian of the given FWHM), the measured mean of ROI i is

    m_i = sum_j  W_ij * t_j ,      W_ij = mean over ROI i of the mask of region j blurred with the resolution

with t_j the true mean of region j. The linear system is solved for t (Rousset, Ma, Evans, J Nucl Med 1998;39:904-911).
Regions here: the target, every other given ROI, and the background (everything else). The background value is measured
in a shell around the target, so it is local.

Regions may be given as the covered fraction of every voxel (0 to 1, from contours) instead of whole voxels: for a
lesion of about 1 mL on 5 mm voxels this removes most of the error that comes from the voxel grid. The signal of the
target is taken from a zone that reaches half a FWHM (at least one voxel) beyond its outline, because much of the
activity of a small lesion appears there; this makes the total activity (corrected mean x volume) robust.

Assumptions, to be stated with every result: the activity is uniform inside each region, the ROI has the true outline
(from CT, or contours: NOT a threshold on the blurred image itself), and the resolution is the same everywhere and
known (measured with a phantom for the same isotope, collimator and reconstruction).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

FWHM_TO_SIGMA = 1.0 / 2.354820045
LOW_RECOVERY = 0.4        # below this the correction factor is above 2.5 and small errors are multiplied


def _blur(a: np.ndarray, fwhm_mm: float, spacing_zyx) -> np.ndarray:
    """Gaussian blurring in Fourier space (exact also when sigma is below one voxel), edges continued outwards."""
    sigma = [fwhm_mm * FWHM_TO_SIGMA / s for s in spacing_zyx]
    pad = [(int(np.ceil(4 * x)) + 1,) * 2 for x in sigma]
    u = np.pad(a.astype(np.float64), pad, mode="edge")
    f = np.fft.ifftn(ndimage.fourier_gaussian(np.fft.fftn(u), sigma)).real
    return f[tuple(slice(p, -p) for p, _ in pad)]


def _box(region: np.ndarray, margin_mm: float, spacing_zyx) -> tuple:
    idx = np.argwhere(region)
    n = [int(np.ceil(margin_mm / s)) for s in spacing_zyx]
    return tuple(slice(max(int(lo) - k, 0), min(int(hi) + k + 1, dim))
                 for lo, hi, k, dim in zip(idx.min(axis=0), idx.max(axis=0), n, region.shape))


def _core(cov: np.ndarray) -> np.ndarray:
    """Voxels that stand for a region: covered by at least one half, else the voxel covered most."""
    c = cov >= 0.5
    return c if c.any() else (cov >= cov.max()) & (cov > 0)


def gtm_mean(image: np.ndarray, target: np.ndarray, spacing_zyx, fwhm_mm: float, others: list | None = None) -> dict:
    """Corrected mean of ``target`` in ``image``. ``target`` and ``others`` (neighbouring regions with their own activity)
    are masks or covered fractions; what already belongs to an earlier region is not counted twice.
    Returns mean (measured in the voxels of the target), corrected, volume_ml (of the target; corrected x volume is its
    total activity), recovery (share of the target's own signal seen in its voxels), background and notes."""
    target = np.asarray(target, np.float64)
    if not (target > 0).any():
        raise ValueError("the ROI is empty")
    if not fwhm_mm > 0:
        raise ValueError("the resolution (FWHM) must be above zero")
    sl = _box(target > 0, 4.0 * fwhm_mm, spacing_zyx)                # what lies further away does not reach the target
    img, tgt = np.asarray(image[sl], np.float64), target[sl]
    core = _core(tgt)
    dist = ndimage.distance_transform_edt(~core, sampling=spacing_zyx)          # mm to the target
    regions, cores, taken = [tgt], [core], tgt.copy()
    for o in others or []:
        o = np.asarray(o, np.float64)[sl]
        r = np.minimum(o, 1.0 - taken)
        if not (r > 0.01).any():
            continue
        # another outline of the same lesion is not a neighbour: its thin rim could not be separated from the target
        same = 2 * np.minimum(o, tgt).sum() > tgt.sum() and not ((r > 0.5) & (dist > 0.5 * fwhm_mm)).any()
        if not same:
            regions.append(r)
            cores.append(_core(r) & ~core)
            taken += r
    keep = [i for i, c in enumerate(cores) if c.any()]
    regions, cores = [regions[i] for i in keep], [cores[i] for i in keep]
    notes = []
    reach = max(0.5 * fwhm_mm, 1.001 * max(spacing_zyx))
    foreign = np.any(cores[1:], axis=0) if len(cores) > 1 else np.zeros(core.shape, bool)
    zone = (dist <= reach) & ~foreign
    shell = (dist > reach) & (dist <= max(2.0 * fwhm_mm, 2.0 * reach)) & (taken < 0.01)     # the local background
    blurred = [_blur(r, fwhm_mm, spacing_zyx) for r in regions]
    where = [zone] + cores[1:]
    if shell.any():
        blurred.append(1.0 - sum(blurred))                           # the background is everything that is not a region
        where.append(shell)
    else:
        notes.append("no background around the ROI: background taken as zero")
    w = np.array([[float(b[r].mean()) for b in blurred] for r in where])
    m = np.array([float(img[r].mean()) for r in where])
    if np.linalg.cond(w) > 1e3:
        raise ValueError("the regions cannot be separated at this resolution")
    t = np.linalg.solve(w, m)
    rec = float(blurred[0][core].mean())
    if rec < LOW_RECOVERY:
        notes.append(f"recovery only {100 * rec:.0f} %: the correction is large and uncertain")
    corrected = float(t[0])
    if corrected < 0:
        notes.append("negative result set to zero: check the ROI and the resolution")
        corrected = 0.0
    return {"mean": float(img[core].mean()), "corrected": corrected, "recovery": rec,
            "volume_ml": float(target.sum() * np.prod(spacing_zyx) / 1000.0),
            "background": float(t[-1]) if shell.any() else 0.0, "notes": notes}


def gtm_range(image, target, spacing_zyx, fwhm_mm: float, others=None, delta_mm: float = 1.0) -> dict:
    """gtm_mean plus the result for a resolution ``delta_mm`` better and worse (corrected_low, corrected_high):
    how much an error of the assumed resolution matters for this ROI."""
    r = gtm_mean(image, target, spacing_zyx, fwhm_mm, others)
    ends = []
    for f in (fwhm_mm - delta_mm, fwhm_mm + delta_mm):
        if f > 0:
            try:
                ends.append(gtm_mean(image, target, spacing_zyx, f, others)["corrected"])
            except ValueError:
                pass
    r["corrected_low"], r["corrected_high"] = min(ends + [r["corrected"]]), max(ends + [r["corrected"]])
    return r
