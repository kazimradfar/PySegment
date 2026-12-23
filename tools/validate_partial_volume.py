"""Validation of the RTSTRUCT import (rsw.rtstruct) and of the partial-volume correction (rsw.pvc). Synthetic data only.

A. RTSTRUCT -> mask: contours of spheres and of a tube (outer and inner contour) with analytically known volumes are
   written as DICOM RTSTRUCT files, read back and rasterised on a CT-like grid (1 x 1 x 3 mm) and a SPECT-like grid
   (4.8 mm). Reference: the exact volume.
B. Partial-volume correction: spheres of 0.3 to 107 mL in a uniform background, image formed on a 1.2 mm grid, blurred
   with a Gaussian (FWHM 12 mm) and averaged to 4.8 mm voxels; 8 positions relative to the voxel grid. ROI from the
   contours (true outline). Reference: the true activity concentration.
   Also: resolution assumed 1 mm too good or too poor, 5 % noise, the outline 1 mm too small or too large
   (activity concentration and total activity), and two lesions 6 mm apart.
C. Whole chain: a Lu-177 patient model with four scans (4, 24, 96, 120 h): activity from the ROIs, one exponential,
   local deposition; dose without and with correction. Reference: the dose of the true activity.

Reproduce (about 2 minutes): python tools/validate_partial_volume.py
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rsw import APP_VERSION, dosimetry as ds, measure, pvc, rtstruct  # noqa: E402
from rsw.io import Geometry  # noqa: E402

OUT = ROOT / "validation" / "partial_volume"
FINE, VOX, FWHM = 1.2, 4.8, 12.0
K = int(round(VOX / FINE))


def circle(cx, cy, r, n=180):
    a = 2 * np.pi * np.arange(n) / n
    r = r * np.sqrt(2 * np.pi / n / np.sin(2 * np.pi / n))            # polygon with the area of the circle
    return np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)])


def sphere_contours(c, r, dz):
    """Axial contours of a sphere every ``dz`` mm; each circle has the mean area of the sphere in its slab."""
    out = []
    for z in np.arange(np.floor((c[2] - r) / dz) * dz, c[2] + r + dz, dz):
        lo, hi = np.clip([z - dz / 2 - c[2], z + dz / 2 - c[2]], -r, r)
        area = np.pi * (r * r * (hi - lo) - (hi ** 3 - lo ** 3) / 3) / dz
        if area > 0.5:
            out.append((z, circle(c[0], c[1], np.sqrt(area / np.pi))))
    return out


def write_rtstruct(path, structures: dict):
    """Minimal RTSTRUCT file: {name: [(z, points[n, 2]), ...]}."""
    from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.481.3"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    d = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    d.SOPClassUID, d.SOPInstanceUID = meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID
    d.Modality, d.PatientName, d.PatientID = "RTSTRUCT", "SYNTHETIC", "SYNTHETIC"
    d.StudyInstanceUID, d.SeriesInstanceUID, d.StructureSetLabel = generate_uid(), generate_uid(), "synthetic"
    frame, rois, cons = generate_uid(), [], []
    for n, (name, contours) in enumerate(structures.items(), 1):
        r = Dataset()
        r.ROINumber, r.ROIName, r.ReferencedFrameOfReferenceUID, r.ROIGenerationAlgorithm = n, name, frame, "MANUAL"
        rois.append(r)
        c = Dataset()
        c.ReferencedROINumber, c.ROIDisplayColor, seq = n, [255, 0, 0], []
        for z, p in contours:
            k = Dataset()
            k.ContourGeometricType, k.NumberOfContourPoints = "CLOSED_PLANAR", len(p)
            k.ContourData = [f"{v:.3f}" for q in p for v in (q[0], q[1], z)]
            seq.append(k)
        c.ContourSequence = seq
        cons.append(c)
    d.StructureSetROISequence, d.ROIContourSequence = rois, cons
    d.save_as(path, enforce_file_format=True)
    return Path(path)


def radius(ml):
    return (3000.0 * ml / (4 * np.pi)) ** (1 / 3)


def part_a(tmp: Path) -> pd.DataFrame:
    c = (101.3, 99.1, 100.7)
    st, true = {}, {}
    for ml in (0.5, 3.0, 11.0, 107.0):
        st[f"sphere {ml:g} mL"], true[f"sphere {ml:g} mL"] = sphere_contours(c, radius(ml), 3.0), ml
    zs = np.arange(70.5, 130, 3.0)
    st["tube (hole)"] = [q for z in zs for q in ((z, circle(c[0], c[1], 30.0)), (z, circle(c[0], c[1], 15.0)))]
    true["tube (hole)"] = np.pi * (30 ** 2 - 15 ** 2) * 3.0 * len(zs) / 1000
    f = write_rtstruct(tmp / "rs.dcm", st)
    grids = {"CT 1x1x3 mm": Geometry((200, 200, 67), (1.0, 1.0, 3.0), (0.0, 0.0, 0.0), (1, 0, 0, 0, 1, 0, 0, 0, 1)),
             "SPECT 4.8 mm": Geometry((42, 42, 42), (4.8,) * 3, (0.0, 0.0, 0.0), (1, 0, 0, 0, 1, 0, 0, 0, 1))}
    rows = []
    for s in rtstruct.read_structures(f):
        row = {"structure": s.name, "true_ml": true[s.name], "contour_volume_ml": rtstruct.contour_volume_ml(s)}
        for g, geo in grids.items():
            row[f"mask_{g}_ml"] = float(rtstruct.rasterize(s, geo).sum()) * geo.voxel_ml
        rows.append(row)
    return pd.DataFrame(rows)


def _sphere_fraction(ax, c, r):
    """Covered fraction of the fine voxels by a sphere (edge voxels sampled 6 x 6 x 6), so its volume is exact."""
    z, y, x = np.meshgrid(ax, ax, ax, indexing="ij", sparse=True)
    d = np.sqrt((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2)
    f = (d <= r - 1.1).astype(np.float32)
    edge = np.abs(d - r) < 1.1
    i, off, hits = np.argwhere(edge), ((np.arange(6) + 0.5) / 6 - 0.5) * FINE, 0
    for a in off:
        for b in off:
            for e in off:
                hits = hits + ((ax[i[:, 0]] + a - c[2]) ** 2 + (ax[i[:, 1]] + b - c[1]) ** 2 + (ax[i[:, 2]] + e - c[0]) ** 2 <= r * r)
    f[edge] = hits / 216.0
    return f


def image_of(spheres, bg, n=40, fwhm=FWHM):
    """Blurred image on the coarse grid. spheres: [(centre mm, radius mm, value)]; formed on the 1.2 mm grid."""
    ax = (np.arange(n * K) + 0.5) * FINE - VOX / 2                         # fine voxel centres, coarse voxel 0 at 0 mm
    a = np.full((n * K,) * 3, float(bg), np.float32)
    for c, r, v in spheres:
        a += (v - bg) * _sphere_fraction(ax, c, r)
    a = ndimage.gaussian_filter(a, fwhm * pvc.FWHM_TO_SIGMA / FINE, mode="nearest")
    return a.reshape(n, K, n, K, n, K).mean(axis=(1, 3, 5))


def sphere_cover(c, r, n=40):
    """Covered fraction of the SPECT voxels, from contours every 1 mm."""
    geo = Geometry((n,) * 3, (VOX,) * 3, (0.0,) * 3, (1, 0, 0, 0, 1, 0, 0, 0, 1))
    return rtstruct.coverage(rtstruct.Structure(1, "s", sphere_contours(c, r, 1.0)), geo)


def sphere_mask(c, r, n=40):
    return sphere_cover(c, r, n) >= 0.5


def part_b() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rng, sp = np.random.default_rng(7), (VOX,) * 3
    shifts = [(i * 1.2, j * 1.2, k * 1.2) for i in (0, 2) for j in (0, 2) for k in (0, 2)]
    pct = lambda v: 100 * float(np.mean(v))                               # noqa: E731
    rows, outline = [], []
    for ml in (0.3, 0.5, 1.0, 1.5, 3.0, 5.6, 11.0, 26.5, 107.0):
        r = radius(ml)
        res = {k: [] for k in ("unc", "vox", "cor", "good", "poor", "noise", "rec", "c-", "c+", "a-", "a+")}
        for s in shifts:
            c = tuple(19 * VOX + 0.6 + v for v in s)
            img, cov = image_of([(c, r, 20.0)], 1.0), sphere_cover(c, r)
            g = pvc.gtm_mean(img, cov, sp, FWHM)
            res["unc"].append(g["mean"] / 20 - 1)
            res["cor"].append(g["corrected"] / 20 - 1)
            res["rec"].append(g["recovery"])
            if (cov >= 0.5).any():                                        # the same ROI as whole voxels (drawn by hand)
                res["vox"].append(pvc.gtm_mean(img, cov >= 0.5, sp, FWHM)["corrected"] / 20 - 1)
            res["good"].append(pvc.gtm_mean(img, cov, sp, FWHM - 1)["corrected"] / 20 - 1)
            res["poor"].append(pvc.gtm_mean(img, cov, sp, FWHM + 1)["corrected"] / 20 - 1)
            for sign, d in (("-", -1.0), ("+", 1.0)):                     # outline 1 mm too small / too large
                q = pvc.gtm_mean(img, sphere_cover(c, r + d), sp, FWHM)
                res["c" + sign].append(q["corrected"] / 20 - 1)
                res["a" + sign].append(q["corrected"] * q["volume_ml"] / (20 * ml) - 1)
            for _ in range(8):                                            # correlated noise like a reconstructed image
                n = ndimage.gaussian_filter(rng.standard_normal(img.shape), 1.0)
                res["noise"].append(pvc.gtm_mean(img * (1 + 0.05 * n / n.std()), cov, sp, FWHM)["corrected"] / 20 - 1)
        rows.append({"volume_ml": ml, "diameter_mm": 2 * r, "recovery": np.mean(res["rec"]),
                     "error_uncorrected_pct": pct(res["unc"]), "error_corrected_pct": pct(res["cor"]),
                     "worst_position_pct": 100 * max(res["cor"], key=abs),
                     "worst_position_whole_voxels_pct": 100 * max(res["vox"], key=abs) if res["vox"] else np.nan,
                     "fwhm_minus1_pct": pct(res["good"]), "fwhm_plus1_pct": pct(res["poor"]),
                     "sd_noise5_pct": 100 * float(np.std(res["noise"]))})
        lo, hi = ds.outline_effect(ml)
        outline.append({"volume_ml": ml, "mass_minus1mm_pct": 100 * lo, "mass_plus1mm_pct": 100 * hi,
                        "concentration_minus1mm_pct": pct(res["c-"]), "concentration_plus1mm_pct": pct(res["c+"]),
                        "total_activity_minus1mm_pct": pct(res["a-"]), "total_activity_plus1mm_pct": pct(res["a+"])})
    # two lesions of 5.6 mL, 6 mm apart, 20 and 60: neighbour given or not
    r = radius(5.6)
    c1 = (19 * VOX, 19 * VOX, 19 * VOX)
    c2 = (c1[0] + 2 * r + 6, c1[1], c1[2])
    img = image_of([(c1, r, 20.0), (c2, r, 60.0)], 1.0)
    m1, m2 = sphere_cover(c1, r), sphere_cover(c2, r)
    g0, g1 = pvc.gtm_mean(img, m1, sp, FWHM), pvc.gtm_mean(img, m1, sp, FWHM, [m2])
    two = {"uncorrected_pct": 100 * (g0["mean"] / 20 - 1), "corrected_neighbour_not_given_pct": 100 * (g0["corrected"] / 20 - 1),
           "corrected_neighbour_given_pct": 100 * (g1["corrected"] / 20 - 1)}
    return pd.DataFrame(rows), pd.DataFrame(outline), two


def part_c() -> pd.DataFrame:
    """Four scans; each target in its own field of view (same background curve)."""
    e, _ = ds.energy_per_decay(ds.ISOTOPES["Lu-177"])
    times, sp, rows = (4.0, 24.0, 96.0, 120.0), (VOX,) * 3, []
    for ml, teff in ((0.5, 80.0), (1.0, 80.0), (3.0, 80.0), (11.0, 80.0), (107.0, 80.0), (230.0, 45.0)):
        r, c, pts = radius(ml), tuple(19 * VOX + v for v in (1.1, 2.3, 0.4)), {"off": [], "on": []}
        cov = sphere_cover(c, r)
        m = pvc._core(cov)
        shape = image_of([(c, r, 1.0)], 0.0)
        for t in times:
            img = (4.0e6 * 2 ** (-t / teff)) * shape + (0.02e6 * 2 ** (-t / 40.0)) * (1 - shape)        # Bq/mL
            st = measure.roi_stats(img, m, sp)
            tab = measure.roi_table([{"kind": "roi", "roi": "x", "image": "s", "unit": "BQML", **st}]).iloc[0]
            f = pvc.gtm_mean(img, cov, sp, FWHM)
            for k, act, v in (("off", tab.activity_MBq, tab.volume_ml), ("on", f["corrected"] * f["volume_ml"] / 1e6, f["volume_ml"])):
                pts[k].append({"target": "x", "time_h": t, "activity_MBq": act, "volume_ml": v})
        dose = {k: float(ds.dosimetry_table(p, "monoexp", 159.53, e).dose_Gy[0]) for k, p in pts.items()}
        true = ds.dose_local_deposition_gy(4.0 * ml * teff / np.log(2), ml, e)
        rows.append({"volume_ml": ml, "true_dose_Gy": true, "dose_uncorrected_Gy": dose["off"], "dose_corrected_Gy": dose["on"],
                     "error_uncorrected_pct": 100 * (dose["off"] / true - 1), "error_corrected_pct": 100 * (dose["on"] / true - 1)})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        a = part_a(Path(t))
    b, o, two = part_b()
    c = part_c()
    a.round(4).to_csv(OUT / "rtstruct_volumes.csv", index=False)
    b.round(3).to_csv(OUT / "recovery_spheres.csv", index=False)
    o.round(3).to_csv(OUT / "outline_1mm.csv", index=False)
    c.round(3).to_csv(OUT / "dose_chain.csv", index=False)
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    info = {"version": APP_VERSION, "commit": commit, "python": platform.python_version(), "fwhm_mm": FWHM, "voxel_mm": VOX,
            "two_lesions_6mm_apart": two}
    (OUT / "summary.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(a.round(3), "\n\n", b.round(1), "\n\n", o.round(1), "\n\n", two, "\n\n", c.round(2))


if __name__ == "__main__":
    main()
