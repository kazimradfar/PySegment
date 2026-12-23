"""Validation of the dosimetry chain on two real patients: Lu-177 DOTATATE, four quantitative SPECT/CT scans each (SNMMI
dosimetry challenge data; University of Michigan, Deep Blue Data). Only numbers are written, never images.

Data (research use only, not part of this repository), one folder:
  <data>/spect/patient_4, patient_6   10.7302/0n8e-rz46   SPECT_Cts/scan<k>/spect and /ct
  <data>/voi/patient_4, patient_6     10.7302/vhrh-qg23   VOI/Scan<k>/RTstructs and /Masks
  <data>/tia/patient_4, patient_6     10.7302/9nct-bk44   TIA (time-integrated activity map made with MIM)

A. Contours: masks from the RTSTRUCT files against the masks made by MIM from the same contours, and the volumes against
   the published means (Brosch-Lenz et al., J Nucl Med 2023;64:1109; their liver is without the lesions).
B. Time-integrated activity per mL: mean of each VOI on every scan (its own contours), every kinetic method, against the
   mean of the MIM map in the VOI of scan 1. MIM registers the scans and fits every voxel: an independent
   calculation, not a ground truth.
C. Absorbed dose against the participants of the challenge (task 4: the same scans and contours).

  python tools/validate_snmmi_patients.py --data <data>
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rsw import APP_VERSION, dosimetry as ds, io, rtstruct  # noqa: E402
from rsw.suv import read_dicom_series  # noqa: E402

OUT = ROOT / "validation" / "snmmi_patients"
PUBLISHED = {(4, "liver"): 1959, (4, "spleen"): 247, (4, "kidneys"): 467, (4, "lesion1"): 107, (4, "lesion2"): 3,
             (6, "liver"): 1693, (6, "kidneys"): 229, (6, "lesion1"): 11, (6, "lesion2"): 3, (6, "lesion3"): 68, (6, "lesion4"): 22}

# Task 4 of the challenge (all SPECT/CT scans, contours given: what is done here): first quartile, median and third
# quartile of the absorbed doses (Gy) of the participants. Brosch-Lenz et al., J Nucl Med 2023;64:1109, supplemental
# table 1 (CC BY 4.0).
TASK4 = {(4, "liver"): (1.42, 2.10, 2.61), (4, "spleen"): (3.14, 3.50, 5.21), (4, "rtkidney"): (2.56, 2.67, 3.45),
         (4, "ltkidney"): (2.60, 2.80, 3.70), (4, "lesion1"): (19.12, 21.00, 25.06), (4, "lesion2"): (29.95, 40.09, 47.06),
         (6, "liver"): (1.58, 1.65, 1.87), (6, "rtkidney"): (4.49, 5.09, 5.59), (6, "ltkidney"): (3.35, 3.60, 4.26),
         (6, "lesion1"): (2.80, 3.27, 3.60), (6, "lesion2"): (25.13, 35.93, 42.09), (6, "lesion3"): (2.86, 3.17, 3.44),
         (6, "lesion4"): (3.48, 4.14, 4.50)}


def find(root: Path, patient: int, *tail) -> Path:
    """The folder .../<tail> of a patient, at any depth below root/patient_<n>."""
    hits = [p for p in (root / f"patient_{patient}").rglob(tail[0]) if p.joinpath(*tail[1:]).exists()]
    if not hits:
        raise FileNotFoundError(f"{'/'.join(tail)} of patient {patient} not found below {root}")
    return hits[0].joinpath(*tail[1:])


def structures(voi: Path):
    for group in ("Lesions", "Organs"):
        for s in rtstruct.read_structures(next((voi / "RTstructs" / group).glob("*.dcm"))):
            yield group, s.name.split(" ")[0], s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    data = ap.parse_args().data
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    e, _ = ds.energy_per_decay(ds.ISOTOPES["Lu-177"])
    per_g = ds.dose_local_deposition_gy(1.0, 1.0, e)                                  # Gy per MBq h/g, density 1
    masks, points, tia, scans = [], [], [], []
    for p in (4, 6):
        ref = {}
        for k in (1, 2, 3, 4):
            v = io.load_volume(find(data / "spect", p, "SPECT_Cts", f"scan{k}", "spect"))
            scans.append({"patient": p, "scan": k, "hours": v.info["hours_after_administration"],
                          "decay_reference_in_file": v.info["decay_reference"], "factor_applied": v.info.get("decay_undone", 1.0)})
            voi = find(data / "voi", p, "VOI", f"Scan{k}")
            for group, name, s in structures(voi):
                m = rtstruct.rasterize(s, v.geometry) > 0
                img, _ = read_dicom_series(voi / "Masks" / group / name)
                a = sitk.GetArrayFromImage(img) > 0
                touched = rtstruct.coverage(s, v.geometry) > 0
                ml = v.geometry.voxel_ml
                masks.append({"patient": p, "scan": k, "target": name, "contour_ml": rtstruct.contour_volume_ml(s),
                              "mask_ml": m.sum() * ml, "mim_mask_ml": a.sum() * ml, "ours_inside_mim": not (m & ~a).any(),
                              "dice_touched_voxels_vs_mim": 2 * (touched & a).sum() / (touched.sum() + a.sum())})
                points.append({"patient": p, "scan": k, "target": name, "hours": v.info["hours_after_administration"],
                               "MBq_per_ml": float(v.array[m].mean()) / 1e6, "as_stored": float(v.array[m].mean()) / 1e6 / v.info.get("decay_undone", 1.0)})
                if k == 1:
                    ref[name] = m
        img, _ = read_dicom_series(find(data / "tia", p, "TIA"))
        mim = sitk.GetArrayFromImage(img)
        for name, m in ref.items():
            q = pd.DataFrame([x for x in points if x["patient"] == p and x["target"] == name]).sort_values("hours")
            r0 = float(mim[m].mean()) / 3600 / 1e6                                    # Bq s/mL -> MBq h/mL
            row = {"patient": p, "target": name, "volume_ml": np.mean([x["mask_ml"] for x in masks if x["patient"] == p and x["target"] == name]),
                   "dose_mim_Gy": r0 * per_g}
            row["dose_monoexp_Gy"] = ds.time_integrated_activity(q.hours, q.MBq_per_ml, "monoexp", 159.53)["tia_MBq_h"] * per_g
            for method in ds.METHODS:
                r = ds.time_integrated_activity(q.hours, q.MBq_per_ml, method, 159.53)
                row[f"{method}_pct"] = 100 * (r["tia_MBq_h"] / r0 - 1)
                if method == "peak_monoexp":
                    row["dose_Gy"], row["t_eff_h"] = r["tia_MBq_h"] * per_g, r["t_eff_h"]
            raw = ds.time_integrated_activity(q.hours, q.as_stored, "trapezoid_effective", 159.53)["tia_MBq_h"]
            row["decay_reference_ignored_pct"] = 100 * (raw / r0 - 1)
            tia.append(row)
    masks, tia = pd.DataFrame(masks), pd.DataFrame(tia)
    vol = masks.groupby(["patient", "target"], sort=False).contour_ml.mean()
    rows = []
    for (p, t), pub in PUBLISHED.items():
        ours = vol[p, "ltkidney"] + vol[p, "rtkidney"] if t == "kidneys" else vol[p, t]
        if t == "liver":                                                               # published liver: without the liver lesions
            ours -= vol[p, "lesion1"] + vol[p, "lesion2"]
        rows.append({"patient": p, "target": t, "published_ml": pub, "pysegment_ml": ours})
    volumes = pd.DataFrame(rows)
    rows = []
    for (p, t), (q1, med, q3) in TASK4.items():
        r = tia[(tia.patient == p) & (tia.target == t)].iloc[0]
        d = r.dose_Gy
        row = {"patient": p, "target": t, "volume_ml": r.volume_ml, "dose_Gy": d, "dose_monoexp_Gy": r.dose_monoexp_Gy, "participants_q1": q1,
               "participants_median": med, "participants_q3": q3, "difference_to_median_pct": 100 * (d / med - 1),
               "monoexp_to_median_pct": 100 * (r.dose_monoexp_Gy / med - 1), "inside_quartiles": q1 <= d <= q3}
        if t == "liver":                                     # some participants took the liver without its lesions
            les = tia[(tia.patient == p) & tia.target.isin(["lesion1", "lesion2"])]
            row["dose_without_lesions_Gy"] = (d * r.volume_ml - (les.dose_Gy * les.volume_ml).sum()) / (r.volume_ml - les.volume_ml.sum())
        rows.append(row)
    task4 = pd.DataFrame(rows)
    task4.round(3).to_csv(OUT / "dose_vs_participants.csv", index=False)
    masks.round(4).to_csv(OUT / "masks_vs_mim.csv", index=False)
    volumes.round(1).to_csv(OUT / "volumes_vs_published.csv", index=False)
    tia.round(3).to_csv(OUT / "tia_vs_mim.csv", index=False)
    pd.DataFrame(scans).round(4).to_csv(OUT / "scans.csv", index=False)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    big = tia[tia.volume_ml >= 3.5]
    info = {"version": APP_VERSION, "commit": commit, "all_masks_inside_mim": bool(masks.ours_inside_mim.all()),
            "min_dice_touched_vs_mim": float(masks.dice_touched_voxels_vs_mim.min()),
            "task4": {"inside_quartiles": f"{int(task4.inside_quartiles.sum())} of {len(task4)}",
                      "largest_difference_to_median_pct": float(task4.difference_to_median_pct.abs().max()),
                      "monoexp_largest_difference_pct": float(task4.monoexp_to_median_pct.abs().max())},
            "targets_from_11_ml": {m: {"mean_abs_pct": float(big[f"{m}_pct"].abs().mean()), "max_abs_pct": float(big[f"{m}_pct"].abs().max())}
                                   for m in ds.METHODS}}
    (OUT / "summary.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    with pd.option_context("display.width", 260, "display.max_columns", 30):
        print(pd.DataFrame(scans).round(2), "\n\n", volumes.round(1), "\n\n", tia.round(1), "\n\n", task4.round(2), "\n\n", json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
