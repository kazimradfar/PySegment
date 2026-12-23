"""RTSTRUCT contours -> masks, and partial-volume correction (rsw.rtstruct, rsw.pvc). Synthetic data only."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsw import dosimetry as ds, pvc, rtstruct  # noqa: E402
from rsw.io import Geometry, Volume  # noqa: E402
from rsw.session import Session  # noqa: E402
from tools.validate_partial_volume import circle, image_of, radius, sphere_contours, sphere_cover, sphere_mask, write_rtstruct  # noqa: E402

AX = (1, 0, 0, 0, 1, 0, 0, 0, 1)
CT = Geometry((200, 200, 67), (1.0, 1.0, 3.0), (0.0, 0.0, 0.0), AX)


def ball(ml=11.0, c=(101.3, 99.1, 100.7)):
    return sphere_contours(c, radius(ml), 3.0)


# ------------------------------------------------------------------------------------------------ contours
def test_file_roundtrip_volume_and_position(tmp_path):
    f = write_rtstruct(tmp_path / "rs.dcm", {"Lesion 1": ball(), "empty": []})
    assert rtstruct.find_rtstructs(tmp_path) == [f]
    a, b = rtstruct.read_structures(f)
    assert a.name == "Lesion 1" and a.color == (255, 0, 0) and a.frame_uid and not a.problem
    assert b.problem == "no closed contours"
    m = rtstruct.rasterize(a, CT)
    assert m.sum() * CT.voxel_ml == pytest.approx(11.0, rel=0.01)
    assert rtstruct.contour_volume_ml(a) == pytest.approx(11.0, rel=0.005)
    centre = np.argwhere(m).mean(axis=0)[::-1] * CT.spacing
    assert np.allclose(centre, (101.3, 99.1, 100.7), atol=0.3)
    with pytest.raises(ValueError):
        rtstruct.rasterize(b, CT)


def test_inner_contour_is_a_hole():
    s = rtstruct.Structure(1, "tube", [q for z in (30.0, 33.0, 36.0) for q in ((z, circle(100, 100, 30)), (z, circle(100, 100, 15)))])
    m = rtstruct.rasterize(s, CT)
    assert m[11, 100, 100] == 0 and m[11, 100, 122] == 1
    true = np.pi * (30 ** 2 - 15 ** 2) * 9 / 1000
    assert m.sum() * CT.voxel_ml == pytest.approx(true, rel=0.01)
    assert rtstruct.contour_volume_ml(s) == pytest.approx(true, rel=0.005)


def test_gap_between_two_parts_stays_empty():
    s = rtstruct.Structure(1, "two parts", [(z, circle(100, 100, 20)) for z in (30.0, 33.0, 36.0, 60.0, 63.0)])
    m = rtstruct.rasterize(s, CT)
    assert m[12].any() and not m[14:19].any() and m[20].any()


def test_flipped_and_oblique_grid_give_the_same_volume():
    a = np.deg2rad(20)
    d = (np.cos(a), -np.sin(a), 0, np.sin(a), np.cos(a), 0, 0, 0, -1)
    geo = Geometry((120, 120, 90), (2.0, 2.0, 2.0), (30.0, -40.0, 190.0), d)
    s = rtstruct.Structure(1, "s", ball())
    m = rtstruct.rasterize(s, geo)
    assert m.sum() * geo.voxel_ml == pytest.approx(11.0, rel=0.02)
    centre = np.array(geo.reference().TransformContinuousIndexToPhysicalPoint([float(v) for v in np.argwhere(m).mean(axis=0)[::-1]]))
    assert np.allclose(centre, (101.3, 99.1, 100.7), atol=0.4)


def test_structure_outside_the_image_is_empty_and_non_axial_is_refused(tmp_path):
    far = rtstruct.Structure(1, "far", [(z, circle(900, 900, 20)) for z in (30.0, 33.0)])
    assert not rtstruct.rasterize(far, CT).any()
    import pydicom
    f = write_rtstruct(tmp_path / "rs.dcm", {"tilted": ball()})
    d = pydicom.dcmread(f)
    c = d.ROIContourSequence[0].ContourSequence[0]
    v = [float(x) for x in c.ContourData]
    v[2] += 5
    c.ContourData = v
    d.save_as(f)
    assert "not axial" in rtstruct.read_structures(f)[0].problem


def session(frame="1.2.3"):
    img = np.ones((67, 200, 200), np.float32)
    return Session(None, None, [Volume("CT", img, CT, "CT", "HU", info={"frame_uid": frame})])


def test_session_checks_the_frame_of_reference():
    s = session()
    x = rtstruct.Structure(1, "Kidney", ball(), frame_uid="1.2.3")
    r = s.add_structure(x)
    assert r["name"] == "Kidney" and not r["warning"] and r["mask_ml"] == pytest.approx(11.0, rel=0.01)
    other = rtstruct.Structure(2, "Other scan", ball(), frame_uid="9.9.9")
    with pytest.raises(ValueError, match="another scan"):
        s.add_structure(other)
    assert "Other scan" not in s.rois
    assert s.add_structure(other, force=True)["warning"]
    assert "cannot be checked" in session("").add_structure(other)["warning"]
    s.add_structure(x, as_mask=True)
    assert s.layers["Kidney"].array.sum() == s.rois["Kidney"].array.sum() and not s.layers["Kidney"].saved


def test_structure_smaller_than_a_voxel_and_coverage_after_editing():
    img = np.ones((42, 42, 42), np.float32)
    g = Geometry((42, 42, 42), (4.8,) * 3, (0.0,) * 3, AX)
    s = Session(None, None, [Volume("SPECT", img, g, "SPECT", "BQML")])
    n = s.add_structure(rtstruct.Structure(1, "tiny", sphere_contours((98.4, 98.4, 98.4), radius(0.05), 1.0)))["name"]
    roi = s.rois[n]
    assert 1 <= (roi.array > 0).sum() <= 8 and roi.coverage.sum() * g.voxel_ml == pytest.approx(0.05, rel=0.15)
    assert s.roi_partial_volume(n, 12.0)["volume_ml"] == pytest.approx(0.05, rel=0.15)
    region = np.zeros(s.shape, bool)
    region[5:8, 5:8, 5:8] = True
    s.edit_roi(n, region, "add")
    assert roi.coverage is None                                                          # edited: whole voxels


def test_contours_follow_a_registered_image():
    import SimpleITK as sitk
    s = session("ref")
    s.native["SPECT"] = Volume("SPECT", np.ones((67, 200, 200), np.float32), CT, "SPECT", "counts", info={"frame_uid": "mov"})
    s.set_transform("SPECT", sitk.TranslationTransform(3, (10.0, 0.0, 0.0)))        # reference point p -> p + 10 mm in SPECT
    n = s.add_structure(rtstruct.Structure(1, "L", ball(), frame_uid="mov"))["name"]
    centre = np.array(s.roi_details(n)[0]["centre_mm_LPS"])
    assert np.allclose(centre, (91.3, 99.1, 100.7), atol=1.6)


# ------------------------------------------------------------------------------------------------ partial volume
SP, C = (4.8,) * 3, (92.0, 90.5, 91.4)


@pytest.mark.parametrize("ml, tol", [(3.0, 0.03), (11.0, 0.02), (107.0, 0.02)])
def test_correction_recovers_the_true_activity(ml, tol):
    img, m = image_of([(C, radius(ml), 20.0)], 1.0), sphere_cover(C, radius(ml))
    g = pvc.gtm_range(img, m, SP, 12.0)
    assert g["mean"] < 0.85 * 20 and g["corrected"] == pytest.approx(20.0, rel=tol)
    assert g["background"] == pytest.approx(1.0, abs=0.15)
    assert g["corrected_low"] < g["corrected"] < g["corrected_high"]
    assert ("uncertain" in " ".join(g["notes"])) == (g["recovery"] < pvc.LOW_RECOVERY)


@pytest.mark.parametrize("ml", [0.3, 0.5, 1.0, 1.5])
def test_small_lesion_does_not_depend_on_the_voxel_grid(ml):
    err = []
    for d in (0.0, 1.2, 2.4):
        c = (C[0] + d, C[1], C[2] - d)
        g = pvc.gtm_mean(image_of([(c, radius(ml), 20.0)], 1.0), sphere_cover(c, radius(ml)), SP, 12.0)
        err.append(g["corrected"] / 20 - 1)
        assert g["volume_ml"] == pytest.approx(ml, rel=0.05) and any("uncertain" in n for n in g["notes"])
    assert max(abs(e) for e in err) < 0.08


def test_total_activity_is_robust_against_the_outline():
    ml, r = 1.0, radius(1.0)
    img = image_of([(C, r, 20.0)], 1.0)
    for d in (-1.0, 1.0):
        g = pvc.gtm_mean(img, sphere_cover(C, r + d), SP, 12.0)
        assert abs(g["corrected"] / 20 - 1) > 0.25                                      # concentration: wrong with the outline
        assert g["corrected"] * g["volume_ml"] == pytest.approx(20 * ml, rel=0.12)      # activity: nearly right


def test_uniform_image_is_not_changed_and_scaling_is_linear():
    m = sphere_mask(C, radius(5.6))
    assert pvc.gtm_mean(np.full((40, 40, 40), 7.0), m, SP, 12.0)["corrected"] == pytest.approx(7.0, rel=1e-6)
    img = image_of([(C, radius(5.6), 20.0)], 1.0)
    a, b = pvc.gtm_mean(img, m, SP, 12.0), pvc.gtm_mean(3 * img, m, SP, 12.0)
    assert b["corrected"] == pytest.approx(3 * a["corrected"])


def test_neighbour_must_be_given():
    r = radius(5.6)
    c2 = (C[0] + 2 * r + 6, C[1], C[2])
    img, m1, m2 = image_of([(C, r, 20.0), (c2, r, 60.0)], 1.0), sphere_mask(C, r), sphere_mask(c2, r)
    without, given = (pvc.gtm_mean(img, m1, SP, 12.0, o)["corrected"] for o in (None, [m2]))
    assert abs(given - 20) < abs(without - 20) and given == pytest.approx(20.0, rel=0.05)
    from scipy import ndimage
    twice = pvc.gtm_mean(img, m1, SP, 12.0, [ndimage.binary_dilation(m1), m2])["corrected"]      # same lesion outlined again
    assert twice == pytest.approx(given)


def test_bad_input_is_refused():
    img = np.ones((20, 20, 20))
    with pytest.raises(ValueError):
        pvc.gtm_mean(img, np.zeros(img.shape, bool), SP, 12.0)
    m = np.zeros(img.shape, bool)
    m[10, 10, 10] = True
    with pytest.raises(ValueError):
        pvc.gtm_mean(img, m, SP, 0.0)


def test_size_class_and_note_for_small_lesions():
    def row(ml):
        return ds.dosimetry_table([{"target": "L", "time_h": t, "activity_MBq": a, "volume_ml": ml} for t, a in ((24, 2.0), (96, 1.0))],
                                  "monoexp", 159.53, 0.1479).iloc[0]
    assert [row(v).size_class for v in (0.5, 0.99, 1.0, 2.9, 3.0, 50.0)] == ["activity only"] * 2 + ["uncertain"] * 2 + ["ok"] * 2
    assert "activity" in row(0.5).note and "-49 / +74 %" in row(0.5).note and "small target" not in row(3.0).note
    lo, hi = ds.outline_effect(1.0)
    assert lo == pytest.approx(-0.41, abs=0.01) and hi == pytest.approx(0.57, abs=0.01)


def test_combined_dose_is_energy_over_mass():
    import pandas as pd
    t = pd.DataFrame({"target": ["A", "B", "no mass", "kidney"], "tia_MBq_h": [100.0, 10.0, 5.0, 900.0], "mass_g": [10.0, 0.5, np.nan, 300.0],
                      "dose_Gy": [ds.dose_local_deposition_gy(100, 10, 0.1479), ds.dose_local_deposition_gy(10, 0.5, 0.1479), np.nan, 1.0]})
    r = ds.combined_dose(t, ["A", "B", "no mass"])
    assert r["dose_Gy"] == pytest.approx(ds.dose_local_deposition_gy(110, 10.5, 0.1479)) and r["left_out"] == ["no mass"]
    assert r["mass_g"] == 10.5 and r["tia_MBq_h"] == 110
    with pytest.raises(ValueError):
        ds.combined_dose(t, ["no mass"])


def test_dose_table_reports_the_correction():
    pts = [{"target": "L", "time_h": t, "activity_MBq": a, "volume_ml": 5.0, "pv_factor": f}
           for t, a, f in ((24, 10.0, 2.0), (96, 5.0, 2.0))]
    row = ds.dosimetry_table(pts, "monoexp", 159.53, 0.1479).iloc[0]
    plain = ds.dosimetry_table([{k: v for k, v in p.items() if k != "pv_factor"} for p in pts], "monoexp", 159.53, 0.1479).iloc[0]
    assert row.pv_factor == 2.0 and row.dose_Gy == pytest.approx(plain.dose_Gy)             # never applied a second time
    pts[1]["pv_factor"] = None
    assert "some scans only" in ds.dosimetry_table(pts, "monoexp", 159.53, 0.1479).iloc[0].note


# ------------------------------------------------------------------------------------------------ window
def test_window_contours_to_corrected_activity(tmp_path, monkeypatch):
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("pyqtgraph")
    from PySide6 import QtWidgets
    from rsw.gui import main_window as mw
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    r = radius(11.0)
    geo = Geometry((40, 40, 40), SP, (0.0, 0.0, 0.0), AX)
    w = mw.MainWindow()
    w.session = Session(None, None, [Volume("SPECT", (image_of([(C, r, 2e6)], 1e5)).astype(np.float32), geo, "SPECT", "BQML")])
    w._after_open("syn")
    f = write_rtstruct(tmp_path / "rs.dcm", {"Lesion 1": sphere_contours(C, r, 1.0), "empty": []})
    done = w.load_rtstruct_dialog(str(f), choose=lambda st: ([x for x in st if not x.problem], False))
    assert [d["name"] for d in done] == ["Lesion 1"] and "Lesion 1" in w.session.rois
    d = w.open_dosimetry()
    d.target.setText("Lesion 1")
    d.from_roi()
    d.fwhm.setValue(12.0)
    d.from_roi()
    (plain, corr) = d.collect()
    assert plain["pv_factor"] is None and corr["pv_factor"] > 1.4
    true = 2.0 * corr["volume_ml"]                                                           # MBq/mL x mL
    assert plain["activity_MBq"] < 0.7 * true and corr["activity_MBq"] == pytest.approx(true, rel=0.05)
    d.points.setRowCount(0)
    for t in (24, 96):
        d.time_h.setValue(t)
        d.from_roi()
        d.add_row("Lesion 2", t, 0.5, 0.8)
    d.points.item(0, 2).setText("30")                                                        # rising curve is no use for a fit
    d.calculate()
    assert list(d.df["size_class"]) == ["ok", "activity only"]
    d.total(["Lesion 1", "Lesion 2"])
    d.total(["Lesion 1", "Lesion 2"])                                                        # pressed twice: still one total row
    assert list(d.df["target"]) == ["Lesion 1", "Lesion 2", "TOTAL (2 targets)"]
    assert d.df["dose_Gy"][:2].min() < d.df["dose_Gy"][2] < d.df["dose_Gy"][:2].max()
    # another scan: refused unless the user insists
    w.session.native["SPECT"].info["frame_uid"] = "1.2.3"
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a, **k: QtWidgets.QMessageBox.No)
    assert w.load_rtstruct_dialog(str(f), choose=lambda st: (st[:1], False)) == []
    for x in w.session.rois.values():
        x.saved = True
    app.processEvents()
    d.close()
    w.close()
