"""Contours of a DICOM RT Structure Set (RTSTRUCT) as masks on the grid of the open image. No Qt here.

How a contour becomes a mask:
  1. All closed contours of a structure on one axial plane are filled together with the even-odd rule, so an inner
     contour is a hole and a 'keyhole' contour is filled correctly.
  2. A plane represents the slab half-way to its neighbours (the usual convention of planning systems), so the
     structure has a thickness in the slice direction. A gap larger than 1.5 x the usual plane distance stays empty.
  3. Each voxel of the open image is sampled at several points: the fraction inside is its coverage. The voxel belongs
     to the mask when at least half is inside. The coverage itself is kept for the partial-volume correction, because
     a mask of whole SPECT voxels (4 to 5 mm) cannot hold the size of a lesion of 1 mL.
Only axial contours (constant z in patient coordinates) are supported; anything else is refused, never guessed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rsw.io import Geometry

PLANE_TOL_MM = 0.05         # points of one contour must lie on one axial plane within this distance


@dataclass
class Structure:
    number: int
    name: str
    contours: list = field(default_factory=list)     # (z, points[n, 2]) in patient coordinates (mm, LPS)
    color: tuple | None = None
    frame_uid: str = ""
    skipped: int = 0                                  # points, open contours: not an area
    problem: str = ""                                 # why it cannot be used ('' = usable)

    @property
    def planes(self) -> list:
        return sorted({round(z, 2) for z, _ in self.contours})


def is_rtstruct(path) -> bool:
    import pydicom
    try:
        ds = pydicom.dcmread(path, force=True, stop_before_pixels=True, specific_tags=["Modality"])
    except Exception:  # noqa: BLE001 - not a DICOM file
        return False
    return str(getattr(ds, "Modality", "")).upper() == "RTSTRUCT"


def find_rtstructs(folder) -> list[Path]:
    """RTSTRUCT files under a folder (any depth)."""
    return [f for f in sorted(Path(folder).rglob("*")) if f.is_file() and is_rtstruct(f)]


def read_structures(path) -> list[Structure]:
    """Structures of an RTSTRUCT file in the order of the file. Structures without usable contours are returned with
    ``problem`` set, so the user sees that they exist."""
    import pydicom
    ds = pydicom.dcmread(path, force=True)
    if str(getattr(ds, "Modality", "")).upper() != "RTSTRUCT":
        raise ValueError(f"{Path(path).name} is not an RT Structure Set")
    out: dict[int, Structure] = {}
    for item in getattr(ds, "StructureSetROISequence", None) or []:
        n = int(item.ROINumber)
        out[n] = Structure(n, str(getattr(item, "ROIName", "") or f"structure {n}"),
                           frame_uid=str(getattr(item, "ReferencedFrameOfReferenceUID", "") or ""))
    for item in getattr(ds, "ROIContourSequence", None) or []:
        s = out.get(int(item.ReferencedROINumber))
        if s is None:
            continue
        col = getattr(item, "ROIDisplayColor", None)
        if col is not None and len(col) == 3:
            s.color = tuple(int(c) for c in col)
        for c in getattr(item, "ContourSequence", None) or []:
            kind = str(getattr(c, "ContourGeometricType", "")).upper()
            data = getattr(c, "ContourData", None)
            pts = np.asarray([] if data is None else data, float)
            if not kind.startswith("CLOSED") or pts.size < 9 or pts.size % 3:
                s.skipped += 1
                continue
            pts = pts.reshape(-1, 3)
            if np.ptp(pts[:, 2]) > PLANE_TOL_MM:
                s.problem = "the contours are not axial"
                continue
            s.contours.append((float(pts[:, 2].mean()), pts[:, :2]))
    for s in out.values():
        if s.problem:
            s.contours = []
        elif not s.contours:
            s.problem = "no closed contours"
    return list(out.values())


def _inside(contours, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Even-odd test of the points (x, y), flat arrays, against all contours of one plane together."""
    odd = np.zeros(x.shape, bool)
    for pts in contours:
        x1, y1 = pts[:, 0], pts[:, 1]
        x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
        for a, b, c, d in zip(x1, y1, x2, y2):
            if b == d:
                continue
            cross = (b > y) != (d > y)                                # half-open: a vertex is never counted twice
            if cross.any():
                k = np.flatnonzero(cross)
                odd[k] ^= x[k] < (c - a) * (y[k] - b) / (d - b) + a
    return odd


def _bitmap(contours, x0: float, y0: float, h: float, nx: int, ny: int) -> np.ndarray:
    """Even-odd filled contours of one plane as pixels of size ``h`` (uint8, y, x), tested at the pixel centres."""
    toggle = np.zeros((ny, nx + 1), np.int32)
    for pts in contours:
        x1, y1 = pts[:, 0], pts[:, 1]
        x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
        top, low = np.maximum(y1, y2), np.minimum(y1, y2)
        r1 = np.clip(np.ceil((low - y0) / h - 0.5), 0, ny).astype(np.int64)         # rows whose centre the edge crosses:
        r2 = np.clip(np.ceil((top - y0) / h - 0.5), 0, ny).astype(np.int64)         # low <= centre < top
        n = r2 - r1
        e = np.repeat(np.arange(len(pts)), n)
        if not e.size:
            continue
        rows = r1[e] + np.arange(e.size) - np.repeat(np.cumsum(n) - n, n)
        yc = y0 + (rows + 0.5) * h
        xc = x1[e] + (yc - y1[e]) * (x2[e] - x1[e]) / (y2[e] - y1[e])
        cols = np.clip(np.ceil((xc - x0) / h - 0.5), 0, nx).astype(np.int64)        # pixels right of the crossing change
        np.add.at(toggle, (rows, cols), 1)
    return (np.cumsum(toggle, axis=1)[:, :nx] % 2).astype(np.uint8)


def _slabs(planes: list, default_mm: float) -> tuple[list, float]:
    """(lower, upper) z of the slab of each plane and the usual plane distance."""
    d = np.diff(planes)
    step = float(np.median(d)) if len(d) else float(default_mm)
    out = []
    for i, z in enumerate(planes):
        below = d[i - 1] if i > 0 and d[i - 1] <= 1.5 * step else step
        above = d[i] if i < len(d) and d[i] <= 1.5 * step else step
        out.append((z - below / 2.0, z + above / 2.0))
    return out, step


def contour_volume_ml(s: Structure, default_step_mm: float = 3.0) -> float:
    """Volume of the contours themselves (area x slab thickness), without any image grid. Area by the even-odd rule:
    exact for simple outer and inner contours (the inner ones are subtracted)."""
    planes = s.planes
    if not planes:
        return 0.0
    slabs, _ = _slabs(planes, default_step_mm)
    total = 0.0
    for z, (lo, hi) in zip(planes, slabs):
        cs = [p for q, p in s.contours if abs(q - z) < 0.01]
        area = 0.0
        for i, p in enumerate(cs):
            x, y = p[:, 0], p[:, 1]
            a = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
            depth = sum(bool(_inside([q], p[:1, 0], p[:1, 1])[0]) for j, q in enumerate(cs) if j != i)
            area += a if depth % 2 == 0 else -a
        total += area * (hi - lo)
    return total / 1000.0


def rasterize(s: Structure, geo: Geometry, subdivide: int | None = None, default_step_mm: float = 3.0) -> np.ndarray:
    """Mask (uint8, z, y, x) of a structure on the grid ``geo``: voxels covered by at least one half."""
    return (coverage(s, geo, subdivide, default_step_mm) >= 0.5).astype(np.uint8)


def coverage(s: Structure, geo: Geometry, subdivide: int | None = None, default_step_mm: float = 3.0) -> np.ndarray:
    """Covered fraction (0 to 1, float32, z, y, x) of every voxel of the grid ``geo``, in any orientation of that grid.
    ``subdivide``: sampling points per voxel and axis (None = by size). Raises ValueError when the structure has no contours."""
    if not s.contours:
        raise ValueError(f"{s.name}: {s.problem or 'no contours'}")
    if subdivide is None:                    # points at most 0.5 mm apart for small structures, 1 mm for large ones
        step = 0.5 if contour_volume_ml(s, default_step_mm) < 20.0 else 1.0
        subdivide = int(np.clip(np.ceil(max(geo.spacing) / step), 3, 12))
    planes = s.planes
    slabs, _ = _slabs(planes, default_step_mm)
    by_plane = {z: [p for q, p in s.contours if abs(q - z) < 0.01] for z in planes}
    size = np.array(geo.size, int)                                                  # x, y, z
    m = np.asarray(geo.direction, float).reshape(3, 3) * np.asarray(geo.spacing, float)     # index -> mm
    org = np.asarray(geo.origin, float)
    # box of the structure in voxel indices, one voxel larger on every side
    xy = np.vstack([p for _, p in s.contours])
    lo_mm = np.array([xy[:, 0].min(), xy[:, 1].min(), slabs[0][0]])
    hi_mm = np.array([xy[:, 0].max(), xy[:, 1].max(), slabs[-1][1]])
    corners = np.array([[(lo_mm, hi_mm)[(c >> k) & 1][k] for k in range(3)] for c in range(8)])
    idx = (np.linalg.inv(m) @ (corners - org).T).T
    a = np.maximum(np.floor(idx.min(axis=0)).astype(int) - 1, 0)
    b = np.minimum(np.ceil(idx.max(axis=0)).astype(int) + 2, size)
    out = np.zeros(tuple(size[::-1]), np.float32)
    if np.any(b <= a):
        return out                                                                  # outside the image
    # every plane once as a fine bitmap; the sampling points are then only looked up
    area = float(np.prod(hi_mm[:2] - lo_mm[:2]))
    h = max(min(geo.spacing) / subdivide / 2.0, float(np.sqrt(area * len(planes) / 1.5e8)))
    x0, y0 = lo_mm[0] - h, lo_mm[1] - h
    nx, ny = (int(np.ceil((hi_mm[k] - lo_mm[k]) / h)) + 3 for k in (0, 1))
    maps = np.stack([_bitmap(by_plane[z], x0, y0, h, nx, ny) for z in planes])
    lower, upper = np.array([v[0] for v in slabs]), np.array([v[1] for v in slabs])
    off = (np.arange(subdivide) + 0.5) / subdivide - 0.5
    iz, iy, ix = np.meshgrid(*(np.arange(a[k], b[k]) for k in (2, 1, 0)), indexing="ij")
    vox = np.stack([ix.ravel(), iy.ravel(), iz.ravel()]).astype(np.float64)
    first = m @ vox + org[:, None]
    hits = np.zeros(vox.shape[1], np.int32)
    for dz in off:
        for dy in off:
            for dx in off:
                p = first + (m @ np.array([dx, dy, dz]))[:, None]
                k = np.searchsorted(lower, p[2], side="right") - 1                  # slab that contains the point
                c = np.floor((p[0] - x0) / h).astype(np.int64)
                r = np.floor((p[1] - y0) / h).astype(np.int64)
                ok = (k >= 0) & (c >= 0) & (c < nx) & (r >= 0) & (r < ny)
                ok[ok] = p[2, ok] < upper[k[ok]]
                hits[ok] += maps[k[ok], r[ok], c[ok]]
    out[a[2]:b[2], a[1]:b[1], a[0]:b[0]] = (hits / subdivide ** 3).reshape(iz.shape)
    return out
