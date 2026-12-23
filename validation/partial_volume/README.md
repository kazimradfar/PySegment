# PySegment – validation of RTSTRUCT contours and partial-volume correction

Reproduce: `python tools/validate_partial_volume.py` (about 2 minutes, synthetic data only). Code version in `summary.json`.

## A. Contours to masks

Spheres and a tube (outer and inner contour), drawn every 3 mm, written as DICOM RTSTRUCT, read back and rasterised.

| Structure | True (mL) | Contours | Mask, CT 1 × 1 × 3 mm | Mask, SPECT 4.8 mm |
|---|---|---|---|---|
| sphere 0.5 mL | 0.50 | 0.50 | 0.50 | 0.22 |
| sphere 3 mL | 3.00 | 3.00 | 3.00 | 2.65 |
| sphere 11 mL | 11.00 | 11.00 | 11.01 | 10.95 |
| sphere 107 mL | 107.00 | 107.00 | 107.04 | 106.17 |
| tube (hole) | 127.23 | 127.23 | 127.29 | 126.07 |

A mask of whole SPECT voxels cannot hold the size of a small lesion (one position of the voxel grid is shown). PySegment
shows the contour volume next to the mask volume and keeps the covered fraction of every voxel for the correction.

## B. Partial-volume correction (geometric transfer matrix)

Spheres with 20 times the background activity, 12 mm FWHM, 4.8 mm voxels, 8 positions on the voxel grid, true outline.
Error of the mean activity concentration:

| Volume (mL) | Diameter (mm) | Without | With | Worst position | Worst position, ROI of whole voxels | FWHM 1 mm too small / too large | SD, 5 % noise |
|---|---|---|---|---|---|---|---|
| 0.3 | 8.3 | −86 % | +0.3 % | +3.4 % | +105 % | −14 / +17 % | 7.7 % |
| 0.5 | 9.8 | −82 % | −0.6 % | −2.7 % | +79 % | −13 / +14 % | 5.2 % |
| 1 | 12.4 | −74 % | −0.3 % | −1.5 % | +16 % | −10 / +11 % | 3.8 % |
| 1.5 | 14.2 | −68 % | −0.3 % | −1.0 % | +39 % | −9.1 / +9.7 % | 4.1 % |
| 3 | 17.9 | −58 % | −0.1 % | −0.3 % | +8.9 % | −6.7 / +7.4 % | 3.3 % |
| 5.6 | 22.0 | −49 % | 0.0 % | +0.6 % | +6.3 % | −5.2 / +5.7 % | 2.2 % |
| 11 | 27.6 | −40 % | 0.0 % | +0.2 % | +5.7 % | −3.9 / +4.3 % | 2.3 % |
| 26.5 | 37.0 | −31 % | −0.2 % | −0.4 % | −2.2 % | −2.9 / +2.7 % | 1.4 % |
| 107 | 58.9 | −20 % | 0.0 % | −0.1 % | −0.9 % | −1.6 / +1.7 % | 0.9 % |

The first implementation used whole voxels; the covered fraction of the voxels removes the dependence on the grid.
Two lesions of 5.6 mL, 6 mm apart, the neighbour 3 times hotter: −49 % without correction, −7.3 % when the neighbour
has no ROI, +0.6 % when it has one.

## C. What remains for small lesions: the outline

Outline 1 mm too small / too large:

| Volume (mL) | Mass | Activity concentration | Total activity |
|---|---|---|---|
| 0.3 | −56 / +91 % | +106 / −42 % | −10 / +11 % |
| 0.5 | −49 / +74 % | +79 / −37 % | −9.6 / +10 % |
| 1 | −41 / +57 % | +54 / −30 % | −9.0 / +9.1 % |
| 1.5 | −37 / +48 % | +43 / −27 % | −9.0 / +8.5 % |
| 3 | −30 / +37 % | +31 / −22 % | −8.2 / +7.6 % |
| 5.6 | −25 / +30 % | +23 / −18 % | −7.4 / +6.6 % |
| 11 | −20 / +23 % | +17 / −14 % | −6.3 / +5.5 % |
| 26.5 | −15 / +17 % | +12 / −11 % | −4.9 / +4.3 % |
| 107 | −9.8 / +11 % | +7.2 / −7.0 % | −3.3 / +2.7 % |

The total activity of a small lesion is robust, its concentration and therefore its dose is not. The dose table labels
targets below 3 mL *uncertain* and below 1 mL *activity only*, and combines lesions to a total tumour dose.

## D. Whole chain to absorbed dose

Four Lu-177 scans (4, 24, 96, 120 h), one exponential, local deposition, true outline:

| Target | True dose | Without | With |
|---|---|---|---|
| 0.5 mL | 39.4 Gy | −86 % | −2.6 % |
| 1 mL | 39.4 Gy | −78 % | −1.1 % |
| 3 mL | 39.4 Gy | −61 % | +0.1 % |
| 11 mL | 39.4 Gy | −43 % | +0.2 % |
| 107 mL | 39.4 Gy | −21 % | 0.0 % |
| 230 mL | 22.2 Gy | −16 % | 0.0 % |

## What this does and does not show

- The method is implemented correctly and does not depend on the voxel grid when its assumptions hold.
- The phantom has a Gaussian resolution that is the same everywhere and known, uniform activity and the true outline. A
  real SPECT has none of these exactly, so the error on patients will be larger, most of all for small lesions (part C).
- **Still to do:** a NEMA-type phantom scan and patient data (step 4c of the validation plan).
