# PySegment – validation of RTSTRUCT contours and partial-volume correction

Reproduce: `python tools/validate_partial_volume.py` (under a minute, synthetic data only). Code version in `summary.json`.

## A. Contours to masks

Spheres and a tube (outer and inner contour), drawn every 3 mm, written as DICOM RTSTRUCT, read back and rasterised.

| Structure | True (mL) | Contours | Mask, CT 1 × 1 × 3 mm | Mask, SPECT 4.8 mm |
|---|---|---|---|---|
| Sphere | 0.50 | 0.50 | 0.50 | 0.33 |
| Sphere | 3.00 | 3.00 | 2.99 | 2.65 |
| Sphere | 11.00 | 11.00 | 10.98 | 10.84 |
| Sphere | 107.00 | 107.00 | 107.05 | 106.50 |
| Tube with hole | 127.24 | 127.24 | 127.00 | 123.42 |

On coarse voxels a structure of a few mL cannot have its exact volume (one position of the voxel grid is shown);
PySegment therefore shows the contour volume next to the mask volume.

## B. Partial-volume correction (geometric transfer matrix)

Spheres with 20 times the background activity, 12 mm FWHM, 4.8 mm voxels, mean of 8 positions on the voxel grid; ROI =
true outline. Error of the mean activity concentration:

| Volume (mL) | Diameter (mm) | Without | With | Worst position | FWHM 1 mm too small / too large | SD, 5 % noise |
|---|---|---|---|---|---|---|
| 0.5 | 9.8 | −83 % | −5.7 % | +53 % | −22 / +14 % | 25 % |
| 1.2 | 13.2 | −70 % | +8.9 % | +16 % | −6 / +27 % | 6.8 % |
| 3.0 | 17.9 | −58 % | +0.8 % | +5.2 % | −9 / +12 % | 4.3 % |
| 5.6 | 22.0 | −50 % | −1.5 % | −3.6 % | −9 / +6 % | 2.8 % |
| 11.0 | 27.6 | −40 % | −0.9 % | −2.0 % | −6 / +5 % | 2.2 % |
| 26.5 | 37.0 | −31 % | −1.3 % | −2.7 % | −5 / +3 % | 2.0 % |
| 107 | 58.9 | −20 % | −0.5 % | −0.9 % | −3 / +2 % | 1.1 % |

Two lesions of 5.6 mL, 6 mm apart, the neighbour 3 times hotter: −50 % without correction, −8.5 % when the neighbour
has no ROI, −1.6 % when it has one.

## C. Whole chain to absorbed dose

Four Lu-177 scans (4, 24, 96, 120 h), one exponential, local deposition:

| Target | True dose | Without | With |
|---|---|---|---|
| 3 mL | 39.4 Gy | −61 % | +0.3 % |
| 11 mL | 39.4 Gy | −44 % | −3.9 % |
| 107 mL | 39.4 Gy | −21 % | −0.6 % |
| 230 mL | 22.2 Gy | −16 % | −0.9 % |

## What this does and does not show

- The method is implemented correctly, and lesions of 3 mL and more are recovered when its assumptions hold.
- Below about 3 mL at 12 mm FWHM the result depends on the position on the voxel grid and must not be used alone.
- The phantom has a Gaussian resolution that is the same everywhere, uniform activity and the true outline. A real SPECT
  has none of these exactly, so the error on patients will be larger. **Still to do:** a NEMA-type phantom scan and the
  public Lu-177 patient data of the SNMMI Dosimetry Challenge (step 4c of the validation plan).
