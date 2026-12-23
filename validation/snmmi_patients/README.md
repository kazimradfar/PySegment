# PySegment – validation of the dosimetry chain on two real patients

Data: two patients treated with Lu-177 DOTATATE (7.21 and 7.31 GBq), four quantitative SPECT/CT scans each, contours and a
time-integrated activity (TIA) map made with MIM; SNMMI dosimetry challenge, University of Michigan, Deep Blue Data
(doi 10.7302/0n8e-rz46, vhrh-qg23, 9nct-bk44). Research use only; no image is stored here, only computed numbers.

Reproduce: `python tools/validate_snmmi_patients.py --data <folder>` (about 2 minutes).

*We acknowledge Yuni Dewaraja at the University of Michigan for providing access to Lu-177 patient imaging data and
segmentations obtained with support from R01EB022075 awarded by NIBIB and R01CA240706 awarded by NCI, NIH. Data were shared
via the University of Michigan Deep Blue Data sharing repository.*

## Errors in PySegment found with these data (corrected, with regression tests)

| Problem | Effect | Correction |
|---|---|---|
| SPECT exported as PET storage (Siemens xSPECT Quant) | 5 of 8 scans could not be opened, 2 were shown as PET in SUV | Recognised by collimator or nuclide; stays SPECT in Bq/mL |
| Patient 4 is decay-corrected to the administration, patient 6 to the scan | Ignoring it: TIA of patient 4 +42 to +117 % | Correction taken back from the header; refused when it cannot be calculated |
| Mono-exponential fit slower than physical decay gave only a note | Up to 4 x the TIA of MIM for a 3 mL lesion | Physical decay is the limit |
| Contours of a liver took minutes | – | Faster fill (seconds) |

## A. Contours

All 11 mean volumes agree with the published ones after rounding (Brosch-Lenz et al., J Nucl Med 2023;64:1109, part 2 of the challenge):

| | Liver* | Spleen | Kidneys | Lesion 1 | Lesion 2 | Lesion 3 | Lesion 4 |
|---|---|---|---|---|---|---|---|
| Patient 4, published / PySegment (mL) | 1959 / 1958.6 | 247 / 247.5 | 467 / 467.3 | 107 / 107.3 | 3 / 2.8 | – | – |
| Patient 6, published / PySegment (mL) | 1693 / 1693.5 | – | 229 / 228.8 | 11 / 11.0 | 3 / 3.0 | 68 / 68.2 | 22 / 21.8 |

\* without the two liver lesions. That the published livers exclude the lesions is inferred from this agreement.

The masks made by MIM from the same contours contain every voxel that a contour touches (Dice with this rule at least 0.99);
they are 4 % (liver) to 28 % (3 mL lesion) larger than the contours. PySegment takes voxels covered by at least one half.

## B. Time-integrated activity per mL against the MIM map

| Target | Volume (mL) | T½ eff (h) | Dose (Gy) | MIM (Gy) | Lines to peak + exp. | One exp. | Trapezoids | Two exp. |
|---|---|---|---|---|---|---|---|---|
| P4 lesion 1 | 107 | 114 | 20.7 | 21.3 | −3 % | +16 % | −11 % | +17 % |
| P4 lesion 2 | 2.9 | 160 (limit) | 43.9 | 32.2 | +36 % | +26 % | +39 % | +20 % |
| P4 liver | 2069 | 96 | 2.3 | 2.5 | −8 % | −6 % | −17 % | −5 % |
| P4 spleen | 247 | 81 | 3.5 | 3.3 | +6 % | +8 % | +14 % | +10 % |
| P4 left kidney | 239 | 48 | 2.7 | 2.7 | −3 % | 0 % | +4 % | +1 % |
| P4 right kidney | 229 | 49 | 2.5 | 2.5 | −1 % | +2 % | +4 % | +5 % |
| P6 lesion 1 | 11 | 73 | 3.5 | 3.2 | +7 % | +9 % | +14 % | +24 % |
| P6 lesion 2 | 3.1 | 80 | 38.0 | 32.6 | +17 % | +24 % | +22 % | +37 % |
| P6 lesion 3 | 68 | 67 | 3.1 | 3.0 | +4 % | +6 % | +10 % | +14 % |
| P6 lesion 4 | 22 | 60 | 4.3 | 4.4 | −1 % | −1 % | +4 % | +14 % |
| P6 liver | 1708 | 81 | 1.7 | 1.6 | +5 % | +6 % | +8 % | +9 % |
| P6 left kidney | 77 | 52 | 3.7 | 3.8 | −3 % | −4 % | +3 % | +12 % |
| P6 right kidney | 152 | 52 | 5.2 | 4.9 | +8 % | +5 % | +14 % | +30 % |

Doses: local deposition, density 1 g/mL, no partial-volume correction; "MIM" = the MIM map with the same factor.
Targets of 11 mL and more: mean absolute difference 4.4 % (largest 7.7 %) with lines to the peak + one exponential, 5.7 % (15.6 %) with one
exponential, 9.3 % (17.5 %) with trapezoids, 12.7 % (29.6 %) with two exponentials (four points for four parameters).

## C. Absorbed dose against the participants of the challenge

Task 4 of the challenge is what is done here: all SPECT/CT scans, contours given. Median and quartiles of the participants:
Brosch-Lenz et al., J Nucl Med 2023;64:1109, supplemental table 1 (CC BY 4.0).

| Target | Volume (mL) | PySegment (Gy) | Participants, median [quartiles] (Gy) | Difference to the median |
|---|---|---|---|---|
| P4 liver* | 2069 | 2.29 | 2.10 [1.42–2.61] | +9 % |
| P4 spleen | 247 | 3.48 | 3.50 [3.14–5.21] | 0 % |
| P4 right kidney | 229 | 2.52 | 2.67 [2.56–3.45] | −6 % |
| P4 left kidney | 239 | 2.66 | 2.80 [2.60–3.70] | −5 % |
| P4 lesion 1 | 107 | 20.7 | 21.0 [19.1–25.1] | −2 % |
| P4 lesion 2 | 2.9 | 43.9 | 40.1 [30.0–47.1] | +10 % |
| P6 liver* | 1708 | 1.66 | 1.65 [1.58–1.87] | 0 % |
| P6 right kidney | 152 | 5.23 | 5.09 [4.49–5.59] | +3 % |
| P6 left kidney | 77 | 3.69 | 3.60 [3.35–4.26] | +3 % |
| P6 lesion 1 | 11 | 3.46 | 3.27 [2.80–3.60] | +6 % |
| P6 lesion 2 | 3.1 | 38.0 | 35.9 [25.1–42.1] | +6 % |
| P6 lesion 3 | 68 | 3.15 | 3.17 [2.86–3.44] | −1 % |
| P6 lesion 4 | 22 | 4.34 | 4.14 [3.48–4.50] | +5 % |

All 13 doses are within 10 % of the median and 12 lie between the quartiles (the right kidney of patient 4 is 0.04 Gy below).
With one exponential the largest difference is 17 % and all 13 lie between the quartiles.

\* whole contour. Without its two lesions the liver of patient 4 gets 1.23 Gy, that of patient 6 1.58 Gy. The wide quartiles of patient
4 probably come from participants who did and who did not subtract the lesions.

For the two 3 mL lesions the participants themselves are far apart (quartiles about −25 to +17 % and −30 to +17 % around the median).

## What this does and does not show

- Two independent calculations (mean of the VOI on every scan; registered scans fitted voxel by voxel in MIM) agree within 8 %
  for 11 targets. MIM is not a ground truth, and only two patients were available.
- The method "lines to the peak + one exponential" was **added after** the first comparison had shown that tumours still take up
  activity between the first two scans. Its better agreement is therefore not an independent confirmation.
- The two lesions of 3 mL differ by 17 and 36 %. In patient 4 the activity of lesion 2 falls slower than Lu-177 can decay, so
  the measurement itself is inconsistent at this size: these are the lesions PySegment labels *uncertain*.
- The participants' median is a consensus, not the true dose; most of them share the same limits (no partial-volume correction).
- **Still to do:** partial-volume correction with the measured
  resolution of this system, and more patients.
