# Submitting PySegment to the Microsoft Store

Store ID 9PMLV2BQDS8W. The identity is in `installer/msix/identity.json`.

## 1. Make the package

GitHub > Actions > **PySegment Store package** > Run workflow (branch `main`). It takes about 15 minutes. When it is green,
download the artifact **PySegment-store-package** at the bottom of the run and unzip it: `PySegment_v0.2.0_Store.msix`.
The workflow has already installed a test-signed copy and run its self-test. The Store signs the package itself.

## 2. Partner Center > PySegment > Start your submission

| Page | What to enter |
|---|---|
| Pricing and availability | Free; all markets, or your choice |
| Properties: category | Medical (if a more fitting one is offered, Education) |
| Properties: privacy policy | `https://github.com/kazimradfar/PySegment/blob/main/docs/PRIVACY.md` |
| Properties: website | `https://github.com/kazimradfar/PySegment` |
| Properties: support contact | `https://github.com/kazimradfar/PySegment/issues` or an email address of your choice |
| Age ratings | Fill in the questionnaire: no violence, no user chat, no purchases, no sharing of location |
| Packages | Upload `PySegment_v0.2.0_Store.msix` |

If you are asked whether the product accesses, collects or transmits personal information: it opens medical images on the
computer and collects or transmits nothing. Give the privacy policy.

## 3. Store listing (English)

**Short description**

> Open-source PET/CT and SPECT/CT workstation for research: segmentation, radiomics, registration and dosimetry.

**Description**

> PySegment is a free, open-source program for research in quantitative nuclear medicine. It covers the way from the images to
> the numbers in one window.
>
> - Open PET, SPECT, CT and MRI (DICOM, NIfTI, NRRD) and see them fused in axial, coronal, sagittal and MIP views. PET is
>   converted to SUV.
> - Segment lesions with one click, a brush, polygons or thresholds. Several readers can work on the same study, blinded to each
>   other.
> - Load contours from DICOM RTSTRUCT files.
> - Calculate radiomic features with PyRadiomics, or with an option that follows the IBSI definitions.
> - Register serial scans: rigid, affine and deformable.
> - Estimate organ and lesion doses for Lu-177 and other radionuclides, with partial-volume correction for small lesions.
> - Compare readers with Dice, HD95 and ICC.
>
> The calculations were tested against public reference data, and the tests are published with the source code. PySegment works
> offline: your images never leave your computer.
>
> For research use only. PySegment is not a medical device and must not be used for diagnosis, treatment planning or other
> clinical decisions.

**What's new in this version**

> First version in the Microsoft Store (0.2.0): DICOM RTSTRUCT contours, partial-volume correction and total tumour dose.

**Search terms** (at most seven): PET/CT; SPECT; radiomics; segmentation; dosimetry; DICOM viewer; nuclear medicine

**Screenshots** (`docs/manual/img/`, synthetic patient): `01_main_segment.png`, `05_radiomics_tab.png`, `03_roi_tab.png`,
`08_registration.png`, `09_dosimetry.png`

**Store logos** (`docs/store/logos/`, made by `tools/make_store_logos.py`): `poster_art_1440x2160.png` (2:3), `box_art_2160x2160.png`
(1:1) and `app_tile_icon_300x300.png` (app tile icon)

**Copyright and licence**: © 2026 Kazim Radfar, MIT licence. Additional licence terms:
`https://github.com/kazimradfar/PySegment/blob/main/LICENSE`

## 4. Submission options

*Restricted capability `runFullTrust`, why it is needed:*

> PySegment is a desktop (Win32) program written in Python and packaged with MSIX. It reads medical images from folders that the
> user chooses and saves masks and tables there.

*Notes for certification:*

> PySegment opens medical images, so the window is empty at the first start. A synthetic patient (computer-generated, no real
> person) is here: https://github.com/kazimradfar/PySegment/raw/main/docs/store/PySegment_sample_patient.zip
> 1. Unzip it. 2. In PySegment choose File > Open DICOM folder and select the folder "baseline". 3. Press OK in the list of
> series. PET and CT appear fused. 4. In the Segment tab press New, choose Grow (key G) and click a bright spot.
> No account, no internet connection and no purchase is needed. For research use only; not a medical device.

## Later versions

Raise the version (`rsw/__init__.py`), publish the GitHub release, run the workflow again and upload the new package as an
update of the same product.
