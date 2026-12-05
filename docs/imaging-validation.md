# Imaging validation

Patient counts, classifier selection and steps to reproduce the published MindScreen results. The full UCLA training collection is supplied separately. The commands below run from the repository root. [Project overview](../README.md)

## Imaging benchmark

The supplied collection contains 174 participants with T1 volumes, including 49 in the bipolar group and 125 controls. A fixed, stratified split reserved **44 participants** (12 bipolar, 32 control) for evaluation. All training and model selection used the other 130 (37 bipolar, 93 control). Each person's PNG, JPEG and volume stayed together. The 44-person split was also used in earlier reports, so the comparison measures change on a known cohort. External clinical performance remains unverified.

| Input and operating point | Bipolar participants identified | Controls flagged | Correct / 44 | Accuracy |
| --- | ---: | ---: | ---: | ---: |
| JPG/PNG · Standard (default) | 6/12 | 8/32 | 30/44 | 68.2% |
| JPG/PNG · Higher sensitivity | 11/12 | 21/32 | 22/44 | 50.0% |
| NIfTI · Standard (default) | 7/12 | 2/32 | 37/44 | 84.1% |
| NIfTI · Higher sensitivity | 11/12 | 24/32 | 19/44 | 43.2% |
| Previous nine-plane NIfTI | 6/12 | 4/32 | 34/44 | 77.3% |

The previous volume selection searched only models using nine anatomical planes. It evaluated the 32³ whole-head logistic model afterward, so the model that scored 84.1% could never win selection. Standard now uses that whole-volume model with its original 0.50 cutoff. The higher-sensitivity volume mode uses the same weights with a lower cutoff. For raster images, Standard uses 8×8 intensities and Higher sensitivity uses central intensities and foreground gradients.

Higher sensitivity was developed to catch more bipolar cases. Within each development fold, the trainer fits the orientation reference and classifier using training participants. It selects a representation and cutoff from out-of-fold scores targeting 80% bipolar sensitivity, maximizing specificity at that target. On the separate outer folds, the selected slice models identified 25/37 bipolar participants (67.6%) and correctly labeled 34/93 controls (36.6%). The volume models identified 30/37 (81.1%) and correctly labeled 27/93 controls (29.0%). Both missed the desired 60% specificity. An earlier trial that prioritized balanced accuracy when the two targets conflicted caught only 5/12 bipolar participants in each modality. That finding informed the switch in selection rule. The artifact retains those trial results.

Independent API replay accepted all 44 people in each format. PNG and JPEG at qualities 85 and 60 gave identical assignments for each participant in each mode. Of the 44 images, 41 were rendered from held-out T1 volumes and three were supplied preview cards. For the three preview cards, Standard got one right and Higher sensitivity got zero right. On the full holdout, 11/12 corresponds to a 95% Wilson sensitivity interval of 64.6–98.5%. These scores apply to this study population and image preparation. The supplied folder's older 98-person run used a different sample and an undocumented split.

## Independent study

We froze both models and their cutoffs before testing on OpenNeuro ds005237 v1.1.3, the Transdiagnostic Connectome Project. We included all 18 participants with a primary bipolar I diagnosis and selected 18 controls from the same acquisition site by sorting public IDs by hash. Controls had no reported primary or secondary diagnosis. No participant was replaced. The release lacked T1 scans for two controls, and the app rejected one further control. Both accuracy and group detection rates include all 36 selected participants. [Study release](https://openneuro.org/datasets/ds005237/versions/1.1.3) · [Study methods](https://doi.org/10.1038/s41597-025-04895-z)

| Input and operating point | Bipolar participants identified | Controls flagged / 15 accepted | Correct / 36 |
| --- | ---: | ---: | ---: |
| JPG/PNG · Standard | 13/18 | 11/15 | 17/36 (47.2%) |
| JPG/PNG · Higher sensitivity | 17/18 | 15/15 | 17/36 (47.2%) |
| NIfTI · Standard | 8/18 | 5/15 | 18/36 (50.0%) |
| NIfTI · Higher sensitivity | 18/18 | 15/15 | 18/36 (50.0%) |

Overall accuracy did not improve on this independent cohort. The high-sensitivity volume mode assigned every accepted scan to the bipolar group. The small number of patients, single external site and poor specificity limit use to research. To reproduce the external test with network access, run `python -m data.verify_external_imaging`. It checks each downloaded file against the pinned release, computes predictions locally through the upload API, and prints aggregate counts. The app shows the external report only when its model checksum matches the loaded weights. [Verification code](../data/verify_external_imaging.py) · [Aggregate results](../backend/artifacts/imaging_external_validation.json)

## Accuracy trials and a new patient holdout

We compared two replacements for the Standard slice and volume classifiers. The first tried intensity ranks, regional slice features, smaller 3D grids, and cutoffs selected within training folds. That change improved the original PNG result by one patient, left the JPEG count unchanged and cost two correct volume predictions. Neither replacement passed the release criteria.

The second trial added 43 original T1 volumes from Hospital Universitario de Araba (24 bipolar, 19 controls). Each scan passed the input checks and had a distinct voxel hash from all 174 UCLA scans. Training balanced the two diagnosis groups within each of the two UCLA scanners and the Araba study. It used JPEG and PNG versions of each training slice with one person's total weight split between encodings. We averaged the original and expanded classifiers' linear scores with equal weights and fixed both cutoffs at 0.50. The archive contains several processed derivatives. Training used only its `T1_original` directory. [Besga, Graña and Chyzhyk, 2020, CC BY 4.0](https://doi.org/10.5281/zenodo.3935636)

The Pennsylvania GRMPY study supplied a new test cohort. Before scoring, we selected all nine adults with a recorded bipolar-spectrum diagnosis and nine adults with no recorded psychiatric diagnosis, matched by acquisition stratum. All 18 had an accepted T1. The two models, their cutoffs and the cohort were fixed before either model saw these test results. UCLA and TCP are historical holdouts reused from previous comparisons. Each cell below gives the deployed Standard score followed by the expanded-training score. [GRMPY release](https://openneuro.org/datasets/ds008579/versions/1.0.0)

| Input | UCLA (44 people) | TCP (36 people) | GRMPY (18 people) |
| --- | ---: | ---: | ---: |
| Central slice, PNG or quality-85 JPEG | 30 → 29 | 17 → 18 | 11 → 11 |
| Whole volume, NIfTI | 37 → 36 | 18 → 16 | 9 → 8 |

On GRMPY, expanded training improved slice case detection from 2/9 to 3/9 and correctly classified 8/9 controls instead of 9/9. JPEG at quality 85 and PNG gave the same decisions there. Both Standard volume models missed all nine bipolar-spectrum cases. The deployed volume model's 37/44 (84.1%) applies to the original holdout. The independent results limit use to research.

The release rules required a gain in development accuracy with balanced accuracy preserved, no decline on either historical cohort, a gain on at least one, and no loss in their total detected bipolar cases. The expanded trial also had to preserve accuracy and case detection on GRMPY. Both trials missed the criteria. The deployed models retain their original weights and cutoffs. The app shows the Pennsylvania results for the active model and selected upload format. [Per-format comparisons and release decisions](../data/imaging_accuracy_comparison.json) · [Full Pennsylvania results](../backend/artifacts/imaging_grmpy_validation.json)

To reproduce the new trials from the project root, use separate output paths. The Araba command downloads only the 43 original scans and verifies the release and scan checksums. The GRMPY verifier retrieves the selected scans and posts them to the local upload route.

```powershell
python -m data.accuracy_protocol --output slice-volume-candidate.json --report development.json
python -m data.fetch_araba_t1 D:/Datasets/MindScreen/Araba
python -m data.accuracy_protocol --additional-training D:/Datasets/MindScreen/Araba --output multisite-candidate.json --report multisite-development.json
python -m data.verify_imaging --artifact multisite-candidate.json --mode both
python -m data.verify_external_imaging --artifact multisite-candidate.json
python -m data.verify_grmpy_imaging --artifact multisite-candidate.json --output grmpy-candidate.json
```

## Reproduce the imaging model

The included inference artifact works without the raw training files. To reproduce it from the supplied collection, run:

```powershell
python -m data.train_imaging mindscreen_imaging
```

The command accepts either the outer directory or the inner directory containing `metadata_all_t1.csv`. It retrains from the raw MRI volumes and exports JSON weights, the orientation reference, decision cutoffs and benchmark results. Restart the API after replacing the imaging artifact. To verify both modes, run `python -m data.verify_imaging --mode standard` and `python -m data.verify_imaging --mode high_sensitivity` from the project root with the supplied collection in place. The verifier checks the original participant split, posts encoded files to the same upload route as the app, and rebuilds the fixed whole-volume comparator. [Training](../data/train_imaging.py) · [Independent replay](../data/verify_imaging.py) · [Measured results and weights](../backend/artifacts/imaging_model.json)
