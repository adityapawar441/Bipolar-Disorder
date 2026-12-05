<p align="center">
  <img src="frontend/public/favicon.svg" width="60" height="60" alt="MindScreen pulse mark">
</p>

<h1 align="center">MindScreen</h1>

<p align="center">Explore mood questionnaire responses and see how a research model scores a structural brain MRI.</p>

<p align="center">
  <img src="docs/images/react.svg" alt="React 19">
  <img src="docs/images/fastapi.svg" alt="FastAPI">
  <img src="docs/images/python.svg" alt="Python 3.13">
</p>

<p align="center">
  <a href="#run-locally">Run locally</a> ·
  <a href="test-samples/mindscreen-mri-samples.zip">Sample images</a> ·
  <a href="#what-the-imaging-results-show">Imaging results</a> ·
  <a href="docs/imaging-validation.md">Validation methods</a>
</p>

![MindScreen overview with the guided screening and a reference axial brain MRI](docs/images/overview.png)

MindScreen has two independent workspaces. The questionnaire explains how individual answers contributed to a model score. The imaging workspace shows the scan that was submitted, the grid used for scoring, and the decision cutoff. Both are for research and education. Bipolar disorder requires clinical assessment. [NIMH overview](https://www.nimh.nih.gov/health/publications/bipolar-disorder)

## Run locally

The app ships with trained models and sample images. Use Python 3.13 and Node.js 22.12 or later on the 22.x line. The following commands run from the project root on Windows.

```powershell
git clone https://github.com/adityapawar441/Bipolar-Disorder.git
cd Bipolar-Disorder
py -3.13 -m venv .venv
.\.venv\Scripts\python -m pip install -r backend/requirements.txt
npm --prefix frontend ci
```

Run `.\run_backend.bat` and `.\run_frontend.bat` in **separate terminals**. On macOS or Linux, create the environment with `python3.13 -m venv .venv`, install the requirements with `.venv/bin/python -m pip`, and run `.venv/bin/python -m uvicorn backend.app.main:app --port 8000` and `npm --prefix frontend run dev` in separate terminals. [Open the app](http://localhost:5173) · [API documentation](http://localhost:8000/docs)

## Try the imaging workspace

1. Open **Imaging** and choose **Use example image**, or extract the [four paired PNG and JPG examples](test-samples/mindscreen-mri-samples.zip) and upload one.
2. Select **Analyze scan**. For raster uploads, a scan line sweeps over your image, then reveals the model's input grid. The result places the score beside the selected decision cutoff.
3. Compare **Standard** with **Higher sensitivity** and check the counts of detected cases and flagged controls. The [sample answer key](test-samples/answer-key.csv) gives the study labels for manual testing.

<p align="center"><img src="docs/images/scan-analysis.png" width="620" alt="Actual sample upload result showing an 8 by 8 model grid, a score of 0.370, a cutoff of 0.500 and cohort results"></p>

| Upload | Expected input |
| --- | --- |
| JPG, JPEG or PNG | One grayscale central axial T1 slice on a dark background. Up to 8 MiB and 4 million pixels. |
| NIfTI-1 (`.nii` or `.nii.gz`) | One near-isotropic 3D structural T1 volume with millimetre units. Up to 64 MiB compressed and decoded. |

Uploads are processed in memory and excluded from account history. The score compares the scan with the two training groups. It has no validated interpretation as a person's probability of illness. [Sample source and preparation](test-samples/README.txt)

## What the imaging results show

These are the **deployed Standard models**. Each cell counts correctly classified participants. PNG and quality-85 JPEG are two encodings of the same people's scans.

| Input | UCLA holdout | Transdiagnostic Connectome Project | Pennsylvania GRMPY |
| --- | ---: | ---: | ---: |
| JPG / PNG slice | 30/44 (68.2%) | 17/36 (47.2%) | 11/18 (61.1%) |
| Whole NIfTI volume | 37/44 (84.1%) | 18/36 (50.0%) | 9/18 (50.0%) |

The **84.1%** result belongs to the current whole-volume model on the original UCLA holdout. Its nine-plane predecessor scored 34/44 (77.3%). On the new Pennsylvania cohort the current slice model identified **2 of 9** bipolar-spectrum cases. The Standard volume model identified **0 of 9**. Expanded training with 43 additional patients did not qualify either replacement for release. Cohort selection, missed cases, false positives, JPEG checks and both retraining trials are documented in the [validation report](docs/imaging-validation.md).

## Explore mood screening

Complete 13 lifetime symptom questions and three follow-ups about timing, impact and family history. Review your answers, then switch between **SHAP** and **LIME** to see which responses influenced the selected model. Guests can explore a result. Signed-in users can choose to save it and review their history.

![The first questionnaire step, covering mood and sleep, with progress through the four screening stages](docs/images/mood-screening.png)

The MDQ flag requires at least seven symptoms, shared timing, and at least moderate impact. The optional journal is separate from scoring. The five questionnaire classifiers were benchmarked on **1,500 synthetic records**, with 300 held out. Logistic regression scored 99.67% on that synthetic test set. Clinical accuracy has not been established. [Original MDQ validation](https://doi.org/10.1176/appi.ajp.157.11.1873) · [Questionnaire model metrics](backend/artifacts/benchmark_metrics.json) · [Original project reference](https://doi.org/10.1109/CONFLUENCE.2019.8776913)

## Development

| Directory | Contents |
| --- | --- |
| [frontend](frontend/) | React and Vite interface, scan animation and Playwright browser tests |
| [backend](backend/) | FastAPI routes, account storage, model inference and API tests |
| [data](data/) | Training scripts, pinned external-study verifiers and aggregate comparisons |
| [test-samples](test-samples/) | Four de-identified, paired UCLA sample slices, provenance and answer key |

**Run the checks.** Activate the project Python environment first so Playwright can start the test API. The browser tests use a temporary account database.

```sh
python -m pytest backend/tests -q
npm --prefix frontend run lint
npm --prefix frontend run build
cd frontend
npx playwright install chromium
npm run test:e2e
```

Tests that need full native UCLA scans skip when the separate collection is absent. To reproduce the imaging training or either held-out study, follow the [research instructions](docs/imaging-validation.md). To retrain the questionnaire models, provide a `data/mdq_dataset.csv` with the 16 keys from `GET /api/ml/questions` and a binary `target`, then run `python -m backend.app.ml.train_pipeline`.

**Configure a deployment.** Local installs keep the SQLite database and signing key in the per-user MindScreen data directory. Set `MINDSCREEN_DATA_DIR` to move it. For shared hosting, configure `DATABASE_URL`, a unique `SECRET_KEY`, and allowed frontend origins. Build the frontend, serve `frontend/dist` over HTTPS, and proxy `/api` to FastAPI. [Environment example](.env.example)
