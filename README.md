# Hotel Review Attribute Extraction & Tiering

This repository contains a prototype pipeline for extracting structured hotel quality signals from TripAdvisor review text, aggregating them into hotel-level tiers, and surfacing evidence sentences. The project includes a notebook for data processing and weak-labeling plus a lightweight inference API and dashboard to explore hotel tiers and evidence.

## Contents

- `hotel_attribute_pipeline.ipynb`: Jupyter notebook demonstrating the pipeline from dataset loading to weak-labeling, splitting, and visualization. Training is scaffolded but not executed by default.
- `tripadvisor_hotel_reviews.csv`: TripAdvisor Hotel Reviews dataset.
- `app.py`: FastAPI server that serves hotel tiers and evidence (uses weak labels in `artifacts/labeled_sentence_sample.csv`).
- `dashboard.html`: Small frontend (vanilla JS) for exploring hotels, tiers and evidence.
- `API_DASHBOARD_QUICKSTART.md`: Quick start guide for the API and dashboard.
- `WRITEUP.md`: Design rationale, attribute choices, modeling decisions, and limitations.
- `requirements.txt`: Python dependencies (used to recreate the venv).

## Quick Start - API & Dashboard (recommended)

1. Create and activate a Python virtual environment and install dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1   # PowerShell
   pip install -r requirements.txt
   ```

2. Start the FastAPI server (two options):

   - Using uvicorn (recommended):
     ```powershell
     uvicorn app:app --reload --host 127.0.0.1 --port 8000
     ```

   - Or run the script directly:
     ```powershell
     .\.venv\Scripts\python.exe app.py
     ```

3. Open the dashboard in your browser:

   - Dashboard: http://127.0.0.1:8000/
   - OpenAPI docs: http://127.0.0.1:8000/docs

4. API endpoints:

   - `GET /api/hotels` — returns a (limited) list of hotel IDs.
   - `GET /api/hotels/{hotel_id}/attributes` — returns tiers and evidence sentences for the hotel.

## How it works (high level)

- The notebook builds sentence-level weak labels by keyword matching and simple sentiment heuristics and saves a sample under `artifacts/labeled_sentence_sample.csv`.
- The FastAPI server (`app.py`) loads that CSV and computes hotel-level scores and tier buckets from sentence-level labels (no trained transformer models required for the demo).
- The `dashboard.html` provides a lightweight UI to search hotels, view tiers and clickable evidence sentences.

## Notes & Next Steps

- The current demo uses weak supervision only; for production you should fine-tune per-attribute classifiers and replace heuristic aggregation with model predictions.
- If you'd like, I can: (a) create a `main.py` shim for the `uvicorn main:app` pattern, (b) add a simple health endpoint, or (c) package a demo Dockerfile.

## Troubleshooting

- If `uvicorn main:app --reload` fails with `Could not import module "main"`, point to `app:app` instead or create `main.py` that imports `app`.
- If the port is in use, change `--port` (e.g., `--port 8001`) or stop the conflicting process.

## Recreating the environment

Install the pinned dependencies listed in `requirements.txt` into a clean virtualenv as shown above.

---

If you want, I can update the `requirements.txt` to pin exact versions, add a `main.py` shim, or add a Dockerfile — which would you prefer?
