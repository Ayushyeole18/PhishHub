# RUN ME FIRST — Step-by-Step Guide to Reproduce PhishGuard

Follow these steps in order. Do not skip Step 1 — the Streamlit app and docs rely on the real models and JSON metrics produced by your own notebook run.

1. **Train & evaluate in Google Colab:**
   - Open https://colab.research.google.com/ and upload `notebooks/phishguard_colab.ipynb` (or open it directly from your GitHub repo).
   - Upload `phishguard_core.py` to Colab's left-hand Files panel (or let Cell `(b)` prompt you to upload it).
   - Click **Runtime -> Run all**.
   - Confirm Cell `(c)` prints `ALL SMOKE TESTS PASSED!` and check that the notebook did **not** enter `DEMO ONLY` mode.
   - Wait for completion (designed to finish in under 30 minutes on free Colab CPU).

2. **Download the artifacts archive:**
   - The last cell creates and downloads `phishguard_artifacts.zip` containing `models/` and `reports/`.

3. **Unzip into your repository root:**
   ```bash
   unzip -o phishguard_artifacts.zip -d .
   ```
   Verify you now have `models/url_model.joblib`, `models/email_model.joblib`, and `reports/*.json` + `reports/*.png`.

4. **Generate all documentation from your real metrics:**
   ```bash
   python generate_docs.py
   ```
   This builds `docs/RESULTS.md`, `docs/PROJECT_EXPLAINED.md`, `docs/INTERVIEW_QA.md`, and updates the results table in `README.md`.

5. **Run the Streamlit web app locally:**
   ```bash
   pip install -r requirements.txt
   streamlit run app/app.py
   ```
   Open the local URL shown in your terminal and test all four sidebar pages (`Detector`, `Robustness Lab`, `Model Report`, `About`).

6. **Run the automated unit tests:**
   ```bash
   pytest -v tests/test_core.py
   ```
   Confirm every test passes before committing.

7. **Push to GitHub and deploy live:**
   - Follow [`DEPLOY.md`](DEPLOY.md) to push your repo, check green CI in GitHub Actions, deploy on Streamlit Community Cloud, and paste your live URL into `README.md`.
