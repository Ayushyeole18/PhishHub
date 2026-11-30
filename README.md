# 🛡️ PhishGuard — A Phishing Detector That Questions Itself

> **Educational project. Not a replacement for production email security.**

**Live Demo:** *(Replace this line with your Streamlit Community Cloud URL after following `DEPLOY.md`)*

## Summary

PhishGuard is an end-to-end machine learning phishing detector for **both URLs and email text**. Unlike typical single-dataset classifiers that report one inflated accuracy score and stop, PhishGuard audits itself through three diagnostic layers:

1. **Layer 1 — Explainability:** Plain-English local reasons for every prediction plus global SHAP / weight charts.
2. **Layer 2 — Out-of-Distribution Generalization:** Tests both classifiers on different data sources to measure real-world F1 drop and run automated leakage checks.
3. **Layer 3 — Adversarial Robustness:** Attacks both models with realistic evasion mutations (stripping urgency words, swapping TLDs, HTTP -> HTTPS, adding benign filler) and evaluates adversarial training trade-offs.

## Architecture

```mermaid
flowchart LR
    A[Public URL & Email Datasets<br/>+ OOD Threat Feeds] --> B[notebooks/phishguard_colab.ipynb]
    C[phishguard_core.py<br/>Single Shared Module] --> B
    C --> D[app/app.py<br/>Dark Streamlit UI]
    C --> E[tests/test_core.py<br/>Pytest CI]
    B --> F[models/*.joblib<br/>< 50 MB each]
    B --> G[reports/*.json + *.png]
    F --> D
    G --> D
    G --> H[generate_docs.py]
    H --> I[docs/RESULTS.md<br/>docs/PROJECT_EXPLAINED.md<br/>docs/INTERVIEW_QA.md]
```

## Latest Results (Auto-Filled by `generate_docs.py`)

<!-- RESULTS_START -->
Run `notebooks/phishguard_colab.ipynb`, unzip `models/` and `reports/`, and run `python generate_docs.py` to populate real results here.
<!-- RESULTS_END -->

## Local Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -v tests/test_core.py
streamlit run app/app.py
```

## How to Reproduce Everything

See [`RUN_ME_FIRST.md`](RUN_ME_FIRST.md) for the exact step-by-step workflow (Colab -> download zip -> `generate_docs.py` -> Streamlit -> pytest -> deploy).

## Limitations

- **Text-only inspection:** Never visits URLs and does not check SPF/DKIM/DMARC headers, WHOIS domain age, TLS certificates, attachments, or webpage screenshots.
- **Adversarial & zero-day limits:** Clean newly registered `.com` domains and polite Business Email Compromise (BEC) emails remain difficult for lexical/bag-of-words detectors.
- **Static models drift:** Real production pipelines require continuous retraining and SOC analyst feedback.

## Ethics & Safety

- All URLs are processed strictly as strings and displayed **defanged** (`hxxp://`, `[.]`) so they cannot be clicked.
- Evasion mutations are strictly defensive stress tests run locally on public datasets to measure and improve detector robustness.
