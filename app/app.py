"""
app/app.py
----------
Single-file Streamlit application for PhishGuard ("A Phishing Detector That Questions Itself").
All feature extraction, cleaning, adversarial mutations, defanging, and prediction logic
are imported from phishguard_core.py — zero duplicated ML logic.

Run locally from the repository root:
    streamlit run app/app.py
"""

from __future__ import annotations

import html
import sys
from pathlib import Path
from typing import Any, Optional

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

# Ensure repository root is importable whether launched from repo root or app/.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import phishguard_core as pg  # noqa: E402

MODELS_DIR = REPO_ROOT / "models"
REPORTS_DIR = REPO_ROOT / "reports"
CSS_PATH = Path(__file__).resolve().parent / "style.css"

URL_MODEL_PATH = MODELS_DIR / "url_model.joblib"
EMAIL_MODEL_PATH = MODELS_DIR / "email_model.joblib"

DISCLAIMER_TEXT = "Educational project. Not a replacement for production email security."


# ---------------------------------------------------------------------------
# Page Setup & Styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="PhishGuard — Self-Questioning Phishing Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def load_css() -> None:
    """Inject custom dark-theme CSS if app/style.css exists."""
    if CSS_PATH.exists():
        css_text = CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_url_model(path_str: str) -> Optional[Any]:
    """Load the serialized URL classifier from disk using Streamlit resource cache."""
    p = Path(path_str)
    if not p.exists():
        return None
    try:
        return joblib.load(p)
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def load_email_model(path_str: str) -> Optional[Any]:
    """Load the serialized Email TF-IDF pipeline from disk using Streamlit resource cache."""
    p = Path(path_str)
    if not p.exists():
        return None
    try:
        return joblib.load(p)
    except Exception:
        return None


def get_default_threshold(task: str) -> float:
    """Read the recommended threshold from reports/thresholds.json, defaulting to 0.50."""
    thresh_report = pg.load_json_report(REPORTS_DIR / "thresholds.json")
    if thresh_report and isinstance(thresh_report.get(task), dict):
        val = thresh_report[task].get("recommended_threshold")
        if isinstance(val, (int, float)) and 0.05 <= float(val) <= 0.95:
            return round(float(val), 2)
    return 0.50


def render_demo_banner_if_needed() -> None:
    """Display a prominent warning banner whenever reports were generated in DEMO MODE."""
    if pg.is_demo_mode(REPORTS_DIR):
        st.markdown(
            "<div class='pg-demo-banner'>"
            "DEMO ONLY — NOT REAL RESULTS. All online dataset downloads failed during the last "
            "training run, so these models and metrics come from a tiny built-in sample. "
            "Re-run notebooks/phishguard_colab.ipynb with internet access before presenting results."
            "</div>",
            unsafe_allow_html=True,
        )


def render_verdict_badge(label: str) -> str:
    """Return safe HTML for a colored PHISHING / SUSPICIOUS / LIKELY SAFE badge."""
    safe_label = html.escape(label)
    if label == "PHISHING":
        cls = "pg-badge pg-badge-phishing"
    elif label == "SUSPICIOUS":
        cls = "pg-badge pg-badge-suspicious"
    else:
        cls = "pg-badge pg-badge-safe"
    return f"<span class='{cls}'>{safe_label}</span>"


def render_contribution_chart(contributions: list[tuple[str, float]], title: str) -> None:
    """Render a compact dark-themed horizontal bar chart of feature/token contributions."""
    if not contributions:
        st.info("No feature contributions available for this input.")
        return

    top_items = contributions[:8][::-1]
    labels = [item[0] for item in top_items]
    values = [item[1] for item in top_items]
    colors = ["#F87171" if v >= 0 else "#34D399" for v in values]

    fig, ax = plt.subplots(figsize=(7, 3.4), facecolor="#161B26")
    ax.set_facecolor("#161B26")
    ax.barh(labels, values, color=colors, edgecolor="none", height=0.62)
    ax.axvline(0.0, color="#64748B", linewidth=0.9)
    ax.set_title(title, color="#E6EDF3", fontsize=11, pad=10)
    ax.set_xlabel("Direction: + pushes toward PHISHING | - pushes toward SAFE", color="#94A3B8", fontsize=9)
    ax.tick_params(colors="#E6EDF3", labelsize=9)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#263042")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def render_missing_models_notice(missing_names: list[str]) -> None:
    """Show a friendly setup guide when trained model files have not been placed in models/."""
    names_str = ", ".join(missing_names)
    st.warning(
        f"Missing model file(s): **{names_str}**.\n\n"
        "To generate them:\n"
        "1. Open `notebooks/phishguard_colab.ipynb` in Google Colab and click **Runtime -> Run all**.\n"
        "2. Download `phishguard_artifacts.zip` produced by the last cell.\n"
        "3. Unzip `models/` and `reports/` into the root of this repository.\n"
        "4. Refresh this page."
    )


def render_disclaimer() -> None:
    """Render the mandatory educational disclaimer at the bottom of every page."""
    st.markdown(f"<div class='pg-disclaimer'>{html.escape(DISCLAIMER_TEXT)}</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Page 1: Detector (URL + Email Tabs)
# ---------------------------------------------------------------------------

def page_detector(url_model: Optional[Any], email_model: Optional[Any]) -> None:
    st.title("PhishGuard Detector")
    st.caption("Text-only phishing triage with local explainability. Suspicious URLs are never fetched and always displayed defanged.")
    render_demo_banner_if_needed()

    tab_url, tab_email = st.tabs(["URL Detector", "Email Detector"])

    # --- URL Detector Tab ---
    with tab_url:
        if url_model is None:
            render_missing_models_notice(["models/url_model.joblib"])
        else:
            col_in, col_cfg = st.columns([3, 1])
            with col_in:
                url_input = st.text_input(
                    "Enter a URL to inspect (analyzed as text only — never visited)",
                    placeholder="http://paypal-secure-login.verify-account.xyz/update?id=123",
                    key="detector_url_input",
                )
            with col_cfg:
                url_threshold = st.slider(
                    "Decision threshold",
                    min_value=0.10,
                    max_value=0.90,
                    value=get_default_threshold("url"),
                    step=0.05,
                    key="detector_url_thresh",
                    help="Lower thresholds catch more phishing (higher recall) at the cost of more false alarms.",
                )

            sample_col1, sample_col2 = st.columns(2)
            with sample_col1:
                if st.button("Load sample suspicious URL", key="btn_sample_phish_url"):
                    st.session_state["detector_url_override"] = (
                        "http://paypal-secure-login.verify-account.xyz:8080/update//confirm?id=8923"
                    )
            with sample_col2:
                if st.button("Load sample benign URL", key="btn_sample_safe_url"):
                    st.session_state["detector_url_override"] = "https://docs.python.org/3/library/urllib.parse.html"

            effective_url = url_input.strip() if url_input.strip() else st.session_state.get("detector_url_override", "")
            analyze_url_clicked = st.button("Analyze URL", type="primary", key="btn_analyze_url")

            if analyze_url_clicked or effective_url:
                if not effective_url:
                    st.info("Paste a URL above or click a sample button to run an inspection.")
                elif len(effective_url) < 3 or " " in effective_url:
                    st.warning("That does not look like a valid single URL (URLs should not contain spaces).")
                else:
                    result = pg.predict_url(effective_url, model=url_model, threshold=url_threshold)
                    if result["raw_input_truncated"]:
                        st.info(f"Input exceeded {pg.MAX_URL_LENGTH} characters and was safely truncated.")

                    c1, c2, c3 = st.columns([1.2, 1, 1.3])
                    with c1:
                        st.markdown(
                            f"<div class='pg-card pg-card-accent'>"
                            f"<div class='pg-muted'>Verdict</div>"
                            f"<div style='margin-top:0.4rem'>{render_verdict_badge(result['verdict'])}</div>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                    with c2:
                        st.markdown(
                            f"<div class='pg-card'>"
                            f"<div class='pg-muted'>Phishing Probability</div>"
                            f"<div style='font-size:1.75rem;font-weight:700;color:#22D3EE'>"
                            f"{result['probability'] * 100:.1f}%</div>"
                            f"<div class='pg-muted'>Threshold: {url_threshold:.2f}</div>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                    with c3:
                        st.markdown(
                            f"<div class='pg-card'>"
                            f"<div class='pg-muted'>Registered Domain</div>"
                            f"<div style='font-size:1.05rem;font-family:monospace;margin-top:0.35rem'>"
                            f"{html.escape(pg.defang_url(result['registered_domain']))}</div>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )

                    st.markdown("**Defanged URL (safe, non-clickable):**")
                    st.markdown(
                        f"<div class='pg-url-box'>{html.escape(result['defanged_url'])}</div>",
                        unsafe_allow_html=True,
                    )

                    chart_col, reason_col = st.columns([1.15, 1])
                    with chart_col:
                        render_contribution_chart(result["contributions"], "Top Local Feature Signals")
                    with reason_col:
                        st.markdown("#### Plain-English Reasons")
                        for item in result["reasons"]:
                            tag = "RISK" if item["direction"] == "risk" else "SAFE SIGNAL"
                            st.markdown(f"- **[{tag}]** {item['reason']}")

                    with st.expander("View all 29 extracted lexical features"):
                        feat_df = pd.DataFrame(
                            [{"Feature": k, "Value": v} for k, v in result["features"].items()]
                        )
                        st.dataframe(feat_df, use_container_width=True, hide_index=True)

    # --- Email Detector Tab ---
    with tab_email:
        if email_model is None:
            render_missing_models_notice(["models/email_model.joblib"])
        else:
            col_in, col_cfg = st.columns([3, 1])
            with col_in:
                email_input = st.text_area(
                    "Paste email subject and body text",
                    height=180,
                    placeholder="URGENT: Your account has been suspended. Click http://verify-now.xyz/login within 24 hours...",
                    key="detector_email_input",
                )
            with col_cfg:
                email_threshold = st.slider(
                    "Decision threshold",
                    min_value=0.10,
                    max_value=0.90,
                    value=get_default_threshold("email"),
                    step=0.05,
                    key="detector_email_thresh",
                )

            sample_e1, sample_e2 = st.columns(2)
            with sample_e1:
                if st.button("Load sample suspicious email", key="btn_sample_phish_email"):
                    st.session_state["detector_email_override"] = (
                        "URGENT: Your corporate password expires in 24 hours. "
                        "Verify your account immediately at http://office365-reset.top/signin "
                        "to prevent your mailbox from being locked."
                    )
            with sample_e2:
                if st.button("Load sample benign email", key="btn_sample_safe_email"):
                    st.session_state["detector_email_override"] = (
                        "Hi team, thanks for joining today's sprint planning session. "
                        "I shared the meeting notes and next week's milestones in the docs folder."
                    )

            effective_email = (
                email_input.strip()
                if email_input.strip()
                else st.session_state.get("detector_email_override", "")
            )
            analyze_email_clicked = st.button("Analyze Email", type="primary", key="btn_analyze_email")

            if analyze_email_clicked or effective_email:
                if not effective_email:
                    st.info("Paste an email above or click a sample button to run an inspection.")
                else:
                    result = pg.predict_email(effective_email, model_pipeline=email_model, threshold=email_threshold)
                    if result["raw_input_truncated"]:
                        st.info(f"Email exceeded {pg.MAX_EMAIL_LENGTH} characters and was safely truncated.")
                    if result["empty_after_cleaning"]:
                        st.warning("No readable words remained after stripping HTML tags and boilerplate.")

                    c1, c2 = st.columns([1.2, 1])
                    with c1:
                        st.markdown(
                            f"<div class='pg-card pg-card-accent'>"
                            f"<div class='pg-muted'>Verdict</div>"
                            f"<div style='margin-top:0.4rem'>{render_verdict_badge(result['verdict'])}</div>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                    with c2:
                        st.markdown(
                            f"<div class='pg-card'>"
                            f"<div class='pg-muted'>Phishing Probability</div>"
                            f"<div style='font-size:1.75rem;font-weight:700;color:#22D3EE'>"
                            f"{result['probability'] * 100:.1f}%</div>"
                            f"<div class='pg-muted'>Threshold: {email_threshold:.2f}</div>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )

                    chart_col, reason_col = st.columns([1.15, 1])
                    with chart_col:
                        render_contribution_chart(result["contributions"], "Top Contributing Email Terms")
                    with reason_col:
                        st.markdown("#### Plain-English Reasons")
                        for item in result["reasons"]:
                            tag = "RISK" if item["direction"] == "risk" else "SAFE SIGNAL"
                            st.markdown(f"- **[{tag}]** {item['reason']}")

                    with st.expander("View cleaned text sent to TF-IDF"):
                        st.code(result["cleaned_preview"] or "(empty)", language="text")


# ---------------------------------------------------------------------------
# Page 2: Robustness Lab (Interactive Evasion Testing)
# ---------------------------------------------------------------------------

def page_robustness_lab(url_model: Optional[Any], email_model: Optional[Any]) -> None:
    st.title("Robustness Lab")
    st.caption(
        "Test how easily simple attacker edits (evasion mutations) reduce PhishGuard's confidence "
        "or flip a PHISHING verdict to LIKELY SAFE."
    )
    render_demo_banner_if_needed()

    mode = st.radio("Choose detector to stress-test", ["URL Evasion", "Email Evasion"], horizontal=True)

    if mode == "URL Evasion":
        if url_model is None:
            render_missing_models_notice(["models/url_model.joblib"])
            return

        default_url = "http://paypal-secure-login.verify-account.xyz/update/confirm?id=89231"
        target_url = st.text_input("Base URL to mutate", value=default_url, key="lab_url_input")
        threshold = st.slider("Threshold", 0.10, 0.90, get_default_threshold("url"), 0.05, key="lab_url_thresh")
        selected_muts = st.multiselect(
            "Select URL mutations to test",
            options=list(pg.URL_MUTATIONS.keys()),
            default=["http_to_https", "remove_keywords", "swap_tld_to_com", "combined"],
        )

        if st.button("Run URL Evasion Test", type="primary"):
            if not target_url.strip():
                st.warning("Enter a URL first.")
                return
            if not selected_muts:
                st.warning("Select at least one mutation.")
                return

            base_res = pg.predict_url(target_url, model=url_model, threshold=threshold)
            st.markdown(
                f"<div class='pg-card pg-card-accent'>"
                f"<strong>Original (defanged):</strong> <code>{html.escape(base_res['defanged_url'])}</code><br>"
                f"<strong>Probability:</strong> {base_res['probability'] * 100:.1f}% &nbsp;|&nbsp; "
                f"<strong>Verdict:</strong> {render_verdict_badge(base_res['verdict'])}"
                f"</div>",
                unsafe_allow_html=True,
            )

            rows = []
            for mut_name in selected_muts:
                mutated = pg.mutate_url(target_url, mut_name)
                mut_res = pg.predict_url(mutated, model=url_model, threshold=threshold)
                flipped = base_res["verdict"] != mut_res["verdict"]
                rows.append(
                    {
                        "Mutation": mut_name,
                        "Mutated URL (defanged)": mut_res["defanged_url"],
                        "Before Prob": f"{base_res['probability'] * 100:.1f}%",
                        "After Prob": f"{mut_res['probability'] * 100:.1f}%",
                        "Delta": f"{(mut_res['probability'] - base_res['probability']) * 100:+.1f} pp",
                        "After Verdict": mut_res["verdict"],
                        "Verdict Flipped?": "YES" if flipped else "No",
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    else:
        if email_model is None:
            render_missing_models_notice(["models/email_model.joblib"])
            return

        default_email = (
            "URGENT: Your bank account has been suspended due to unauthorized login. "
            "Click http://secure-bank-auth.xyz/verify immediately to confirm your password within 24 hours."
        )
        target_email = st.text_area("Base email to mutate", value=default_email, height=140, key="lab_email_input")
        threshold = st.slider("Threshold", 0.10, 0.90, get_default_threshold("email"), 0.05, key="lab_email_thresh")
        selected_muts = st.multiselect(
            "Select email mutations to test",
            options=list(pg.EMAIL_MUTATIONS.keys()),
            default=["remove_urgent_words", "synonym_swap", "add_benign_filler", "combined"],
        )

        if st.button("Run Email Evasion Test", type="primary"):
            if not target_email.strip():
                st.warning("Enter email text first.")
                return
            if not selected_muts:
                st.warning("Select at least one mutation.")
                return

            base_res = pg.predict_email(target_email, model_pipeline=email_model, threshold=threshold)
            st.markdown(
                f"<div class='pg-card pg-card-accent'>"
                f"<strong>Original Email Probability:</strong> {base_res['probability'] * 100:.1f}% &nbsp;|&nbsp; "
                f"<strong>Verdict:</strong> {render_verdict_badge(base_res['verdict'])}"
                f"</div>",
                unsafe_allow_html=True,
            )

            rows = []
            previews = []
            for mut_name in selected_muts:
                mutated = pg.mutate_email(target_email, mut_name)
                mut_res = pg.predict_email(mutated, model_pipeline=email_model, threshold=threshold)
                flipped = base_res["verdict"] != mut_res["verdict"]
                rows.append(
                    {
                        "Mutation": mut_name,
                        "Before Prob": f"{base_res['probability'] * 100:.1f}%",
                        "After Prob": f"{mut_res['probability'] * 100:.1f}%",
                        "Delta": f"{(mut_res['probability'] - base_res['probability']) * 100:+.1f} pp",
                        "After Verdict": mut_res["verdict"],
                        "Verdict Flipped?": "YES" if flipped else "No",
                    }
                )
                previews.append((mut_name, mutated))

            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            with st.expander("Inspect mutated email texts"):
                for name, text_preview in previews:
                    st.markdown(f"**{name}**")
                    st.code(text_preview, language="text")


# ---------------------------------------------------------------------------
# Page 3: Model Report (Reads reports/*.json + Saved Charts)
# ---------------------------------------------------------------------------

def _fmt_pct(val: Any) -> str:
    return f"{float(val) * 100:.2f}%" if isinstance(val, (int, float)) else "NOT AVAILABLE"


def page_model_report() -> None:
    st.title("Model Evaluation Report")
    st.caption("All numbers below are loaded directly from reports/*.json produced by the training notebook.")
    render_demo_banner_if_needed()

    data_sum = pg.load_json_report(REPORTS_DIR / "data_summary.json")
    gen = pg.load_json_report(REPORTS_DIR / "generalization.json")
    evasion = pg.load_json_report(REPORTS_DIR / "evasion.json")
    thresh = pg.load_json_report(REPORTS_DIR / "thresholds.json")

    if not any([data_sum, gen, evasion, thresh]):
        st.warning(
            "No JSON reports found in `reports/`. Run `notebooks/phishguard_colab.ipynb` "
            "and unzip the generated `reports/` folder into the repository root."
        )
        return

    # 1. Dataset Summary
    if data_sum:
        st.subheader("1. Dataset Summary")
        rows = []
        for label, key in [("URLs", "url_data"), ("Emails", "email_data")]:
            sec = data_sum.get(key, {})
            rows.append(
                {
                    "Task": label,
                    "Training Source": sec.get("train_source", "NOT AVAILABLE"),
                    "Cleaned Rows": sec.get("cleaned_rows", "NOT AVAILABLE"),
                    "Phishing": sec.get("phishing_count", "NOT AVAILABLE"),
                    "Benign": sec.get("benign_count", "NOT AVAILABLE"),
                    "OOD Test Rows": sec.get("ood_rows", "NOT AVAILABLE"),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # 2. Generalization (In-Distribution vs Out-of-Distribution)
    if gen:
        st.subheader("2. Generalization: In-Distribution vs Different Source (OOD)")
        rows = []
        for label, key in [("URL Classifier", "url"), ("Email Classifier", "email")]:
            sec = gen.get(key, {})
            in_d = sec.get("in_dist", {})
            ood = sec.get("ood", {})
            rows.append(
                {
                    "Model": f"{label} ({sec.get('selected_model', 'N/A')})",
                    "In-Dist Acc": _fmt_pct(in_d.get("accuracy")),
                    "In-Dist F1": _fmt_pct(in_d.get("f1")),
                    "In-Dist ROC-AUC": _fmt_pct(in_d.get("roc_auc")),
                    "OOD Acc": _fmt_pct(ood.get("accuracy")),
                    "OOD F1": _fmt_pct(ood.get("f1")),
                    "OOD ROC-AUC": _fmt_pct(ood.get("roc_auc")),
                    "F1 Drop": f"{sec.get('f1_drop', 0.0) * 100:+.2f} pp"
                    if isinstance(sec.get("f1_drop"), (int, float))
                    else "NOT AVAILABLE",
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        for key in ("url", "email"):
            warnings = gen.get(key, {}).get("leakage_warnings", [])
            for w in warnings:
                st.warning(f"[{key.upper()} Leakage Check] {w}")

    # 3. Evasion & Adversarial Training
    if evasion:
        st.subheader("3. Evasion & Adversarial Training Results")
        for label, key in [("URL Evasion", "url"), ("Email Evasion", "email")]:
            sec = evasion.get(key, {})
            muts = sec.get("mutations", {})
            if muts:
                st.markdown(f"**{label}** (tested on {sec.get('sample_size', 'N/A')} phishing items)")
                mrows = [
                    {
                        "Mutation": mname,
                        "Detection Before": _fmt_pct(mdata.get("before_rate")),
                        "Detection After": _fmt_pct(mdata.get("after_rate")),
                        "Evasion Rate": _fmt_pct(mdata.get("evasion_rate")),
                    }
                    for mname, mdata in muts.items()
                ]
                st.dataframe(pd.DataFrame(mrows), use_container_width=True, hide_index=True)

            adv = sec.get("adversarial_training", {})
            if adv:
                st.markdown(
                    f"- **Adversarial Training ({label})**: Combined-mutation recall "
                    f"`{_fmt_pct(adv.get('combined_mutation_recall_before'))}` -> "
                    f"`{_fmt_pct(adv.get('combined_mutation_recall_after'))}` | "
                    f"Clean F1 `{_fmt_pct(adv.get('clean_f1_before'))}` -> "
                    f"`{_fmt_pct(adv.get('clean_f1_after'))}`"
                )

    # 4. Threshold Tuning
    if thresh:
        st.subheader("4. Threshold Tuning & False Alarm Trade-Off")
        trows = []
        for label, key in [("URL", "url"), ("Email", "email")]:
            sec = thresh.get(key, {})
            trows.append(
                {
                    "Task": label,
                    "Default Thresh": sec.get("default_threshold", 0.5),
                    "Default Recall": _fmt_pct(sec.get("default_recall")),
                    "Default FP / 1,000 Benign": sec.get("default_fp_per_1000", "NOT AVAILABLE"),
                    "Recommended Thresh": sec.get("recommended_threshold", "NOT AVAILABLE"),
                    "Recommended Recall": _fmt_pct(sec.get("recommended_recall")),
                    "Recommended FP / 1,000 Benign": sec.get("recommended_fp_per_1000", "NOT AVAILABLE"),
                }
            )
        st.dataframe(pd.DataFrame(trows), use_container_width=True, hide_index=True)

    # 5. Saved Charts
    st.subheader("5. Saved Evaluation & Explainability Charts")
    chart_files = [
        ("URL Global Explainability", REPORTS_DIR / "url_explainability.png"),
        ("Email Global Explainability", REPORTS_DIR / "email_explainability.png"),
        ("URL Evasion Drop", REPORTS_DIR / "url_evasion.png"),
        ("Email Evasion Drop", REPORTS_DIR / "email_evasion.png"),
        ("Precision-Recall & Threshold Curves", REPORTS_DIR / "threshold_curves.png"),
    ]
    shown_any = False
    for caption, img_path in chart_files:
        if img_path.exists():
            st.image(str(img_path), caption=caption, use_container_width=True)
            shown_any = True
    if not shown_any:
        st.info("No PNG charts found in `reports/` yet.")


# ---------------------------------------------------------------------------
# Page 4: About
# ---------------------------------------------------------------------------

def page_about() -> None:
    st.title("About PhishGuard")
    render_demo_banner_if_needed()

    st.markdown(
        """
### What Makes PhishGuard Different?
Most student phishing detectors train one classifier on one dataset, celebrate 98% accuracy, and stop.
**PhishGuard questions itself** across three extra layers:
1. **Layer 1 — Explainability:** Every prediction surfaces the specific URL structure signals or email words pushing the score up or down, backed by global SHAP / coefficient charts.
2. **Layer 2 — Out-of-Distribution Generalization:** Both models are tested on a *different* data source (independent threat feeds / held-out sources) to measure real-world performance drop and detect dataset leakage.
3. **Layer 3 — Adversarial Robustness:** Both models are attacked with realistic evasion mutations (removing urgent words, swapping TLDs, adding benign filler, upgrading HTTP to HTTPS), followed by adversarial training to measure robustness gains vs clean-accuracy cost.

### Methodology
- **URL Classifier:** 29 lexical (text-only) features extracted offline without ever visiting any URL. Split by **registered domain** (`GroupShuffleSplit`) so variants of the same phishing domain do not leak across train and test sets.
- **Email Classifier:** Text cleaning (HTML stripping, dataset-header removal, `<URL>` and `<NUM>` normalization) followed by TF-IDF vectorization and regularized Logistic Regression / Complement Naive Bayes selected on validation data.

### Limitations & Honest Caveats
- **Text-only:** Does not inspect SPF/DKIM/DMARC authentication headers, domain age (WHOIS), TLS certificate transparency logs, redirects, or webpage DOM/screenshots.
- **Zero-day & lookalike risk:** Clean, newly registered domains with polite wording can evade lexical and bag-of-words detectors.
- **Model drift:** Phishing campaigns change weekly; static models degrade without continuous retraining and SOC analyst feedback.

### Ethics & Safety
- All suspicious URLs are analyzed strictly as strings and displayed **defanged** (`hxxp://`, `[.]`).
- Adversarial mutations are strictly defensive evaluation tests on public datasets to diagnose weaknesses — never used to craft or send attacks.
        """
    )


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    load_css()
    url_model = load_url_model(str(URL_MODEL_PATH))
    email_model = load_email_model(str(EMAIL_MODEL_PATH))

    with st.sidebar:
        st.markdown("## 🛡️ PhishGuard")
        st.caption("A Phishing Detector That Questions Itself")
        page = st.radio(
            "Navigation",
            options=["Detector", "Robustness Lab", "Model Report", "About"],
            index=0,
        )
        st.divider()
        st.markdown(f"**URL model:** {'Loaded' if url_model is not None else 'Missing'}")
        st.markdown(f"**Email model:** {'Loaded' if email_model is not None else 'Missing'}")
        st.caption(DISCLAIMER_TEXT)

    if page == "Detector":
        page_detector(url_model, email_model)
    elif page == "Robustness Lab":
        page_robustness_lab(url_model, email_model)
    elif page == "Model Report":
        page_model_report()
    else:
        page_about()

    render_disclaimer()


if __name__ == "__main__":
    main()
