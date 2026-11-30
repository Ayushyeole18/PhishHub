"""
generate_docs.py
----------------
Reads reports/*.json produced by notebooks/phishguard_colab.ipynb, builds
conditional plain-English interpretations so wording stays accurate whether
metrics are strong or weak, and fills {{placeholder}} templates to generate:
  - docs/RESULTS.md
  - docs/PROJECT_EXPLAINED.md
  - docs/INTERVIEW_QA.md
  - README.md (updates the block between <!-- RESULTS_START --> and <!-- RESULTS_END -->)

Missing JSON keys are replaced with "NOT AVAILABLE".
If any report has demo=true, a prominent DEMO ONLY banner is prepended to every doc.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent
REPORTS_DIR = REPO_ROOT / "reports"
TEMPLATES_DIR = REPO_ROOT / "templates"
DOCS_DIR = REPO_ROOT / "docs"
README_PATH = REPO_ROOT / "README.md"

DEMO_BANNER = (
    "> **DEMO ONLY — NOT REAL RESULTS**\n"
    "> All online dataset downloads failed during the last training run (`demo=true`).\n"
    "> Numbers below come from the tiny built-in fallback sample and MUST NOT be presented\n"
    "> as real benchmark results. Re-run `notebooks/phishguard_colab.ipynb` with internet access.\n\n"
)

MISSING = "NOT AVAILABLE"


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file safely, returning an empty dict if missing or unreadable."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def get_nested(data: dict[str, Any], *keys: str) -> Any:
    """Safely traverse nested dict keys, returning None if any key is missing."""
    cur: Any = data
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def fmt_int(val: Any) -> str:
    return f"{int(val):,}" if isinstance(val, (int, float)) else MISSING


def fmt_pct(val: Any) -> str:
    return f"{float(val) * 100:.2f}%" if isinstance(val, (int, float)) else MISSING


def fmt_pp(val: Any) -> str:
    return f"{float(val) * 100:+.2f} percentage points" if isinstance(val, (int, float)) else MISSING


def fmt_float(val: Any, digits: int = 2) -> str:
    return f"{float(val):.{digits}f}" if isinstance(val, (int, float)) else MISSING


def fmt_str(val: Any) -> str:
    if val is None or val == "":
        return MISSING
    return str(val)


def fmt_cm(cm: Any) -> str:
    """Format a 2x2 confusion matrix [[TN, FP], [FN, TP]] into plain text."""
    if isinstance(cm, list) and len(cm) == 2 and all(isinstance(r, list) and len(r) == 2 for r in cm):
        tn, fp = cm[0]
        fn, tp = cm[1]
        return f"TN={tn:,}, FP={fp:,}, FN={fn:,}, TP={tp:,}"
    return MISSING


def interpret_ood_drop(task_label: str, f1_drop: Any, leakage_warnings: Any) -> str:
    """Generate honest conditional interpretation of generalization results."""
    if not isinstance(f1_drop, (int, float)):
        return f"Out-of-distribution {task_label} generalization results are NOT AVAILABLE yet."
    drop_pp = float(f1_drop) * 100.0
    warn_list = leakage_warnings if isinstance(leakage_warnings, list) else []
    if drop_pp <= 0.5:
        extra = f" Automated leakage checks flagged: {'; '.join(warn_list)}." if warn_list else ""
        return (
            f"The {task_label} model's F1 did not drop noticeably on the out-of-distribution set "
            f"({drop_pp:+.2f} percentage points); this is unusual in phishing detection and should "
            f"be treated as a signal to double-check for domain, template, or source leakage.{extra}"
        )
    if drop_pp <= 8.0:
        return (
            f"The {task_label} model's F1 dropped modestly by {drop_pp:.2f} percentage points on the "
            f"different-source test set, suggesting useful transferable signals alongside realistic distribution shift."
        )
    return (
        f"The {task_label} model's F1 dropped substantially by {drop_pp:.2f} percentage points on the "
        f"different-source test set, exposing real distribution shift that an in-distribution test alone would hide."
    )


def interpret_adv_training(task_label: str, adv: dict[str, Any]) -> str:
    """Generate honest conditional interpretation of adversarial training trade-offs."""
    gain = adv.get("robustness_gain")
    clean_delta = adv.get("clean_f1_delta")
    if not isinstance(gain, (int, float)) or not isinstance(clean_delta, (int, float)):
        return f"Adversarial training results for the {task_label} classifier are NOT AVAILABLE yet."
    gain_pp = float(gain) * 100.0
    clean_pp = float(clean_delta) * 100.0
    if gain_pp > 2.0:
        gain_phrase = f"improved combined-mutation recall by {gain_pp:+.2f} percentage points"
    elif gain_pp >= -0.5:
        gain_phrase = f"produced little change in combined-mutation recall ({gain_pp:+.2f} percentage points)"
    else:
        gain_phrase = f"reduced combined-mutation recall ({gain_pp:+.2f} percentage points), showing that naive augmentation did not help"

    if clean_pp < -1.0:
        cost_phrase = f"at a clean-test F1 cost of {clean_pp:.2f} percentage points"
    else:
        cost_phrase = f"with minimal clean-test F1 change ({clean_pp:+.2f} percentage points)"
    return f"Adversarial training on {task_label} {gain_phrase}, {cost_phrase}."


def build_evasion_table(mutations: Any) -> str:
    """Build a markdown table of before/after detection and evasion rates."""
    if not isinstance(mutations, dict) or not mutations:
        return "| Mutation | Before Detection | After Detection | Evasion Rate |\n| --- | --- | --- | --- |\n| NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |"
    lines = [
        "| Mutation | Before Detection | After Detection | Evasion Rate |",
        "| --- | --- | --- | --- |",
    ]
    for name, stats in mutations.items():
        if not isinstance(stats, dict):
            continue
        lines.append(
            f"| `{name}` | {fmt_pct(stats.get('before_rate'))} | "
            f"{fmt_pct(stats.get('after_rate'))} | {fmt_pct(stats.get('evasion_rate'))} |"
        )
    return "\n".join(lines)


def find_strongest_mutation(mutations: Any) -> tuple[str, str]:
    """Return (mutation_name, formatted_evasion_rate) for the hardest-hitting mutation."""
    if not isinstance(mutations, dict) or not mutations:
        return (MISSING, MISSING)
    best_name = None
    best_rate = -1.0
    for name, stats in mutations.items():
        if isinstance(stats, dict) and isinstance(stats.get("evasion_rate"), (int, float)):
            if float(stats["evasion_rate"]) > best_rate:
                best_rate = float(stats["evasion_rate"])
                best_name = name
    if best_name is None:
        return (MISSING, MISSING)
    return (best_name, fmt_pct(best_rate))


def build_context() -> tuple[dict[str, str], bool]:
    """Read all reports/*.json files and build the flat placeholder dictionary."""
    data_sum = load_json(REPORTS_DIR / "data_summary.json")
    gen = load_json(REPORTS_DIR / "generalization.json")
    evasion = load_json(REPORTS_DIR / "evasion.json")
    thresh = load_json(REPORTS_DIR / "thresholds.json")
    expl = load_json(REPORTS_DIR / "explainability.json")

    demo = any(bool(r.get("demo")) for r in (data_sum, gen, evasion, thresh, expl) if r)

    u_best_mut, u_best_mut_rate = find_strongest_mutation(get_nested(evasion, "url", "mutations"))
    e_best_mut, e_best_mut_rate = find_strongest_mutation(get_nested(evasion, "email", "mutations"))

    u_top_feats = get_nested(expl, "url_top_features")
    u_top_feats_str = (
        ", ".join(f"`{x['feature']}`" for x in u_top_feats[:5] if isinstance(x, dict) and "feature" in x)
        if isinstance(u_top_feats, list) and u_top_feats
        else MISSING
    )
    e_top_phish = get_nested(expl, "email_top_phishing_tokens")
    e_top_phish_str = (
        ", ".join(f"`{x['token']}`" for x in e_top_phish[:6] if isinstance(x, dict) and "token" in x)
        if isinstance(e_top_phish, list) and e_top_phish
        else MISSING
    )
    e_top_benign = get_nested(expl, "email_top_benign_tokens")
    e_top_benign_str = (
        ", ".join(f"`{x['token']}`" for x in e_top_benign[:6] if isinstance(x, dict) and "token" in x)
        if isinstance(e_top_benign, list) and e_top_benign
        else MISSING
    )

    u_notes = get_nested(data_sum, "url_data", "cleaning_notes")
    e_notes = get_nested(data_sum, "email_data", "cleaning_notes")
    u_warns = get_nested(gen, "url", "leakage_warnings")
    e_warns = get_nested(gen, "email", "leakage_warnings")

    def _join_or_none(items: Any, empty_msg: str) -> str:
        if not isinstance(items, list):
            return MISSING
        return "; ".join(str(x) for x in items) if items else empty_msg

    ctx: dict[str, str] = {
        "DEMO_BANNER": DEMO_BANNER if demo else "",
        "GENERATED_AT": fmt_str(data_sum.get("generated_at")),
        # Dataset summary — URLs
        "URL_TRAIN_SOURCE": fmt_str(get_nested(data_sum, "url_data", "train_source")),
        "URL_OOD_PHISH_SOURCE": fmt_str(get_nested(data_sum, "url_data", "ood_phish_source")),
        "URL_OOD_BENIGN_SOURCE": fmt_str(get_nested(data_sum, "url_data", "ood_benign_source")),
        "URL_RAW_ROWS": fmt_int(get_nested(data_sum, "url_data", "raw_rows")),
        "URL_CLEANED_ROWS": fmt_int(get_nested(data_sum, "url_data", "cleaned_rows")),
        "URL_DUPS_REMOVED": fmt_int(get_nested(data_sum, "url_data", "duplicates_removed")),
        "URL_NANS_REMOVED": fmt_int(get_nested(data_sum, "url_data", "nans_removed")),
        "URL_PHISH_COUNT": fmt_int(get_nested(data_sum, "url_data", "phishing_count")),
        "URL_BENIGN_COUNT": fmt_int(get_nested(data_sum, "url_data", "benign_count")),
        "URL_PHISH_RATE": fmt_pct(get_nested(data_sum, "url_data", "phishing_rate")),
        "URL_UNIQUE_DOMAINS": fmt_int(get_nested(data_sum, "url_data", "unique_domains")),
        "URL_TRAIN_ROWS": fmt_int(get_nested(data_sum, "url_data", "train_rows")),
        "URL_VAL_ROWS": fmt_int(get_nested(data_sum, "url_data", "val_rows")),
        "URL_TEST_ROWS": fmt_int(get_nested(data_sum, "url_data", "test_rows")),
        "URL_OOD_ROWS": fmt_int(get_nested(data_sum, "url_data", "ood_rows")),
        "URL_CLEANING_NOTES": _join_or_none(u_notes, "No fallback caveats logged."),
        # Dataset summary — Emails
        "EMAIL_TRAIN_SOURCE": fmt_str(get_nested(data_sum, "email_data", "train_source")),
        "EMAIL_OOD_SOURCE": fmt_str(get_nested(data_sum, "email_data", "ood_source")),
        "EMAIL_OOD_SPLIT_TYPE": fmt_str(get_nested(data_sum, "email_data", "ood_split_type")),
        "EMAIL_RAW_ROWS": fmt_int(get_nested(data_sum, "email_data", "raw_rows")),
        "EMAIL_CLEANED_ROWS": fmt_int(get_nested(data_sum, "email_data", "cleaned_rows")),
        "EMAIL_DUPS_REMOVED": fmt_int(get_nested(data_sum, "email_data", "duplicates_removed")),
        "EMAIL_NANS_REMOVED": fmt_int(get_nested(data_sum, "email_data", "nans_removed")),
        "EMAIL_PHISH_COUNT": fmt_int(get_nested(data_sum, "email_data", "phishing_count")),
        "EMAIL_BENIGN_COUNT": fmt_int(get_nested(data_sum, "email_data", "benign_count")),
        "EMAIL_PHISH_RATE": fmt_pct(get_nested(data_sum, "email_data", "phishing_rate")),
        "EMAIL_TRAIN_ROWS": fmt_int(get_nested(data_sum, "email_data", "train_rows")),
        "EMAIL_VAL_ROWS": fmt_int(get_nested(data_sum, "email_data", "val_rows")),
        "EMAIL_TEST_ROWS": fmt_int(get_nested(data_sum, "email_data", "test_rows")),
        "EMAIL_OOD_ROWS": fmt_int(get_nested(data_sum, "email_data", "ood_rows")),
        "EMAIL_CLEANING_NOTES": _join_or_none(e_notes, "No fallback caveats logged."),
        # Generalization — URL
        "URL_MODEL_NAME": fmt_str(get_nested(gen, "url", "selected_model")),
        "URL_CV_F1_MEAN": fmt_pct(get_nested(gen, "url", "cv_f1_mean")),
        "URL_CV_F1_STD": fmt_pct(get_nested(gen, "url", "cv_f1_std")),
        "URL_LR_IN_F1": fmt_pct(get_nested(gen, "url", "baseline_in_dist", "f1")),
        "URL_LR_IN_ACC": fmt_pct(get_nested(gen, "url", "baseline_in_dist", "accuracy")),
        "URL_IN_ACC": fmt_pct(get_nested(gen, "url", "in_dist", "accuracy")),
        "URL_IN_PREC": fmt_pct(get_nested(gen, "url", "in_dist", "precision")),
        "URL_IN_REC": fmt_pct(get_nested(gen, "url", "in_dist", "recall")),
        "URL_IN_F1": fmt_pct(get_nested(gen, "url", "in_dist", "f1")),
        "URL_IN_AUC": fmt_pct(get_nested(gen, "url", "in_dist", "roc_auc")),
        "URL_IN_CM": fmt_cm(get_nested(gen, "url", "in_dist", "confusion_matrix")),
        "URL_OOD_ACC": fmt_pct(get_nested(gen, "url", "ood", "accuracy")),
        "URL_OOD_PREC": fmt_pct(get_nested(gen, "url", "ood", "precision")),
        "URL_OOD_REC": fmt_pct(get_nested(gen, "url", "ood", "recall")),
        "URL_OOD_F1": fmt_pct(get_nested(gen, "url", "ood", "f1")),
        "URL_OOD_AUC": fmt_pct(get_nested(gen, "url", "ood", "roc_auc")),
        "URL_OOD_CM": fmt_cm(get_nested(gen, "url", "ood", "confusion_matrix")),
        "URL_F1_DROP": fmt_pp(get_nested(gen, "url", "f1_drop")),
        "URL_DOMAIN_OVERLAP": fmt_int(get_nested(gen, "url", "domain_overlap_count")),
        "URL_LEAKAGE_WARNINGS": _join_or_none(u_warns, "None triggered."),
        "URL_OOD_INTERPRETATION": interpret_ood_drop("URL", get_nested(gen, "url", "f1_drop"), u_warns),
        # Generalization — Email
        "EMAIL_MODEL_NAME": fmt_str(get_nested(gen, "email", "selected_model")),
        "EMAIL_LR_VAL_F1": fmt_pct(get_nested(gen, "email", "candidate_val_f1", "LogisticRegression")),
        "EMAIL_NB_VAL_F1": fmt_pct(get_nested(gen, "email", "candidate_val_f1", "ComplementNB")),
        "EMAIL_IN_ACC": fmt_pct(get_nested(gen, "email", "in_dist", "accuracy")),
        "EMAIL_IN_PREC": fmt_pct(get_nested(gen, "email", "in_dist", "precision")),
        "EMAIL_IN_REC": fmt_pct(get_nested(gen, "email", "in_dist", "recall")),
        "EMAIL_IN_F1": fmt_pct(get_nested(gen, "email", "in_dist", "f1")),
        "EMAIL_IN_AUC": fmt_pct(get_nested(gen, "email", "in_dist", "roc_auc")),
        "EMAIL_IN_CM": fmt_cm(get_nested(gen, "email", "in_dist", "confusion_matrix")),
        "EMAIL_OOD_ACC": fmt_pct(get_nested(gen, "email", "ood", "accuracy")),
        "EMAIL_OOD_PREC": fmt_pct(get_nested(gen, "email", "ood", "precision")),
        "EMAIL_OOD_REC": fmt_pct(get_nested(gen, "email", "ood", "recall")),
        "EMAIL_OOD_F1": fmt_pct(get_nested(gen, "email", "ood", "f1")),
        "EMAIL_OOD_AUC": fmt_pct(get_nested(gen, "email", "ood", "roc_auc")),
        "EMAIL_OOD_CM": fmt_cm(get_nested(gen, "email", "ood", "confusion_matrix")),
        "EMAIL_F1_DROP": fmt_pp(get_nested(gen, "email", "f1_drop")),
        "EMAIL_EXACT_OVERLAP": fmt_int(get_nested(gen, "email", "exact_overlap_count")),
        "EMAIL_LEAKAGE_WARNINGS": _join_or_none(e_warns, "None triggered."),
        "EMAIL_OOD_INTERPRETATION": interpret_ood_drop("Email", get_nested(gen, "email", "f1_drop"), e_warns),
        # Evasion & Adversarial Training
        "URL_EVASION_SAMPLE": fmt_int(get_nested(evasion, "url", "sample_size")),
        "URL_EVASION_TABLE": build_evasion_table(get_nested(evasion, "url", "mutations")),
        "URL_STRONGEST_MUTATION": u_best_mut,
        "URL_STRONGEST_EVASION_RATE": u_best_mut_rate,
        "URL_ADV_CLEAN_BEFORE": fmt_pct(get_nested(evasion, "url", "adversarial_training", "clean_f1_before")),
        "URL_ADV_CLEAN_AFTER": fmt_pct(get_nested(evasion, "url", "adversarial_training", "clean_f1_after")),
        "URL_ADV_CLEAN_DELTA": fmt_pp(get_nested(evasion, "url", "adversarial_training", "clean_f1_delta")),
        "URL_ADV_COMB_BEFORE": fmt_pct(get_nested(evasion, "url", "adversarial_training", "combined_mutation_recall_before")),
        "URL_ADV_COMB_AFTER": fmt_pct(get_nested(evasion, "url", "adversarial_training", "combined_mutation_recall_after")),
        "URL_ADV_GAIN": fmt_pp(get_nested(evasion, "url", "adversarial_training", "robustness_gain")),
        "URL_ADV_INTERPRETATION": interpret_adv_training("URL", get_nested(evasion, "url", "adversarial_training") or {}),
        "EMAIL_EVASION_SAMPLE": fmt_int(get_nested(evasion, "email", "sample_size")),
        "EMAIL_EVASION_TABLE": build_evasion_table(get_nested(evasion, "email", "mutations")),
        "EMAIL_STRONGEST_MUTATION": e_best_mut,
        "EMAIL_STRONGEST_EVASION_RATE": e_best_mut_rate,
        "EMAIL_ADV_CLEAN_BEFORE": fmt_pct(get_nested(evasion, "email", "adversarial_training", "clean_f1_before")),
        "EMAIL_ADV_CLEAN_AFTER": fmt_pct(get_nested(evasion, "email", "adversarial_training", "clean_f1_after")),
        "EMAIL_ADV_CLEAN_DELTA": fmt_pp(get_nested(evasion, "email", "adversarial_training", "clean_f1_delta")),
        "EMAIL_ADV_COMB_BEFORE": fmt_pct(get_nested(evasion, "email", "adversarial_training", "combined_mutation_recall_before")),
        "EMAIL_ADV_COMB_AFTER": fmt_pct(get_nested(evasion, "email", "adversarial_training", "combined_mutation_recall_after")),
        "EMAIL_ADV_GAIN": fmt_pp(get_nested(evasion, "email", "adversarial_training", "robustness_gain")),
        "EMAIL_ADV_INTERPRETATION": interpret_adv_training("Email", get_nested(evasion, "email", "adversarial_training") or {}),
        # Explainability
        "URL_EXPL_METHOD": fmt_str(expl.get("url_method")),
        "URL_TOP_FEATURES": u_top_feats_str,
        "EMAIL_EXPL_METHOD": fmt_str(expl.get("email_method")),
        "EMAIL_TOP_PHISH_TOKENS": e_top_phish_str,
        "EMAIL_TOP_BENIGN_TOKENS": e_top_benign_str,
        # Thresholds
        "URL_REC_THRESH": fmt_float(get_nested(thresh, "url", "recommended_threshold")),
        "URL_DEF_RECALL": fmt_pct(get_nested(thresh, "url", "default_recall")),
        "URL_DEF_PREC": fmt_pct(get_nested(thresh, "url", "default_precision")),
        "URL_DEF_FP1000": fmt_float(get_nested(thresh, "url", "default_fp_per_1000")),
        "URL_REC_RECALL": fmt_pct(get_nested(thresh, "url", "recommended_recall")),
        "URL_REC_PREC": fmt_pct(get_nested(thresh, "url", "recommended_precision")),
        "URL_REC_FP1000": fmt_float(get_nested(thresh, "url", "recommended_fp_per_1000")),
        "EMAIL_REC_THRESH": fmt_float(get_nested(thresh, "email", "recommended_threshold")),
        "EMAIL_DEF_RECALL": fmt_pct(get_nested(thresh, "email", "default_recall")),
        "EMAIL_DEF_PREC": fmt_pct(get_nested(thresh, "email", "default_precision")),
        "EMAIL_DEF_FP1000": fmt_float(get_nested(thresh, "email", "default_fp_per_1000")),
        "EMAIL_REC_RECALL": fmt_pct(get_nested(thresh, "email", "recommended_recall")),
        "EMAIL_REC_PREC": fmt_pct(get_nested(thresh, "email", "recommended_precision")),
        "EMAIL_REC_FP1000": fmt_float(get_nested(thresh, "email", "recommended_fp_per_1000")),
    }
    return ctx, demo


_PLACEHOLDER_RE = re.compile(r"\{\{([A-Z0-9_]+)\}\}")


def render_template(template_text: str, ctx: dict[str, str], demo: bool) -> str:
    """Replace every {{KEY}} with ctx[KEY] or 'NOT AVAILABLE'. Ensure demo banner if demo=true."""
    rendered = _PLACEHOLDER_RE.sub(lambda m: ctx.get(m.group(1), MISSING), template_text)
    if demo and "DEMO ONLY — NOT REAL RESULTS" not in rendered:
        rendered = DEMO_BANNER + rendered
    return rendered


def update_readme_results(ctx: dict[str, str], demo: bool) -> None:
    """Update the auto-generated results block inside README.md if markers exist."""
    if not README_PATH.exists():
        return
    readme_text = README_PATH.read_text(encoding="utf-8")
    start_marker = "<!-- RESULTS_START -->"
    end_marker = "<!-- RESULTS_END -->"
    if start_marker not in readme_text or end_marker not in readme_text:
        return

    banner = DEMO_BANNER if demo else ""
    summary_block = (
        f"{start_marker}\n"
        f"{banner}"
        f"| Model | In-Dist F1 | OOD F1 | F1 Drop | Strongest Evasion Mutation | Adv. Training Gain |\n"
        f"| --- | --- | --- | --- | --- | --- |\n"
        f"| URL (`{ctx['URL_MODEL_NAME']}`) | {ctx['URL_IN_F1']} | {ctx['URL_OOD_F1']} | {ctx['URL_F1_DROP']} | "
        f"`{ctx['URL_STRONGEST_MUTATION']}` ({ctx['URL_STRONGEST_EVASION_RATE']}) | {ctx['URL_ADV_GAIN']} |\n"
        f"| Email (`{ctx['EMAIL_MODEL_NAME']}`) | {ctx['EMAIL_IN_F1']} | {ctx['EMAIL_OOD_F1']} | {ctx['EMAIL_F1_DROP']} | "
        f"`{ctx['EMAIL_STRONGEST_MUTATION']}` ({ctx['EMAIL_STRONGEST_EVASION_RATE']}) | {ctx['EMAIL_ADV_GAIN']} |\n\n"
        f"Full metrics, confusion matrices, and charts are in `docs/RESULTS.md`.\n"
        f"{end_marker}"
    )
    pattern = re.compile(re.escape(start_marker) + r".*?" + re.escape(end_marker), flags=re.DOTALL)
    updated = pattern.sub(summary_block, readme_text, count=1)
    README_PATH.write_text(updated, encoding="utf-8")
    print("Updated README.md results block.")


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    ctx, demo = build_context()

    targets = [
        ("RESULTS.md.tmpl", DOCS_DIR / "RESULTS.md"),
        ("PROJECT_EXPLAINED.md.tmpl", DOCS_DIR / "PROJECT_EXPLAINED.md"),
        ("INTERVIEW_QA.md.tmpl", DOCS_DIR / "INTERVIEW_QA.md"),
    ]
    for tmpl_name, out_path in targets:
        tmpl_path = TEMPLATES_DIR / tmpl_name
        if not tmpl_path.exists():
            print(f"WARNING: Template missing: {tmpl_path}")
            continue
        rendered = render_template(tmpl_path.read_text(encoding="utf-8"), ctx, demo)
        out_path.write_text(rendered, encoding="utf-8")
        print(f"Generated {out_path}")

    update_readme_results(ctx, demo)
    if demo:
        print("WARNING: Generated docs contain DEMO ONLY banners because reports have demo=true.")


if __name__ == "__main__":
    main()
