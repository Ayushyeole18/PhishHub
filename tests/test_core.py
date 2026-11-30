"""
tests/test_core.py
------------------
Automated unit tests for phishguard_core.py.
Verifies:
  - Fixed-length URL feature extraction with zero NaN/Inf values
  - Safe URL defanging (no clickable scheme or raw dots)
  - Every URL and email mutation strictly modifies its input
  - Prediction helpers return probabilities in [0, 1] and valid verdicts
  - Zero network calls are attempted during offline URL analysis
"""

from __future__ import annotations

import math
import socket
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Make repository root importable when pytest runs from any working directory.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import phishguard_core as pg  # noqa: E402


SAMPLE_URLS = [
    "http://paypal-secure-login.verify-account.xyz:8080/update//confirm?id=8923&next=bank#top",
    "https://www.wikipedia.org/wiki/Machine_learning",
    "http://192.168.1.50/signin",
    "xn--pypal-4ve.com/login",
    "",
    "http://[broken-ipv6/login",
]


def test_url_features_length_and_no_nan() -> None:
    """Every URL (including empty/malformed) returns exactly len(FEATURE_NAMES) finite floats."""
    expected_len = len(pg.FEATURE_NAMES)
    assert expected_len == 29

    for url in SAMPLE_URLS:
        feats = pg.extract_url_features(url)
        assert len(feats) == expected_len, f"Wrong feature length for {url!r}"
        assert all(isinstance(v, float) and math.isfinite(v) for v in feats), (
            f"Non-finite feature value found for {url!r}: {feats}"
        )

    matrix = pg.extract_url_feature_matrix(SAMPLE_URLS)
    assert matrix.shape == (len(SAMPLE_URLS), expected_len)
    assert np.isfinite(matrix).all()


def test_specific_url_signals() -> None:
    """Sanity-check critical cybersecurity feature flags."""
    phish = pg.extract_url_features_dict(
        "http://paypal.evil-site.xyz:8080/login//verify?a=1&b=2#frag"
    )
    assert phish["is_https"] == 0.0
    assert phish["is_suspicious_tld"] == 1.0
    assert phish["brand_in_subdomain_or_path"] == 1.0
    assert phish["has_port"] == 1.0
    assert phish["has_double_slash_in_path"] == 1.0
    assert phish["suspicious_keyword_count"] >= 2.0

    ip_feats = pg.extract_url_features_dict("http://192.168.10.5/login")
    assert ip_feats["is_ip_host"] == 1.0

    puny_feats = pg.extract_url_features_dict("https://xn--pypal-4ve.com/")
    assert puny_feats["has_punycode"] == 1.0
    assert puny_feats["is_https"] == 1.0

    short_feats = pg.extract_url_features_dict("https://bit.ly/abc123")
    assert short_feats["is_shortener"] == 1.0


def test_defang_url() -> None:
    """Defanging must neutralize http/https schemes, dots, and @ symbols."""
    raw = "https://user@evil.xyz/login?next=http://a.b"
    safe = pg.defang_url(raw)
    assert safe.startswith("hxxps://")
    assert "." not in safe.replace("[.]", "")
    assert "@" not in safe.replace("[@]", "")
    assert pg.defang_url("") == ""


def test_all_url_mutations_change_input() -> None:
    """Every registered URL mutation must return a different non-empty URL."""
    base = "http://paypal-secure-login.verify-account.xyz/update/confirm?id=123"
    for name in pg.URL_MUTATIONS:
        mutated = pg.mutate_url(base, name)
        assert isinstance(mutated, str) and len(mutated) > 0
        assert mutated != base, f"URL mutation '{name}' did not change input"


def test_all_email_mutations_change_input() -> None:
    """Every registered email mutation must return a different non-empty string."""
    base = (
        "URGENT: Your bank account has been suspended! "
        "Click http://fake-bank.xyz/login immediately to verify your password."
    )
    for name in pg.EMAIL_MUTATIONS:
        mutated = pg.mutate_email(base, name)
        assert isinstance(mutated, str) and len(mutated) > 0
        assert mutated != base, f"Email mutation '{name}' did not change input"


def test_clean_email_text_normalizes_html_urls_and_numbers() -> None:
    """Email cleaning must strip HTML, remove dataset headers, and normalize URLs/numbers."""
    raw = (
        "X-Origin: Enron\n"
        "<html><body><p>Click <a href='http://evil.xyz'>http://evil.xyz/login</a> "
        "within 24 hours! Invoice 987654.</p></body></html>"
    )
    cleaned = pg.clean_email_text(raw)
    assert "x-origin" not in cleaned
    assert "<html>" not in cleaned
    assert "<URL>" in cleaned
    assert "<NUM>" in cleaned


def test_predict_url_and_email_output_ranges() -> None:
    """Both prediction helpers must return probability in [0, 1], valid verdict, and reasons."""
    urls, y_url = pg.get_demo_url_dataset()
    X_url = pg.extract_url_feature_matrix(urls)
    url_clf = LogisticRegression(max_iter=1000)
    url_clf.fit(X_url, y_url)

    u_res = pg.predict_url("http://paypal-login.verify.xyz/password", model=url_clf, threshold=0.5)
    assert 0.0 <= u_res["probability"] <= 1.0
    assert u_res["verdict"] in {"PHISHING", "SUSPICIOUS", "LIKELY SAFE"}
    assert len(u_res["reasons"]) > 0
    assert u_res["defanged_url"].startswith("hxxp://")

    emails, y_email = pg.get_demo_email_dataset()
    cleaned_emails = [pg.clean_email_text(e) for e in emails]
    email_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(token_pattern=r"(?u)(?:<url>|<num>|\b\w\w+\b)")),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    email_pipe.fit(cleaned_emails, y_email)

    e_res = pg.predict_email(
        "URGENT: Verify your bank password at http://fake.xyz/login now.",
        model_pipeline=email_pipe,
        threshold=0.5,
    )
    assert 0.0 <= e_res["probability"] <= 1.0
    assert e_res["verdict"] in {"PHISHING", "SUSPICIOUS", "LIKELY SAFE"}
    assert len(e_res["reasons"]) > 0


def test_no_network_calls_made(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify feature extraction and defanging make zero network requests."""
    def _forbid_network(*args, **kwargs):
        raise AssertionError("Network access is strictly forbidden in phishguard_core!")

    monkeypatch.setattr(socket, "create_connection", _forbid_network)
    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)

    for url in SAMPLE_URLS:
        feats = pg.extract_url_features(url)
        assert len(feats) == len(pg.FEATURE_NAMES)
        _ = pg.get_registered_domain(url)
        _ = pg.defang_url(url)
