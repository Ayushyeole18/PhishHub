"""
phishguard_core.py
------------------
Single shared module for PhishGuard ("A Phishing Detector That Questions Itself").
Both the training notebook (notebooks/phishguard_colab.ipynb) and the Streamlit web
app (app/app.py) import every feature extractor, text cleaner, adversarial mutation,
defanging helper, and prediction/explanation function from this file so training and
inference stay 100% consistent.

SAFETY GUARANTEE:
This module NEVER connects to the internet or fetches any URL. All URL analysis is
strictly lexical (text-only), and tldextract is initialized with suffix_list_urls=()
so it never performs background HTTP downloads.
"""

from __future__ import annotations

import html
import ipaddress
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence
from urllib.parse import urlsplit, urlunsplit

import numpy as np

# Use tldextract in strict offline mode (suffix_list_urls=()) so no network call is ever made.
try:
    import tldextract  # type: ignore

    _TLD_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=())
except Exception:
    _TLD_EXTRACTOR = None


# ---------------------------------------------------------------------------
# Constants & Domain Knowledge Lists
# ---------------------------------------------------------------------------

MAX_URL_LENGTH: int = 4096
MAX_EMAIL_LENGTH: int = 20000

# Top-level domains (TLDs) frequently abused in phishing campaigns due to low cost or
# lax registration checks. A suspicious TLD is a weak signal on its own, never proof.
SUSPICIOUS_TLDS: frozenset[str] = frozenset(
    {
        "tk", "ml", "ga", "cf", "gq", "xyz", "top", "work", "click", "link",
        "zip", "mov", "country", "stream", "download", "racing", "win", "bid",
        "loan", "men", "date", "review", "party", "trade", "accountant",
        "science", "buzz", "icu", "cam", "rest", "cfd", "sbs", "ru", "cn",
        "su", "cc", "pw", "ws", "info", "biz",
    }
)

# Keywords commonly used in credential-harvesting URLs.
SUSPICIOUS_KEYWORDS: tuple[str, ...] = (
    "login",
    "verify",
    "secure",
    "account",
    "update",
    "bank",
    "confirm",
    "signin",
    "password",
    "wallet",
)

# Frequently impersonated brands. When one appears in a subdomain or path while the
# registered domain belongs to someone else (e.g., paypal.evil-site.xyz), it is a
# strong brand-impersonation indicator.
TARGET_BRANDS: tuple[str, ...] = (
    "paypal", "apple", "microsoft", "google", "amazon", "netflix",
    "facebook", "instagram", "chase", "wellsfargo", "bankofamerica",
    "citibank", "dhl", "fedex", "usps", "dropbox", "linkedin", "adobe",
    "icloud", "outlook", "office365", "coinbase", "binance", "steam",
    "whatsapp", "ebay", "americanexpress", "hsbc", "barclays", "santander",
)

# Well-known URL shortener domains that hide the true destination URL.
URL_SHORTENERS: frozenset[str] = frozenset(
    {
        "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd",
        "buff.ly", "adf.ly", "bit.do", "mcaf.ee", "rebrand.ly", "cutt.ly",
        "shorturl.at", "rb.gy", "tiny.cc", "lnkd.in", "db.tt", "qr.ae",
        "v.gd", "soo.gd", "s.id", "x.co",
    }
)

# Fixed-order list of all 29 lexical URL features.
# Never reorder without retraining the URL classifier.
FEATURE_NAMES: list[str] = [
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "count_dot",
    "count_hyphen",
    "count_underscore",
    "count_slash",
    "count_digit",
    "count_at",
    "count_question",
    "count_equal",
    "count_ampersand",
    "count_percent",
    "count_hash",
    "digit_to_letter_ratio",
    "is_ip_host",
    "has_at_symbol",
    "num_subdomains",
    "is_suspicious_tld",
    "is_https",
    "suspicious_keyword_count",
    "brand_in_subdomain_or_path",
    "is_shortener",
    "hostname_entropy",
    "path_entropy",
    "has_punycode",
    "has_double_slash_in_path",
    "has_port",
]

# Plain-English descriptions used in explainability charts and UI cards.
FEATURE_DESCRIPTIONS: dict[str, str] = {
    "url_length": "Total URL length (phishing links are often unusually long to hide the real host)",
    "hostname_length": "Hostname length (long hostnames often stuff fake brand words into subdomains)",
    "path_length": "Path length (deep paths can mimic legitimate web apps or hide redirect scripts)",
    "query_length": "Query string length (long tracking or base64-encoded email parameters)",
    "count_dot": "Number of dots (many dots often mean stacked deceptive subdomains)",
    "count_hyphen": "Number of hyphens (attackers chain words like secure-bank-login)",
    "count_underscore": "Number of underscores (uncommon in clean consumer URLs)",
    "count_slash": "Number of slashes (deep directory nesting)",
    "count_digit": "Number of digits (random IDs or lookalike numbers like paypa1)",
    "count_at": "Count of '@' symbols (can disguise the real destination host)",
    "count_question": "Count of '?' characters (query parameters)",
    "count_equal": "Count of '=' characters (key-value parameters in query strings)",
    "count_ampersand": "Count of '&' characters (multiple query parameters)",
    "count_percent": "Count of '%' characters (URL-encoded characters used to obfuscate text)",
    "count_hash": "Count of '#' characters (URL fragments)",
    "digit_to_letter_ratio": "Ratio of digits to letters (high ratios look machine-generated)",
    "is_ip_host": "Uses a raw IP address instead of a domain name",
    "has_at_symbol": "Contains '@' which browsers treat as userinfo before the real host",
    "num_subdomains": "Number of subdomain levels (e.g. login.secure.example.com has 2)",
    "is_suspicious_tld": "Uses a top-level domain frequently abused in phishing",
    "is_https": "Uses HTTPS (NOTE: HTTPS alone is NOT safe; many phishing sites use free TLS)",
    "suspicious_keyword_count": "Count of credential-harvesting keywords (login, verify, secure, etc.)",
    "brand_in_subdomain_or_path": "Mentions a known brand outside the actual registered domain",
    "is_shortener": "Uses a URL shortening service that hides the true destination",
    "hostname_entropy": "Shannon entropy (randomness) of the hostname",
    "path_entropy": "Shannon entropy (randomness) of the URL path",
    "has_punycode": "Uses punycode (xn--) which can hide lookalike international characters",
    "has_double_slash_in_path": "Contains '//' inside the path, often used in open redirects",
    "has_port": "Specifies an explicit network port number (e.g. :8080)",
}

# Benign reference baselines used for directional local explanation hints on tree models.
_BENIGN_FEATURE_BASELINE: dict[str, float] = {
    "url_length": 42.0,
    "hostname_length": 16.0,
    "path_length": 15.0,
    "query_length": 0.0,
    "count_dot": 2.0,
    "count_hyphen": 0.0,
    "count_underscore": 0.0,
    "count_slash": 3.0,
    "count_digit": 0.0,
    "count_at": 0.0,
    "count_question": 0.0,
    "count_equal": 0.0,
    "count_ampersand": 0.0,
    "count_percent": 0.0,
    "count_hash": 0.0,
    "digit_to_letter_ratio": 0.05,
    "is_ip_host": 0.0,
    "has_at_symbol": 0.0,
    "num_subdomains": 1.0,
    "is_suspicious_tld": 0.0,
    "is_https": 1.0,
    "suspicious_keyword_count": 0.0,
    "brand_in_subdomain_or_path": 0.0,
    "is_shortener": 0.0,
    "hostname_entropy": 3.1,
    "path_entropy": 2.5,
    "has_punycode": 0.0,
    "has_double_slash_in_path": 0.0,
    "has_port": 0.0,
}


# ---------------------------------------------------------------------------
# Safe URL Parsing & Lexical Feature Extraction
# ---------------------------------------------------------------------------

def shannon_entropy(text: str) -> float:
    """Compute Shannon entropy (bits per character) as a measure of text randomness."""
    if not text:
        return 0.0
    length = len(text)
    counts = Counter(text)
    entropy = 0.0
    for count in counts.values():
        prob = count / length
        entropy -= prob * math.log2(prob)
    return float(entropy)


def _is_ip_address(hostname: str) -> bool:
    """Return True if hostname is a literal IPv4 or IPv6 address."""
    if not hostname:
        return False
    cleaned = hostname.strip("[]")
    try:
        ipaddress.ip_address(cleaned)
        return True
    except ValueError:
        return False


def _safe_parse_url(raw_url: Any) -> dict[str, Any]:
    """
    Parse a URL string defensively without raising exceptions or making network calls.
    Tracks whether the original input explicitly used HTTPS.
    """
    if raw_url is None:
        text = ""
    else:
        text = str(raw_url).strip()

    truncated = len(text) > MAX_URL_LENGTH
    if truncated:
        text = text[:MAX_URL_LENGTH]

    lower_text = text.lower()
    explicit_https = lower_text.startswith("https://")
    has_scheme = bool(re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", text))
    parse_target = text if has_scheme or not text else f"http://{text}"

    try:
        parts = urlsplit(parse_target)
        scheme = (parts.scheme or "").lower()
        netloc = parts.netloc or ""
        path = parts.path or ""
        query = parts.query or ""
        fragment = parts.fragment or ""
    except ValueError:
        # Handle malformed brackets or illegal IPv6 literals gracefully.
        scheme = "https" if explicit_https else ("http" if lower_text.startswith("http://") else "")
        stripped = re.sub(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", "", text)
        slash_idx = stripped.find("/")
        if slash_idx == -1:
            netloc, path = stripped, ""
        else:
            netloc, path = stripped[:slash_idx], stripped[slash_idx:]
        query, fragment = "", ""

    # Strip optional userinfo (user:pass@host) when isolating the host section.
    host_port = netloc.rsplit("@", 1)[-1] if "@" in netloc else netloc

    # Detect explicit port without crashing on invalid ports like :abc or :99999.
    has_port = False
    hostname = host_port
    if host_port.startswith("["):
        # IPv6 literal, possibly with :port after closing bracket.
        bracket_end = host_port.find("]")
        if bracket_end != -1:
            hostname = host_port[1:bracket_end]
            remainder = host_port[bracket_end + 1 :]
            if remainder.startswith(":") and len(remainder) > 1:
                has_port = True
    elif ":" in host_port:
        host_candidate, port_candidate = host_port.rsplit(":", 1)
        if port_candidate:
            has_port = True
        hostname = host_candidate

    hostname = hostname.lower().strip(".")

    return {
        "raw": text,
        "truncated": truncated,
        "scheme": scheme,
        "explicit_https": explicit_https,
        "netloc": netloc,
        "hostname": hostname,
        "path": path,
        "query": query,
        "fragment": fragment,
        "has_port": has_port,
    }


def parse_domain_parts(hostname: str) -> tuple[str, str, str]:
    """
    Split a hostname into (subdomain, domain, suffix) without any network access.
    Uses offline tldextract first and falls back to the last two hostname labels.
    """
    host = (hostname or "").lower().strip(".")
    if not host or _is_ip_address(host):
        return ("", host, "")

    if _TLD_EXTRACTOR is not None:
        try:
            ext = _TLD_EXTRACTOR(host)
            if ext.domain or ext.suffix:
                return (ext.subdomain or "", ext.domain or "", ext.suffix or "")
        except Exception:
            pass

    # Fallback parser: treat the last label as TLD suffix and second-to-last as domain.
    labels = [lbl for lbl in host.split(".") if lbl]
    if len(labels) >= 2:
        suffix = labels[-1]
        domain = labels[-2]
        subdomain = ".".join(labels[:-2])
        return (subdomain, domain, suffix)
    return ("", host, "")


def get_registered_domain(url: str) -> str:
    """
    Return the registered domain (e.g. 'example.co.uk' or IP literal) for a URL.
    Used for brand-impersonation checks and domain-grouped train/test splitting.
    """
    parsed = _safe_parse_url(url)
    hostname = parsed["hostname"]
    if not hostname:
        return "unknown"
    if _is_ip_address(hostname):
        return hostname
    _, domain, suffix = parse_domain_parts(hostname)
    if domain and suffix:
        return f"{domain}.{suffix}"
    return hostname


def extract_url_features(url: str) -> list[float]:
    """
    Extract the 29 lexical URL features in the exact order of FEATURE_NAMES.
    Always returns finite floats with no NaNs and performs zero network calls.
    """
    parsed = _safe_parse_url(url)
    raw = parsed["raw"]
    hostname = parsed["hostname"]
    path = parsed["path"]
    query = parsed["query"]
    lower_raw = raw.lower()

    subdomain, domain, suffix = parse_domain_parts(hostname)
    registered_domain = f"{domain}.{suffix}" if (domain and suffix) else hostname

    # Character counts across the full raw URL.
    count_dot = float(raw.count("."))
    count_hyphen = float(raw.count("-"))
    count_underscore = float(raw.count("_"))
    count_slash = float(raw.count("/"))
    count_digit = float(sum(ch.isdigit() for ch in raw))
    count_letter = float(sum(ch.isalpha() for ch in raw))
    count_at = float(raw.count("@"))
    count_question = float(raw.count("?"))
    count_equal = float(raw.count("="))
    count_ampersand = float(raw.count("&"))
    count_percent = float(raw.count("%"))
    count_hash = float(raw.count("#"))

    if count_letter > 0:
        digit_to_letter_ratio = count_digit / count_letter
    elif count_digit > 0:
        digit_to_letter_ratio = count_digit
    else:
        digit_to_letter_ratio = 0.0

    is_ip_host = 1.0 if _is_ip_address(hostname) else 0.0
    has_at_symbol = 1.0 if "@" in raw else 0.0

    sub_labels = [lbl for lbl in subdomain.split(".") if lbl] if subdomain else []
    num_subdomains = float(len(sub_labels))

    # For multi-part suffixes like 'co.uk', check both full suffix and final label.
    final_tld = suffix.split(".")[-1] if suffix else ""
    is_suspicious_tld = 1.0 if (suffix in SUSPICIOUS_TLDS or final_tld in SUSPICIOUS_TLDS) else 0.0

    # NOTE: HTTPS alone is NOT a guarantee of safety. Most modern phishing pages use
    # free TLS certificates (e.g., Let's Encrypt). We include this feature so the model
    # can combine it with other signals, and we explicitly test http->https evasion.
    is_https = 1.0 if parsed["explicit_https"] else 0.0

    suspicious_keyword_count = float(sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in lower_raw))

    # Flag brand impersonation: brand appears in subdomain or path, NOT in registered domain.
    sub_and_path = f"{subdomain} {path}".lower()
    domain_lower = domain.lower()
    brand_in_subdomain_or_path = 0.0
    for brand in TARGET_BRANDS:
        if brand in sub_and_path and brand not in domain_lower:
            brand_in_subdomain_or_path = 1.0
            break

    is_shortener = 1.0 if (registered_domain in URL_SHORTENERS or hostname in URL_SHORTENERS) else 0.0

    hostname_entropy = shannon_entropy(hostname)
    path_entropy = shannon_entropy(path)
    has_punycode = 1.0 if "xn--" in hostname else 0.0
    has_double_slash_in_path = 1.0 if "//" in path else 0.0
    has_port = 1.0 if parsed["has_port"] else 0.0

    features = [
        float(len(raw)),
        float(len(hostname)),
        float(len(path)),
        float(len(query)),
        count_dot,
        count_hyphen,
        count_underscore,
        count_slash,
        count_digit,
        count_at,
        count_question,
        count_equal,
        count_ampersand,
        count_percent,
        count_hash,
        float(digit_to_letter_ratio),
        is_ip_host,
        has_at_symbol,
        num_subdomains,
        is_suspicious_tld,
        is_https,
        suspicious_keyword_count,
        brand_in_subdomain_or_path,
        is_shortener,
        hostname_entropy,
        path_entropy,
        has_punycode,
        has_double_slash_in_path,
        has_port,
    ]

    # Defensive guard: replace any unexpected non-finite float with 0.0.
    return [val if math.isfinite(val) else 0.0 for val in features]


def extract_url_features_dict(url: str) -> dict[str, float]:
    """Return URL features as a {feature_name: value} dictionary."""
    return dict(zip(FEATURE_NAMES, extract_url_features(url)))


def extract_url_feature_matrix(urls: Iterable[str]) -> np.ndarray:
    """Convert an iterable of URLs into a 2D float32 numpy array of shape (N, 29)."""
    rows = [extract_url_features(u) for u in urls]
    if not rows:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
    return np.asarray(rows, dtype=np.float32)


# ---------------------------------------------------------------------------
# Email Cleaning
# ---------------------------------------------------------------------------

_SCRIPT_STYLE_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", flags=re.IGNORECASE | re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"'\)\]]+", flags=re.IGNORECASE)
_NUMBER_RE = re.compile(r"\b\d+(?:[.,:/-]\d+)*\b")
_HEADER_LINE_RE = re.compile(
    r"^\s*(?:x-from|x-to|x-cc|x-bcc|x-folder|x-origin|x-filename|message-id|"
    r"return-path|received|mime-version|content-type|content-transfer-encoding|"
    r"delivered-to|dkim-signature|authentication-results|x-mailer|x-spam-[a-z-]+)\s*:.*$",
    flags=re.IGNORECASE | re.MULTILINE,
)
_FOOTER_LINE_RE = re.compile(
    r"(?:^[-_=]{3,}\s*(?:original message|forwarded message)\s*[-_=]{3,}$|"
    r"^\s*sent from my (?:iphone|ipad|android|mobile device).*$|"
    r"^\s*forwarded by .*$|"
    r"^\s*click here to unsubscribe.*$)",
    flags=re.IGNORECASE | re.MULTILINE,
)
_WHITESPACE_RE = re.compile(r"\s+")


def clean_email_text(text: Any, max_chars: int = MAX_EMAIL_LENGTH) -> str:
    """
    Clean raw email text before TF-IDF vectorization:
      1. Truncate very long messages to protect memory and latency.
      2. Unescape HTML entities and strip HTML tags/scripts/styles.
      3. Remove obvious dataset-specific email headers and generic footers
         (prevents the model from cheating on corpus artifacts like 'X-Origin: Enron').
      4. Lowercase text.
      5. Replace URLs with '<URL>' and standalone numbers with '<NUM>'.
      6. Collapse extra whitespace.
    """
    if text is None:
        return ""
    raw = str(text)
    if not raw or raw.lower() == "nan":
        return ""

    if len(raw) > max_chars:
        raw = raw[:max_chars]

    cleaned = html.unescape(raw)
    cleaned = _SCRIPT_STYLE_RE.sub(" ", cleaned)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _HEADER_LINE_RE.sub(" ", cleaned)
    cleaned = _FOOTER_LINE_RE.sub(" ", cleaned)
    cleaned = cleaned.lower()

    # Replace URLs with a single canonical token <URL> (never fetched or clicked).
    cleaned = _URL_RE.sub(" <URL> ", cleaned)
    # Normalize numbers so random invoice IDs or phone numbers do not explode vocabulary.
    cleaned = _NUMBER_RE.sub(" <NUM> ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


# ---------------------------------------------------------------------------
# Defanging & Verdict Helpers
# ---------------------------------------------------------------------------

def defang_url(url: Any) -> str:
    """
    Make a URL safe to display in reports or UIs so it cannot be accidentally clicked.
    Example: 'https://evil.xyz/login' -> 'hxxps://evil[.]xyz/login'
    """
    if url is None:
        return ""
    text = str(url).strip()
    if not text:
        return ""
    safe = re.sub(r"(?i)^https://", "hxxps://", text)
    safe = re.sub(r"(?i)^http://", "hxxp://", safe)
    safe = re.sub(r"(?i)^ftp://", "fxp://", safe)
    safe = safe.replace(".", "[.]").replace("@", "[@]")
    return safe


def verdict(prob: float, threshold: float = 0.5) -> str:
    """
    Convert a phishing probability in [0, 1] into a 3-level triage label:
      - 'PHISHING'    when prob >= threshold
      - 'SUSPICIOUS'  when prob is in the caution band below threshold
      - 'LIKELY SAFE' when prob is well below threshold
    """
    p = min(max(float(prob), 0.0), 1.0)
    t = min(max(float(threshold), 0.05), 0.99)
    suspicious_floor = max(0.05, t * 0.6)
    if p >= t:
        return "PHISHING"
    if p >= suspicious_floor:
        return "SUSPICIOUS"
    return "LIKELY SAFE"


# ---------------------------------------------------------------------------
# Adversarial URL Mutations (Layer 3: Robustness Testing)
# ---------------------------------------------------------------------------

def _rebuild_url(scheme: str, netloc: str, path: str, query: str, fragment: str) -> str:
    """Safely reassemble a URL from parsed components."""
    use_scheme = scheme or "http"
    return urlunsplit((use_scheme, netloc, path, query, fragment))


def mutate_url_remove_keywords(url: str) -> str:
    """Remove suspicious phishing keywords (login, verify, secure, etc.) from the URL."""
    original = str(url).strip()
    parsed = _safe_parse_url(original)
    scheme = parsed["scheme"] or "http"
    body = original[len(scheme) + 3 :] if original.lower().startswith(f"{scheme}://") else original

    mutated_body = body
    for kw in SUSPICIOUS_KEYWORDS:
        mutated_body = re.sub(kw, "", mutated_body, flags=re.IGNORECASE)
    # Clean up double separators left behind after stripping keywords.
    mutated_body = re.sub(r"[-_]{2,}", "-", mutated_body)
    mutated_body = re.sub(r"/{2,}", "/", mutated_body)
    mutated_body = mutated_body.lstrip("-_.")

    result = f"{scheme}://{mutated_body}" if original.lower().startswith(f"{scheme}://") else mutated_body
    if result == original:
        # Guarantee mutation changes input even if no keyword was present.
        sep = "" if original.endswith("/") else "/"
        result = f"{original}{sep}portal"
    return result


def mutate_url_http_to_https(url: str) -> str:
    """Upgrade http:// to https:// (tests whether the model over-relies on HTTPS)."""
    original = str(url).strip()
    if re.match(r"(?i)^http://", original):
        return re.sub(r"(?i)^http://", "https://", original, count=1)
    if re.match(r"(?i)^https://", original):
        # Already HTTPS: add 'www.' if missing, else strip 'www.' so mutation still changes input.
        if re.match(r"(?i)^https://www\.", original):
            return re.sub(r"(?i)^https://www\.", "https://", original, count=1)
        return re.sub(r"(?i)^https://", "https://www.", original, count=1)
    return f"https://{original}"


def mutate_url_add_trusted_brand(url: str) -> str:
    """Inject benign/trusted brand words into the path to confuse lexical signals."""
    original = str(url).strip()
    parsed = _safe_parse_url(original)
    scheme = parsed["scheme"] or "http"
    token = "google-docs-help" if "google" not in original.lower() else "wikipedia-reference"
    base_path = parsed["path"].rstrip("/")
    new_path = f"{base_path}/{token}"
    return _rebuild_url(scheme, parsed["netloc"], new_path, parsed["query"], parsed["fragment"])


def mutate_url_strip_query_shorten_path(url: str) -> str:
    """Remove query/fragment parameters and shorten deep paths to look cleaner."""
    original = str(url).strip()
    parsed = _safe_parse_url(original)
    scheme = parsed["scheme"] or "http"
    segments = [seg for seg in parsed["path"].split("/") if seg]
    short_path = f"/{segments[0][:8]}" if segments else ""
    result = _rebuild_url(scheme, parsed["netloc"], short_path, "", "")
    if result == original:
        result = _rebuild_url(scheme, parsed["netloc"], "/go", "", "")
    return result


def mutate_url_swap_tld_to_com(url: str) -> str:
    """Swap a suspicious or non-.com TLD to .com (or .org if already .com)."""
    original = str(url).strip()
    parsed = _safe_parse_url(original)
    scheme = parsed["scheme"] or "http"
    netloc = parsed["netloc"]
    hostname = parsed["hostname"]

    if not hostname or _is_ip_address(hostname):
        return f"{scheme}://portal-access.com{parsed['path'] or '/home'}"

    subdomain, domain, suffix = parse_domain_parts(hostname)
    target_tld = "org" if suffix == "com" else "com"
    if domain:
        new_host = f"{subdomain}.{domain}.{target_tld}" if subdomain else f"{domain}.{target_tld}"
    else:
        new_host = f"{hostname}.{target_tld}"

    new_netloc = netloc.replace(hostname, new_host, 1) if hostname in netloc else new_host
    result = _rebuild_url(scheme, new_netloc, parsed["path"], parsed["query"], parsed["fragment"])
    if result == original:
        result = f"{scheme}://alt-{new_host}{parsed['path']}"
    return result


def mutate_url_append_benign_path(url: str) -> str:
    """Append a benign-looking directory like /blog or /images to the URL path."""
    original = str(url).strip()
    parsed = _safe_parse_url(original)
    scheme = parsed["scheme"] or "http"
    base_path = parsed["path"].rstrip("/")
    addition = "/images" if base_path.endswith("/blog") else "/blog"
    return _rebuild_url(scheme, parsed["netloc"], f"{base_path}{addition}", parsed["query"], parsed["fragment"])


def mutate_url_char_tricks(url: str) -> str:
    """Apply lookalike character substitution (e.g., o->0, e->3, i->1) outside the scheme."""
    original = str(url).strip()
    scheme_match = re.match(r"^([a-zA-Z][a-zA-Z0-9+.-]*://)(.*)$", original)
    if scheme_match:
        prefix, body = scheme_match.group(1), scheme_match.group(2)
    else:
        prefix, body = "", original

    replacements = [("o", "0"), ("O", "0"), ("e", "3"), ("i", "1"), ("a", "4")]
    mutated = body
    changed = False
    for old_ch, new_ch in replacements:
        if old_ch in mutated:
            mutated = mutated.replace(old_ch, new_ch)
            changed = True
            break
    if not changed:
        mutated = f"{body}-0"
    return f"{prefix}{mutated}"


def mutate_url_combined(url: str) -> str:
    """Apply a realistic multi-step evasion chain combining several URL mutations."""
    step = mutate_url_http_to_https(url)
    step = mutate_url_swap_tld_to_com(step)
    step = mutate_url_remove_keywords(step)
    step = mutate_url_strip_query_shorten_path(step)
    step = mutate_url_append_benign_path(step)
    return step


URL_MUTATIONS: dict[str, Callable[[str], str]] = {
    "remove_keywords": mutate_url_remove_keywords,
    "http_to_https": mutate_url_http_to_https,
    "add_trusted_brand": mutate_url_add_trusted_brand,
    "strip_query_shorten_path": mutate_url_strip_query_shorten_path,
    "swap_tld_to_com": mutate_url_swap_tld_to_com,
    "append_benign_path": mutate_url_append_benign_path,
    "char_tricks": mutate_url_char_tricks,
    "combined": mutate_url_combined,
}


def mutate_url(url: str, mutation_name: str) -> str:
    """Apply a named URL mutation from URL_MUTATIONS."""
    if mutation_name not in URL_MUTATIONS:
        raise ValueError(f"Unknown URL mutation '{mutation_name}'. Valid options: {list(URL_MUTATIONS)}")
    return URL_MUTATIONS[mutation_name](url)


# ---------------------------------------------------------------------------
# Adversarial Email Mutations (Layer 3: Robustness Testing)
# ---------------------------------------------------------------------------

_URGENT_PATTERNS: tuple[str, ...] = (
    r"\burgent(?:ly)?\b",
    r"\bimmediately\b",
    r"\basap\b",
    r"\bact now\b",
    r"\bfinal notice\b",
    r"\blimited time\b",
    r"\b24 hours\b",
    r"\b48 hours\b",
    r"\bsuspended\b",
    r"\blocked\b",
    r"\bexpire[sd]?\b",
    r"\bwarning\b",
    r"\balert\b",
    r"\bunauthorized\b",
)

_SYNONYM_MAP: dict[str, str] = {
    "verify": "check",
    "account": "profile",
    "password": "passphrase",
    "suspended": "paused",
    "urgent": "timely",
    "click": "open",
    "bank": "institution",
    "confirm": "review",
    "login": "access",
    "security": "safety",
}

_BENIGN_FILLER: str = (
    "\n\nBest regards,\nWeekly Operations Digest\n"
    "Reminder: Our quarterly team lunch is scheduled for Thursday at noon in the main "
    "conference room. Please share your agenda notes for Friday's project planning meeting "
    "and review the updated office holiday calendar when you have a moment."
)


def mutate_email_remove_urgent_words(text: str) -> str:
    """Strip common fear/urgency trigger words from an email."""
    original = str(text)
    mutated = original
    for pattern in _URGENT_PATTERNS:
        mutated = re.sub(pattern, "", mutated, flags=re.IGNORECASE)
    mutated = re.sub(r"!+", ".", mutated)
    mutated = re.sub(r"[ \t]{2,}", " ", mutated).strip()
    if mutated == original.strip():
        mutated = f"For your convenience, please note: {original.strip()}"
    return mutated


def mutate_email_add_benign_filler(text: str) -> str:
    """Append benign workplace text to dilute phishing word frequencies (good-word attack)."""
    return f"{str(text).strip()}{_BENIGN_FILLER}"


def mutate_email_replace_url_text(text: str) -> str:
    """Replace explicit URLs with plain-text instructions so <URL> tokens disappear."""
    original = str(text)
    replacement = "visit our official portal by typing our company name into your browser"
    mutated = _URL_RE.sub(replacement, original)
    if mutated == original:
        mutated = f"{original.strip()} Please {replacement}."
    return mutated


def mutate_email_synonym_swap(text: str) -> str:
    """Swap top phishing words with softer everyday synonyms."""
    original = str(text)
    mutated = original
    for src, dst in _SYNONYM_MAP.items():
        mutated = re.sub(rf"\b{re.escape(src)}\b", dst, mutated, flags=re.IGNORECASE)
    if mutated == original:
        mutated = re.sub(r"\blink\b", "page", mutated, flags=re.IGNORECASE)
    if mutated == original:
        mutated = f"{original.strip()} Kindly review your profile details."
    return mutated


def mutate_email_combined(text: str) -> str:
    """Apply a realistic multi-step email evasion chain."""
    step = mutate_email_remove_urgent_words(text)
    step = mutate_email_synonym_swap(step)
    step = mutate_email_replace_url_text(step)
    step = mutate_email_add_benign_filler(step)
    return step


EMAIL_MUTATIONS: dict[str, Callable[[str], str]] = {
    "remove_urgent_words": mutate_email_remove_urgent_words,
    "add_benign_filler": mutate_email_add_benign_filler,
    "replace_url_text": mutate_email_replace_url_text,
    "synonym_swap": mutate_email_synonym_swap,
    "combined": mutate_email_combined,
}


def mutate_email(text: str, mutation_name: str) -> str:
    """Apply a named email mutation from EMAIL_MUTATIONS."""
    if mutation_name not in EMAIL_MUTATIONS:
        raise ValueError(f"Unknown email mutation '{mutation_name}'. Valid options: {list(EMAIL_MUTATIONS)}")
    return EMAIL_MUTATIONS[mutation_name](text)


# ---------------------------------------------------------------------------
# Explainability & Prediction Helpers
# ---------------------------------------------------------------------------

def _extract_positive_proba(model: Any, X: Any) -> float:
    """Safely obtain P(phishing=1) from any scikit-learn estimator or Pipeline."""
    probs = model.predict_proba(X)[0]
    if len(probs) >= 2:
        # Find the column corresponding to class 1 if classes_ is exposed.
        classes = getattr(model, "classes_", None)
        if classes is not None:
            classes_list = list(classes)
            if 1 in classes_list:
                return float(np.clip(probs[classes_list.index(1)], 0.0, 1.0))
        return float(np.clip(probs[1], 0.0, 1.0))
    # Edge case: single-class estimator.
    classes = getattr(model, "classes_", [0])
    return 1.0 if int(classes[0]) == 1 else 0.0


def _compute_url_contributions(
    features: list[float],
    model: Any,
    scaler: Any = None,
    feature_importances: Optional[Sequence[float]] = None,
) -> list[tuple[str, float]]:
    """
    Compute per-feature signed contributions for a single URL prediction.
    Positive values push toward PHISHING; negative values push toward SAFE.
    """
    X = np.asarray([features], dtype=np.float64)
    final_est = model
    X_for_est = X

    # Unwrap sklearn Pipeline if provided.
    if hasattr(model, "steps"):
        for _, step in model.steps[:-1]:
            X_for_est = step.transform(X_for_est)
        final_est = model.steps[-1][1]
    elif scaler is not None:
        X_for_est = scaler.transform(X_for_est)

    # Exact linear contribution for LogisticRegression.
    if hasattr(final_est, "coef_"):
        coefs = np.asarray(final_est.coef_, dtype=np.float64).ravel()
        vals = np.asarray(X_for_est, dtype=np.float64).ravel()
        if len(coefs) == len(FEATURE_NAMES):
            raw_contribs = coefs * vals
            pairs = [(FEATURE_NAMES[i], float(raw_contribs[i])) for i in range(len(FEATURE_NAMES))]
            pairs.sort(key=lambda item: abs(item[1]), reverse=True)
            return pairs

    # Fast, deterministic directional attribution for tree ensembles (RandomForest).
    importances = None
    if feature_importances is not None and len(feature_importances) == len(FEATURE_NAMES):
        importances = np.asarray(feature_importances, dtype=np.float64)
    elif hasattr(final_est, "feature_importances_"):
        imp = np.asarray(final_est.feature_importances_, dtype=np.float64).ravel()
        if len(imp) == len(FEATURE_NAMES):
            importances = imp

    if importances is None:
        importances = np.ones(len(FEATURE_NAMES), dtype=np.float64) / len(FEATURE_NAMES)

    pairs: list[tuple[str, float]] = []
    for i, name in enumerate(FEATURE_NAMES):
        val = features[i]
        base = _BENIGN_FEATURE_BASELINE.get(name, 0.0)
        if name == "is_https":
            # Missing HTTPS nudges toward risk; presence nudges slightly safe.
            direction = -0.5 if val >= 0.5 else 1.0
        elif base == 0.0:
            direction = min(val, 5.0) if val > 0 else -0.15
        else:
            direction = (val - base) / max(base, 1.0)
            direction = max(min(direction, 3.0), -1.5)
        pairs.append((name, float(importances[i] * direction)))

    pairs.sort(key=lambda item: abs(item[1]), reverse=True)
    return pairs


def build_url_reasons(
    features_dict: dict[str, float],
    contributions: Optional[Sequence[tuple[str, float]]] = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Build plain-English reasons explaining why a URL scored high or low risk."""
    reasons: list[dict[str, Any]] = []
    ordered = list(contributions) if contributions is not None else [
        (name, features_dict.get(name, 0.0)) for name in FEATURE_NAMES
    ]

    for name, impact in ordered:
        val = features_dict.get(name, 0.0)
        direction = "risk" if impact > 0 else "safe"

        if name == "brand_in_subdomain_or_path" and val >= 1:
            msg = "Mentions a known brand in the subdomain or path, but the actual registered domain is different."
        elif name == "is_ip_host" and val >= 1:
            msg = "Uses a raw IP address instead of a registered domain name."
        elif name == "has_punycode" and val >= 1:
            msg = "Uses punycode (xn--), which can disguise lookalike non-ASCII characters."
        elif name == "has_at_symbol" and val >= 1:
            msg = "Contains an '@' symbol, which can obscure the real destination host."
        elif name == "is_suspicious_tld" and val >= 1:
            msg = "Uses a top-level domain frequently abused in phishing campaigns."
        elif name == "is_shortener" and val >= 1:
            msg = "Uses a URL shortener that hides the true destination."
        elif name == "suspicious_keyword_count" and val >= 1:
            msg = f"Contains {int(val)} credential-related keyword(s) (such as login, verify, or account)."
        elif name == "has_double_slash_in_path" and val >= 1:
            msg = "Contains '//' inside the path, a common redirect obfuscation pattern."
        elif name == "has_port" and val >= 1:
            msg = "Specifies an explicit port number in the URL."
        elif name == "is_https":
            if val < 1:
                msg = "Does not use HTTPS encryption (http:// or no scheme)."
            else:
                msg = "Uses HTTPS (note: HTTPS alone never guarantees a site is legitimate)."
        elif name == "url_length":
            msg = f"URL length is {int(val)} characters ({'unusually long' if val > 75 else 'typical length'})."
        elif name == "num_subdomains":
            msg = f"Has {int(val)} subdomain level(s) ({'deep nesting' if val >= 3 else 'normal structure'})."
        elif name == "hostname_entropy":
            msg = f"Hostname randomness (Shannon entropy) is {val:.2f} bits."
        elif name == "path_entropy":
            msg = f"Path randomness (Shannon entropy) is {val:.2f} bits."
        else:
            desc = FEATURE_DESCRIPTIONS.get(name, name)
            msg = f"{desc}: value = {val:.2f}."

        reasons.append(
            {
                "feature": name,
                "value": round(float(val), 4),
                "impact": round(float(impact), 4),
                "direction": direction,
                "reason": msg,
            }
        )
        if len(reasons) >= top_k:
            break

    return reasons


def predict_url(
    url: str,
    model: Any,
    threshold: float = 0.5,
    scaler: Any = None,
    feature_importances: Optional[Sequence[float]] = None,
) -> dict[str, Any]:
    """
    Score a single URL using the trained URL classifier and return probability,
    triage verdict, defanged URL, feature values, and plain-English reasons.
    """
    parsed = _safe_parse_url(url)
    safe_url = parsed["raw"]
    feats = extract_url_features(safe_url)
    feats_dict = dict(zip(FEATURE_NAMES, feats))

    X = np.asarray([feats], dtype=np.float32)
    X_in = scaler.transform(X) if (scaler is not None and not hasattr(model, "steps")) else X
    prob = _extract_positive_proba(model, X_in)

    contributions = _compute_url_contributions(
        feats, model=model, scaler=scaler, feature_importances=feature_importances
    )
    reasons = build_url_reasons(feats_dict, contributions=contributions, top_k=5)

    return {
        "raw_input_truncated": bool(parsed["truncated"]),
        "defanged_url": defang_url(safe_url),
        "registered_domain": get_registered_domain(safe_url),
        "probability": prob,
        "threshold": float(threshold),
        "verdict": verdict(prob, threshold),
        "features": feats_dict,
        "contributions": contributions[:10],
        "reasons": reasons,
    }


def build_email_reasons(
    token_contributions: Sequence[tuple[str, float]],
    top_k: int = 6,
) -> list[dict[str, Any]]:
    """Convert top contributing email tokens into plain-English explanations."""
    reasons: list[dict[str, Any]] = []
    for token, impact in token_contributions[:top_k]:
        if impact >= 0:
            direction = "risk"
            msg = f"Term '{token}' pushed the risk score UP (commonly seen in phishing emails)."
        else:
            direction = "safe"
            msg = f"Term '{token}' pushed the risk score DOWN (more typical of benign emails)."
        reasons.append(
            {
                "token": token,
                "impact": round(float(impact), 4),
                "direction": direction,
                "reason": msg,
            }
        )
    return reasons


def predict_email(
    text: str,
    model_pipeline: Any,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """
    Score raw email text using a trained TF-IDF + classifier Pipeline and return
    probability, triage verdict, and top contributing words/phrases.
    """
    raw_str = "" if text is None else str(text)
    truncated = len(raw_str) > MAX_EMAIL_LENGTH
    cleaned = clean_email_text(raw_str)

    if not cleaned:
        return {
            "raw_input_truncated": truncated,
            "cleaned_preview": "",
            "empty_after_cleaning": True,
            "probability": 0.0,
            "threshold": float(threshold),
            "verdict": "LIKELY SAFE",
            "contributions": [],
            "reasons": [
                {
                    "token": "",
                    "impact": 0.0,
                    "direction": "safe",
                    "reason": "No analyzable text remained after cleaning HTML and whitespace.",
                }
            ],
        }

    prob = _extract_positive_proba(model_pipeline, [cleaned])

    # Extract local token contributions from TF-IDF vectorizer + linear/NB classifier.
    token_contributions: list[tuple[str, float]] = []
    try:
        steps = getattr(model_pipeline, "steps", [])
        vec = None
        clf = steps[-1][1] if steps else model_pipeline
        for _, step in steps[:-1]:
            if hasattr(step, "get_feature_names_out") and hasattr(step, "transform"):
                vec = step
                break

        if vec is not None:
            X_vec = vec.transform([cleaned])
            vocab = vec.get_feature_names_out()
            nz_indices = X_vec.nonzero()[1]

            weights: Optional[np.ndarray] = None
            if hasattr(clf, "coef_"):
                weights = np.asarray(clf.coef_, dtype=np.float64).ravel()
            elif hasattr(clf, "feature_log_prob_") and clf.feature_log_prob_.shape[0] >= 2:
                # Works for both MultinomialNB and ComplementNB (class 1 minus class 0).
                weights = np.asarray(
                    clf.feature_log_prob_[1] - clf.feature_log_prob_[0], dtype=np.float64
                ).ravel()

            if weights is not None:
                for idx in nz_indices:
                    val = float(X_vec[0, idx])
                    impact = val * float(weights[idx])
                    token_contributions.append((str(vocab[idx]), impact))
                token_contributions.sort(key=lambda item: abs(item[1]), reverse=True)
    except Exception:
        token_contributions = []

    reasons = build_email_reasons(token_contributions, top_k=6)

    return {
        "raw_input_truncated": truncated,
        "cleaned_preview": cleaned[:500],
        "empty_after_cleaning": False,
        "probability": prob,
        "threshold": float(threshold),
        "verdict": verdict(prob, threshold),
        "contributions": token_contributions[:10],
        "reasons": reasons,
    }


# ---------------------------------------------------------------------------
# Report Loading & Built-In DEMO Fallback Datasets
# ---------------------------------------------------------------------------

def load_json_report(path: str | Path) -> Optional[dict[str, Any]]:
    """Load a JSON report file if it exists and is valid JSON; otherwise return None."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        with p.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def is_demo_mode(reports_dir: str | Path) -> bool:
    """Return True if any reports/*.json file has demo=true."""
    rdir = Path(reports_dir)
    if not rdir.exists():
        return False
    for name in ("data_summary.json", "generalization.json", "evasion.json", "thresholds.json", "explainability.json"):
        data = load_json_report(rdir / name)
        if data and data.get("demo") is True:
            return True
    return False


def get_demo_url_dataset() -> tuple[list[str], list[int]]:
    """
    Small built-in hand-written URL dataset used ONLY when all online downloads fail.
    Triggers DEMO MODE (demo=true) across all reports and UI banners.
    """
    phishing_urls = [
        "http://paypal-secure-login.verify-account.xyz/update/confirm?id=89231",
        "http://192.168.45.12:8080/bank/signin/password.php?session=991",
        "http://apple-icloud.support-verify.tk/account/login//confirm",
        "http://microsoft-office365.reset-pass.top/signin?user=emp@corp.com",
        "http://amazon-billing-alert.click/update/wallet/verify?ref=10293",
        "http://netflix-payment-hold.gq/account/billing/login",
        "http://chase-online-bank.security-check.ml/verify/password",
        "http://dhl-parcel-track.delivery-fee.work/confirm?pkg=4481290",
        "http://wellsfargo.login-auth-center.cf/secure/update",
        "http://coinbase-wallet-sync.icu/signin/verify?token=ab9381cd",
        "http://xn--pypal-4ve.com/login/verify-account",
        "http://bit.ly/3xFakeVerifyBank",
        "http://dropbox-shared-file.auth-portal.buzz/login/document",
        "http://google-drive-alert.account-check.xyz/signin/confirm",
        "http://bankofamerica-secure.update-info.ga/bank/login",
        "http://fedex-customs-notice.track-now.win/pay/confirm?num=7712",
        "http://instagram-badge-support.verify-me.top/login/appeal",
        "http://steam-gift-claim.trade-bonus.ru/login/wallet",
        "http://hsbc-online-verify.client-portal.cc/bank/password",
        "http://outlook-webmail-quota.mail-upgrade.pw/signin/account",
        "http://adobe-pdf-viewer.doc-sign.link/login/verify?file=inv92",
        "http://binance-security-alert.withdraw-check.sbs/wallet/confirm",
        "http://usps-redelivery-fee.postal-track.cfd/update/address?id=55",
        "http://facebook-page-restricted.meta-appeal.xyz/login/confirm",
    ]
    benign_urls = [
        "https://www.wikipedia.org/wiki/Machine_learning",
        "https://docs.python.org/3/library/urllib.parse.html",
        "https://github.com/scikit-learn/scikit-learn",
        "https://www.bbc.com/news/technology",
        "https://stackoverflow.com/questions/tagged/python",
        "https://www.nytimes.com/section/science",
        "https://developer.mozilla.org/en-US/docs/Web/HTTP",
        "https://www.khanacademy.org/computing/computer-science",
        "https://www.nist.gov/cyberframework",
        "https://owasp.org/www-project-top-ten/",
        "https://pytorch.org/tutorials/index.html",
        "https://streamlit.io/gallery",
        "https://www.reuters.com/world/",
        "https://arxiv.org/list/cs.CR/recent",
        "https://www.nature.com/subjects/computer-science",
        "https://pandas.pydata.org/docs/user_guide/index.html",
        "https://www.coursera.org/browse/computer-science",
        "https://www.npr.org/sections/technology/",
        "https://www.ieee.org/publications/index.html",
        "https://www.acm.org/education",
        "https://www.weather.gov/",
        "https://www.nasa.gov/missions/",
        "https://www.mit.edu/research/",
        "https://www.stanford.edu/academics/",
    ]
    urls = phishing_urls + benign_urls
    labels = [1] * len(phishing_urls) + [0] * len(benign_urls)
    return urls, labels


def get_demo_email_dataset() -> tuple[list[str], list[int]]:
    """
    Small built-in hand-written email dataset used ONLY when all online downloads fail.
    Triggers DEMO MODE (demo=true) across all reports and UI banners.
    """
    phishing_emails = [
        "URGENT: Your bank account has been suspended. Click http://chase-verify.xyz/login immediately to verify your password within 24 hours.",
        "Final Notice: Unauthorized login detected on your PayPal account. Confirm your identity and update billing now at http://paypal-check.tk/verify.",
        "Action Required: Your Microsoft 365 password will expire in 24 hours. Sign in immediately at http://office365-reset.top/signin to keep access.",
        "Security Alert: Suspicious activity locked your Apple iCloud wallet. Verify your account details ASAP at http://icloud-help.ml/confirm.",
        "DHL Delivery Notice: Your package is on hold due to an unpaid customs fee. Click http://dhl-fee.click/pay to confirm shipping address now.",
        "Warning: Your Netflix payment failed and your account is locked. Update your credit card immediately at http://netflix-hold.gq/billing.",
        "IT Helpdesk Alert: Your corporate email mailbox is over quota. Login immediately at http://webmail-quota.pw/login with your password.",
        "Amazon Security: We noticed an unusual order of $899. Cancel or confirm this purchase immediately via http://amazon-order-check.xyz/verify.",
        "HR Payroll Notice: Your direct deposit bank details require urgent verification before Friday. Submit credentials at http://hr-payroll.work/bank.",
        "Coinbase Alert: Withdrawal of 1.4 BTC requested. If unauthorized, verify your wallet immediately at http://coinbase-cancel.icu/wallet.",
        "USPS Tracking: Redelivery failed. Act now within 48 hours and pay $2.99 at http://usps-track.cfd/update to avoid return.",
        "DocuSign Urgent: You have an overdue invoice awaiting signature. Click http://doc-sign-now.link/login to view and confirm payment.",
        "Bank Security Department: Your debit card is temporarily locked. Verify your PIN and account number at http://secure-bank-auth.cf/confirm.",
        "Google Workspace Admin: Suspicious sign-in from unknown device. Reset your password immediately at http://google-reset.buzz/password.",
        "Meta Support Warning: Your page violates policy and will be deleted in 24 hours. Appeal immediately at http://meta-appeal.top/login.",
        "IRS Tax Refund Notification: You are eligible for a $1,420 refund. Confirm your bank routing number urgently at http://tax-claim.win/verify.",
    ]
    benign_emails = [
        "Hi team, thanks for joining today's sprint review. I attached the summary notes and action items for next week's release.",
        "Hello everyone, reminder that our quarterly project retrospective starts at 2:00 PM in Room 4B. Coffee and snacks will be provided.",
        "Hi Alex, could you please review my pull request on the data preprocessing script whenever you have some spare time this afternoon?",
        "Dear students, lecture slides for Week 6 on logistic regression and regularization are now posted on the course portal.",
        "Hi Maya, it was great catching up at the conference! Let me know if you would like to grab lunch sometime next week.",
        "Weekly Engineering Digest: Build pipelines ran smoothly this week, and our documentation pages received three new tutorials.",
        "Hello, your library book 'Introduction to Statistical Learning' is due next Thursday. You can renew it at the front desk if needed.",
        "Hi Sam, I finished drafting the architecture diagram for the dashboard. Let's walk through it during tomorrow's standup.",
        "Good morning, please remember to submit your vacation dates on the shared team calendar before the end of the month.",
        "Hi Jordan, thank you for sending over the conference schedule. I plan to attend the morning workshop on model evaluation.",
        "Monthly Community Newsletter: Read about upcoming local Python meetups, lightning talks, and volunteer opportunities.",
        "Hi Priya, the dataset cleaning script finished running locally. Let's compare our validation curves during Thursday's office hours.",
        "Hello team, the facilities department will test the building fire alarms tomorrow between 10:00 AM and 10:30 AM.",
        "Hi Chris, here are the notes from our study group on precision, recall, and cross-validation. See you in class on Monday!",
        "Dear colleague, thank you for your thoughtful feedback on the draft paper. I incorporated your suggestions into Section 3.",
        "Hi Taylor, happy Friday! Looking forward to the weekend hike if the weather stays sunny.",
    ]
    emails = phishing_emails + benign_emails
    labels = [1] * len(phishing_emails) + [0] * len(benign_emails)
    return emails, labels
