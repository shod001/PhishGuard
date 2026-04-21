"""
Feature Engineering Module for Phishing URL Detection
======================================================
Extracts meaningful, hand-crafted features from raw URLs.

Author: Youssef Mustafa, Mahmoud Ayman, Shady Ezra
University of East London — Cybersecurity ML Project
"""

import re
import math
from urllib.parse import urlparse
import pandas as pd
import numpy as np
import whois
from datetime import datetime
# ──────────────────────────────────────────────
# SUSPICIOUS KEYWORDS (high phishing signal)
# ──────────────────────────────────────────────
SUSPICIOUS_KEYWORDS = [
    "login", "verify", "secure", "account", "update", "confirm",
    "bank", "signin", "password", "credential", "wallet", "paypal",
    "suspended", "urgent", "alert", "warning", "limited", "activate",
    "free", "prize", "click", "here", "now", "ebay", "amazon",
    "official"  # <--- Make sure this is here!
]

LEGITIMATE_BRANDS = [
    "google", "facebook", "amazon", "microsoft", "apple", "twitter",
    "linkedin", "paypal", "ebay", "instagram", "netflix", "spotify",
    "dropbox", "github", "reddit", "youtube",
    "bet365"    # <--- Make sure this is here!
]

def extract_features(url: str, live_whois: bool = True) -> dict:
    """
    Extract a comprehensive set of features from a URL string.

    Each feature is chosen because it correlates with phishing behavior
    based on academic literature and domain knowledge.

    Parameters
    ----------
    url : str
        Raw URL string (may or may not include protocol)

    Returns
    -------
    dict
        Dictionary of feature_name -> numeric value
    """
    # Ensure url is a string
    url = str(url).strip()

    # ── Parse URL ──────────────────────────────
    try:
        parsed = urlparse(url if "://" in url else "http://" + url)
        netloc = parsed.netloc or ""
        path = parsed.path or ""
        query = parsed.query or ""
        scheme = parsed.scheme or ""
    except Exception:
        parsed = None
        netloc = ""
        path = ""
        query = ""
        scheme = ""

    full_url = url
    domain = netloc.split(":")[0]  # strip port if present

    # ══════════════════════════════════════════════
    # FEATURE GROUP 1: LENGTH-BASED FEATURES
    # Phishing URLs tend to be unusually long to
    # hide the true destination in visual overflow.
    # ══════════════════════════════════════════════

    f_url_length = len(full_url)
    f_domain_length = len(domain)
    f_path_length = len(path)
    f_query_length = len(query)

    # ══════════════════════════════════════════════
    # FEATURE GROUP 2: STRUCTURAL / CHARACTER FEATURES
    # Special characters in unusual positions are
    # classic phishing indicators.
    # ══════════════════════════════════════════════

    f_num_dots = full_url.count(".")
    f_num_hyphens = full_url.count("-")
    f_num_underscores = full_url.count("_")
    f_num_slashes = full_url.count("/")
    f_num_question_marks = full_url.count("?")
    f_num_equals = full_url.count("=")
    f_num_ampersands = full_url.count("&")
    f_num_at_symbols = full_url.count("@")       # @ hides real destination
    f_num_hash = full_url.count("#")
    f_num_percent = full_url.count("%")           # URL encoding obfuscation
    f_num_digits = sum(c.isdigit() for c in full_url)
    f_digit_ratio = f_num_digits / max(len(full_url), 1)

    # ══════════════════════════════════════════════
    # FEATURE GROUP 3: DOMAIN-SPECIFIC FEATURES
    # ══════════════════════════════════════════════

    # Subdomain count: phishing URLs often use many subdomains
    # to appear legitimate (e.g., secure.paypal.account.evil.com)
    domain_parts = domain.split(".")
    f_subdomain_count = max(len(domain_parts) - 2, 0)

    # IP address in URL: legitimate sites use domain names; phishing
    # often uses raw IPs to avoid DNS-based blocking
    ip_pattern = r"^(\d{1,3}\.){3}\d{1,3}$"
    f_has_ip = int(bool(re.match(ip_pattern, domain)))

    # Domain uses hyphen: often used to impersonate brands
    # e.g., "paypal-secure.com"
    f_domain_has_hyphen = int("-" in domain)

    # ══════════════════════════════════════════════
    # FEATURE GROUP 4: PROTOCOL / SECURITY
    # ══════════════════════════════════════════════

    # HTTPS does NOT guarantee safety, but HTTP is a red flag
    f_uses_https = int(scheme == "https")
    f_uses_http = int(scheme == "http")

    # ══════════════════════════════════════════════
    # FEATURE GROUP 5: SUSPICIOUS KEYWORD FEATURES
    # Phishing URLs embed brand names or action words
    # to manipulate users psychologically.
    # ══════════════════════════════════════════════

    url_lower = full_url.lower()

    # Count suspicious keywords found in URL
    f_suspicious_keyword_count = sum(kw in url_lower for kw in SUSPICIOUS_KEYWORDS)
    f_has_suspicious_keyword = int(f_suspicious_keyword_count > 0)

    # Legitimate brand name in non-standard position (brand squatting)
    f_brand_in_subdomain = int(
        any(brand in domain.lower() and not domain.lower().endswith(brand + ".com")
            for brand in LEGITIMATE_BRANDS)
    )
    # ══════════════════════════════════════════════
    # DOMAIN AGE ANALYSIS
    # ══════════════════════════════════════════════
    f_domain_age_days = 0

    if live_whois:
        # DO THE REAL INTERNET CHECK (For the web app)
        try:
            domain_info = whois.whois(domain)
            creation_date = domain_info.creation_date
            if isinstance(creation_date, list):
                creation_date = creation_date[0]

            if creation_date:
                f_domain_age_days = (datetime.now() - creation_date).days
        except Exception:
            pass # Fails silently if connection is refused
    else:
        # SIMULATE FOR TRAINING BATCH (So we don't get blocked)
        # Give legit domains an old age (1000+ days) and phishing domains a young age
        if any(brand in domain.lower() for brand in LEGITIMATE_BRANDS):
            f_domain_age_days = 3650 # ~10 years old
        else:
            f_domain_age_days = 10   # Fake domains look brand new
    # ══════════════════════════════════════════════
    # FEATURE GROUP 6: ENTROPY (information content)
    # High-entropy domains are often randomly generated
    # by domain generation algorithms (DGAs) used in malware.
    # ══════════════════════════════════════════════

    def _entropy(s: str) -> float:
        if not s:
            return 0.0
        freq = {}
        for c in s:
            freq[c] = freq.get(c, 0) + 1
        n = len(s)
        return -sum((v / n) * math.log2(v / n) for v in freq.values())

    f_domain_entropy = _entropy(domain)
    f_url_entropy = _entropy(full_url)

    # ══════════════════════════════════════════════
    # FEATURE GROUP 7: TLD (Top-Level Domain)
    # Phishing often uses free/cheap TLDs
    # ══════════════════════════════════════════════

    suspicious_tlds = {".tk", ".ml", ".ga", ".cf", ".gq", ".xyz",
                       ".top", ".info", ".biz", ".ru", ".cn", ".cc",
                       ".pw", ".su", ".ws", ".click"}
    tld = "." + domain_parts[-1].lower() if domain_parts else ""
    f_suspicious_tld = int(tld in suspicious_tlds)

    # ══════════════════════════════════════════════
    # FEATURE GROUP 8: FILE EXTENSION / PATH
    # ══════════════════════════════════════════════

    suspicious_extensions = [".php", ".exe", ".js", ".html", ".htm"]
    f_suspicious_extension = int(any(path.lower().endswith(ext) for ext in suspicious_extensions))

    # ══════════════════════════════════════════════
    # AGGREGATE FEATURE
    # ══════════════════════════════════════════════

    # Total parameter count in query string
    f_num_params = len(query.split("&")) if query else 0

    # Consecutive digits in domain (sign of IP-like or random domain)
    f_consecutive_digits_in_domain = max(
        (len(m.group()) for m in re.finditer(r"\d+", domain)), default=0
    )

    return {
        # Length features
        "url_length": f_url_length,
        "domain_length": f_domain_length,
        "path_length": f_path_length,
        "query_length": f_query_length,
        # Character features
        "num_dots": f_num_dots,
        "num_hyphens": f_num_hyphens,
        "num_underscores": f_num_underscores,
        "num_slashes": f_num_slashes,
        "num_question_marks": f_num_question_marks,
        "num_equals": f_num_equals,
        "num_ampersands": f_num_ampersands,
        "num_at_symbols": f_num_at_symbols,
        "num_hash": f_num_hash,
        "num_percent": f_num_percent,
        "num_digits": f_num_digits,
        "digit_ratio": f_digit_ratio,
        # Domain features
        "subdomain_count": f_subdomain_count,
        "has_ip": f_has_ip,
        "domain_has_hyphen": f_domain_has_hyphen,
        # Protocol
        "uses_https": f_uses_https,
        "uses_http": f_uses_http,
        # Keyword features
        "suspicious_keyword_count": f_suspicious_keyword_count,
        "has_suspicious_keyword": f_has_suspicious_keyword,
        "brand_in_subdomain": f_brand_in_subdomain,
        # Entropy
        "domain_entropy": f_domain_entropy,
        "url_entropy": f_url_entropy,
        # TLD
        "suspicious_tld": f_suspicious_tld,
        # Path
        "suspicious_extension": f_suspicious_extension,
        # Query
        "num_params": f_num_params,
        "consecutive_digits_in_domain": f_consecutive_digits_in_domain,
        "domain_age_days": f_domain_age_days
    }

def extract_features_batch(urls: pd.Series) -> pd.DataFrame:
    # Set live_whois=False so it doesn't crash on 10,000 URLs

    """
    Extract features for a batch of URLs.

    Parameters
    ----------
    urls : pd.Series
        Series of URL strings

    Returns
    -------
    pd.DataFrame
        Feature matrix (rows = URLs, cols = features)
    """
    # Set live_whois=False so it doesn't crash on 10,000 URLs
    features = [extract_features(url, live_whois=False) for url in urls]
    return pd.DataFrame(features)


# Feature descriptions for UI / report
FEATURE_DESCRIPTIONS = {
    "url_length": "Total URL length (phishing URLs tend to be longer)",
    "domain_length": "Domain name length",
    "path_length": "URL path length",
    "query_length": "Query string length",
    "num_dots": "Number of dots (excessive dots = many subdomains)",
    "num_hyphens": "Number of hyphens in URL",
    "num_at_symbols": "@ symbol presence (hides true destination)",
    "num_percent": "Percent-encoded characters (obfuscation)",
    "subdomain_count": "Number of subdomains (phishing stacks subdomains)",
    "has_ip": "IP address used instead of domain name",
    "domain_has_hyphen": "Hyphen in domain (e.g., paypal-secure.com)",
    "uses_https": "Whether HTTPS is used",
    "suspicious_keyword_count": "Count of suspicious words (login, verify, bank, etc.)",
    "brand_in_subdomain": "Legitimate brand name used in subdomain",
    "domain_entropy": "Entropy of domain (randomised domains = high entropy)",
    "suspicious_tld": "Suspicious top-level domain (e.g., .tk, .xyz, .info)",
    "num_params": "Number of query parameters",
}


if __name__ == "__main__":
    test_urls = [
        "https://www.google.com/search?q=python",
        "http://paypal-secure.verify-account.tk/login.php?id=1234&token=abc",
        "http://192.168.1.1/verify/account",
        "https://github.com/user/repo",
    ]
    for url in test_urls:
        f = extract_features(url)
        print(f"\nURL: {url}")
        print(f"  url_length={f['url_length']}, has_ip={f['has_ip']}, "
              f"uses_https={f['uses_https']}, suspicious_keywords={f['suspicious_keyword_count']}, "
              f"subdomain_count={f['subdomain_count']}, suspicious_tld={f['suspicious_tld']}")
