"""
Dataset Generator for Phishing URL Detection
Generates a realistic synthetic dataset based on known phishing URL patterns.
In a real deployment, use the UCI ML Phishing Websites Dataset or Kaggle phishing dataset.
"""

import pandas as pd
import numpy as np
import random
import re
import os

random.seed(42)
np.random.seed(42)

# ──────────────────────────────────────────────
# LEGITIMATE URL patterns
# ──────────────────────────────────────────────
LEGIT_DOMAINS = [
    "google.com", "facebook.com", "amazon.com", "microsoft.com",
    "apple.com", "twitter.com", "linkedin.com", "github.com",
    "stackoverflow.com", "wikipedia.org", "youtube.com", "netflix.com",
    "paypal.com", "ebay.com", "instagram.com", "reddit.com",
    "bbc.co.uk", "cnn.com", "nytimes.com", "theguardian.com",
    "bbc.com", "bloomberg.com", "reuters.com", "techcrunch.com",
    "medium.com", "wordpress.com", "shopify.com", "stripe.com",
    "dropbox.com", "spotify.com"
]

LEGIT_PATHS = [
    "/", "/home", "/about", "/contact", "/products", "/services",
    "/blog", "/news", "/support", "/help", "/faq", "/pricing",
    "/login", "/signup", "/dashboard", "/profile", "/settings",
    "/search?q=help", "/article/tech-2024", "/page/terms",
]

LEGIT_PROTOCOLS = ["https://"] * 9 + ["http://"]  # 90% HTTPS for legit


def make_legit_url():
    proto = random.choice(LEGIT_PROTOCOLS)
    subdomain = random.choice(["", "www.", "mail.", "blog.", "shop.", "support."])
    domain = random.choice(LEGIT_DOMAINS)
    path = random.choice(LEGIT_PATHS)
    return f"{proto}{subdomain}{domain}{path}"


# ──────────────────────────────────────────────
# PHISHING URL patterns
# ──────────────────────────────────────────────
PHISHING_DOMAINS = [
    "paypa1.com", "g00gle.com", "amaz0n.net", "microsofft.com",
    "apple-id.co", "bankofamerica-secure.net", "login-chase.com",
    "facebook-security.net", "account-verify.com", "secure-login.org",
    "update-account.info", "verify-now.net", "user-confirm.com",
    "login-auth.net", "secure-bank.co", "account-update.biz",
    "phishing-site.ru", "malware-delivery.cn", "scam-bank.tk"
]

PHISHING_KEYWORDS = [
    "login", "verify", "secure", "account", "update", "confirm",
    "bank", "signin", "password", "credential", "wallet", "paypal",
    "suspended", "urgent", "alert", "warning", "limited", "activate"
]

SUSPICIOUS_TLDS = [".tk", ".ml", ".ga", ".cf", ".gq", ".xyz", ".top", ".info", ".biz"]


def make_phishing_url():
    strategy = random.randint(0, 5)

    if strategy == 0:
        # IP-based URL
        ip = f"{random.randint(1,254)}.{random.randint(1,254)}.{random.randint(1,254)}.{random.randint(1,254)}"
        path = f"/{random.choice(PHISHING_KEYWORDS)}/{random.choice(PHISHING_KEYWORDS)}.php"
        return f"http://{ip}{path}"

    elif strategy == 1:
        # Legitimate brand + suspicious domain
        brand = random.choice(["paypal", "amazon", "google", "microsoft", "apple", "facebook"])
        kw = random.choice(PHISHING_KEYWORDS)
        tld = random.choice(SUSPICIOUS_TLDS)
        return f"http://{brand}-{kw}{tld}/{kw}-{kw}.html"

    elif strategy == 2:
        # URL with @ symbol
        fake = random.choice(PHISHING_DOMAINS)
        real = random.choice(["paypal.com", "amazon.com", "google.com"])
        kw = random.choice(PHISHING_KEYWORDS)
        return f"http://{real}@{fake}/{kw}"

    elif strategy == 3:
        # Very long URL with multiple subdomains
        parts = [random.choice(PHISHING_KEYWORDS) for _ in range(random.randint(3, 6))]
        domain = random.choice(PHISHING_DOMAINS)
        path = "/" + "/".join([random.choice(PHISHING_KEYWORDS) for _ in range(4)])
        params = "?" + "&".join([f"{k}={random.randint(1000,9999)}" for k in ["id", "token", "ref", "redirect"]])
        return f"http://{'.'  .join(parts)}.{domain}{path}{params}"

    elif strategy == 4:
        # URL with hex encoding
        kw = random.choice(PHISHING_KEYWORDS)
        domain = random.choice(PHISHING_DOMAINS)
        return f"http://{domain}/%6C%6F%67%69%6E/{kw}.php?action={kw}&user=victim"

    else:
        # Subdomain abuse
        brand = random.choice(["paypal", "amazon", "google", "microsoft"])
        sub_parts = ".".join([random.choice(PHISHING_KEYWORDS) for _ in range(random.randint(2, 4))])
        domain = random.choice(PHISHING_DOMAINS)
        return f"http://{brand}.{sub_parts}.{domain}/{random.choice(PHISHING_KEYWORDS)}"


# ──────────────────────────────────────────────
# GENERATE DATASET
# ──────────────────────────────────────────────
def generate_dataset(n_legit=5000, n_phishing=5000):
    urls = []
    labels = []

    print(f"Generating {n_legit} legitimate URLs...")
    for _ in range(n_legit):
        urls.append(make_legit_url())
        labels.append(0)  # 0 = legitimate

    print(f"Generating {n_phishing} phishing URLs...")
    for _ in range(n_phishing):
        urls.append(make_phishing_url())
        labels.append(1)  # 1 = phishing

    df = pd.DataFrame({"url": urls, "label": labels})
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = generate_dataset()
    out_path = os.path.join(os.path.dirname(__file__), "phishing_dataset.csv")
    df.to_csv(out_path, index=False)
    print(f"\nDataset saved: {out_path}")
    print(f"Shape: {df.shape}")
    print(f"Label distribution:\n{df['label'].value_counts()}")
    print(f"\nSample URLs:")
    print(df.head(10).to_string())
