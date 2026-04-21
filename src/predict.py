"""
Prediction Module — Phishing URL Detection
==========================================
Loads saved model and provides inference API for single URLs.

Author: Youssef Mustafa, Mahmoud Ayman, Shady Ezra
University of East London
"""

import os
import sys
import json
import numpy as np
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from feature_engineering import extract_features, FEATURE_DESCRIPTIONS


class PhishingDetector:
    """
    High-level predictor class.
    Wraps the trained model and scaler for production use.
    """

    def __init__(self):
        self.model = None
        self.scaler = None
        self.metadata = None
        self.feature_names = None
        self._load()

    def _load(self):
        """Load model artefacts from disk."""
        model_path = os.path.join(MODELS_DIR, "best_model.pkl")
        scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
        meta_path = os.path.join(MODELS_DIR, "model_metadata.json")

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found at {model_path}. "
                "Please run `python src/train.py` first."
            )

        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        with open(meta_path) as f:
            self.metadata = json.load(f)
        self.feature_names = self.metadata["feature_names"]
        self.model_name = self.metadata["best_model_name"]

    def predict(self, url: str) -> dict:
        """
        Predict whether a URL is phishing or legitimate.

        Parameters
        ----------
        url : str
            URL to classify

        Returns
        -------
        dict with keys:
          - label: str ("Phishing" or "Legitimate")
          - is_phishing: bool
          - confidence: float (0–1)
          - phishing_probability: float
          - legitimate_probability: float
          - features: dict of extracted feature values
          - top_risk_factors: list of (feature, value, description) tuples
        """
        # Extract features
        features = extract_features(url)
        feature_vector = np.array([features[f] for f in self.feature_names]).reshape(1, -1)

        # Scale if needed (Logistic Regression uses scaled features)
        feature_vector_scaled = self.scaler.transform(feature_vector)

        # Predict
        # Try scaled first; if model doesn't need scaling, use raw
        try:
            proba = self.model.predict_proba(feature_vector_scaled)[0]
        except Exception:
            proba = self.model.predict_proba(feature_vector)[0]

        phishing_prob = float(proba[1])
        legit_prob = float(proba[0])
        is_phishing = phishing_prob >= 0.5
        confidence = phishing_prob if is_phishing else legit_prob

        # Identify top risk factors
        risk_factors = self._get_risk_factors(features)

        return {
            "label": "Phishing" if is_phishing else "Legitimate",
            "is_phishing": is_phishing,
            "confidence": round(confidence * 100, 2),
            "phishing_probability": round(phishing_prob * 100, 2),
            "legitimate_probability": round(legit_prob * 100, 2),
            "features": features,
            "top_risk_factors": risk_factors,
            "model_used": self.model_name,
        }

    def _get_risk_factors(self, features: dict) -> list:
        """Return a list of risk factors contributing to phishing classification."""
        risks = []

        checks = [
            ("has_ip", features["has_ip"] == 1,
             "⚠️ IP address used instead of domain name", "high"),
            ("num_at_symbols", features["num_at_symbols"] > 0,
             f"⚠️ '@' symbol detected ({features['num_at_symbols']}x) — hides true destination", "high"),
            ("suspicious_keyword_count", features["suspicious_keyword_count"] >= 1,
             f"⚠️ {features['suspicious_keyword_count']} suspicious keywords (login/verify/bank...)", "high"),
            ("suspicious_tld", features["suspicious_tld"] == 1,
             "⚠️ Suspicious top-level domain (e.g., .tk, .xyz, .info)", "high"),
            ("url_length", features["url_length"] > 100,
             f"⚠️ Unusually long URL ({features['url_length']} chars)", "medium"),
            ("subdomain_count", features["subdomain_count"] >= 3,
             f"⚠️ Many subdomains ({features['subdomain_count']}) — impersonation attempt", "medium"),
            ("domain_has_hyphen", features["domain_has_hyphen"] == 1,
             "⚠️ Hyphen in domain (common in brand-spoofing)", "medium"),
            ("uses_https", features["uses_https"] == 0,
             "⚠️ No HTTPS — connection is not encrypted", "medium"),
            ("num_percent", features["num_percent"] >= 4,
             f"⚠️ Heavy URL encoding ({features['num_percent']}%) — obfuscation", "medium"),
            ("brand_in_subdomain", features["brand_in_subdomain"] == 1,
             "⚠️ Legitimate brand name used in subdomain to deceive", "medium"),
            ("digit_ratio", features["digit_ratio"] > 0.25,
             f"⚠️ High digit ratio ({features['digit_ratio']:.0%}) in URL", "low"),
            ("domain_entropy", features["domain_entropy"] > 3.5,
             f"⚠️ High domain entropy ({features['domain_entropy']:.2f}) — may be auto-generated", "low"),
        ]

        for feature_name, condition, description, severity in checks:
            if condition:
                risks.append({
                    "feature": feature_name,
                    "description": description,
                    "severity": severity,
                    "value": features[feature_name],
                })

        # Safe indicators
        if features["uses_https"]:
            risks.append({
                "feature": "uses_https",
                "description": "✅ HTTPS is used (encrypted connection)",
                "severity": "safe",
                "value": 1,
            })
        if features["suspicious_keyword_count"] == 0:
            risks.append({
                "feature": "suspicious_keyword_count",
                "description": "✅ No suspicious keywords detected",
                "severity": "safe",
                "value": 0,
            })

        return risks


# Singleton instance
_detector = None


def get_detector() -> PhishingDetector:
    """Return singleton PhishingDetector instance."""
    global _detector
    if _detector is None:
        _detector = PhishingDetector()
    return _detector


if __name__ == "__main__":
    detector = get_detector()
    test_urls = [
        "https://www.google.com/search?q=machine+learning",
        "http://paypal-verify.account-secure.tk/login.php?id=9999",
        "http://192.168.100.1/bank/login",
        "https://github.com/openai/gpt-4",
        "http://amazon.com@phishing-site.ru/verify",
    ]

    print("\n" + "="*65)
    print("  PHISHING DETECTION — INFERENCE TESTS")
    print("="*65)
    for url in test_urls:
        result = detector.predict(url)
        icon = "🔴" if result["is_phishing"] else "🟢"
        print(f"\n{icon} URL: {url[:60]}{'...' if len(url) > 60 else ''}")
        print(f"   Label: {result['label']} | Confidence: {result['confidence']:.1f}%")
        print(f"   Top risks: {[r['description'][:40] for r in result['top_risk_factors'][:3]]}")
