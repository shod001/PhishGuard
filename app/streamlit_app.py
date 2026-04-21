"""
Phishing URL Detection System — Streamlit Web Application
==========================================================
Professional cybersecurity tool with modern UI.

Run: streamlit run app/streamlit_app.py

Author: Youssef Mustafa, Mahmoud Ayman, Shady Ezra
University of East London
"""

import os
import sys
import time
import json
import pandas as pd
import numpy as np
import streamlit as st

# ── Path setup ────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))
PLOTS_DIR = os.path.join(BASE_DIR, "reports", "plots")
MODELS_DIR = os.path.join(BASE_DIR, "models")

from predict import get_detector
from feature_engineering import FEATURE_DESCRIPTIONS

# ══════════════════════════════════════════════
# PAGE CONFIG & GLOBAL STYLES
# ══════════════════════════════════════════════

st.set_page_config(
    page_title="PhishGuard — URL Threat Analyser",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject custom CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');

/* ── Global ── */
html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; }

/* ── Custom banner ── */
.phishguard-banner {
    background: linear-gradient(135deg, #0d0d1a 0%, #1a1a3e 50%, #0d1a2e 100%);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    border: 1px solid rgba(100,180,255,0.15);
    position: relative;
    overflow: hidden;
}
.phishguard-banner::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(circle at 30% 50%, rgba(99,179,237,0.08) 0%, transparent 60%);
}
.banner-title {
    font-size: 2.2rem;
    font-weight: 800;
    color: #fff;
    margin: 0;
    letter-spacing: -0.5px;
}
.banner-sub {
    color: rgba(180,210,255,0.75);
    font-size: 0.95rem;
    margin-top: 0.3rem;
    font-family: 'JetBrains Mono', monospace;
}
.banner-badge {
    display: inline-block;
    background: rgba(99,179,237,0.15);
    border: 1px solid rgba(99,179,237,0.3);
    border-radius: 20px;
    padding: 0.2rem 0.75rem;
    font-size: 0.78rem;
    color: #90cdf4;
    margin-top: 0.8rem;
    font-family: 'JetBrains Mono', monospace;
}

/* ── Input card ── */
.input-card {
    background: #ffffff;
    border: 2px solid #e2e8f0;
    border-radius: 14px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    box-shadow: 0 4px 20px rgba(0,0,0,0.06);
    transition: border-color 0.2s;
}

/* ── Result cards ── */
.result-safe {
    background: linear-gradient(135deg, #f0fff4, #c6f6d5);
    border: 2px solid #48bb78;
    border-radius: 14px;
    padding: 1.5rem 2rem;
    text-align: center;
}
.result-phishing {
    background: linear-gradient(135deg, #fff5f5, #fed7d7);
    border: 2px solid #fc8181;
    border-radius: 14px;
    padding: 1.5rem 2rem;
    text-align: center;
}
.result-label-safe {
    font-size: 2rem;
    font-weight: 800;
    color: #276749;
}
.result-label-phishing {
    font-size: 2rem;
    font-weight: 800;
    color: #c53030;
}
.result-confidence {
    font-size: 1.1rem;
    font-weight: 600;
    color: #4a5568;
    margin-top: 0.3rem;
    font-family: 'JetBrains Mono', monospace;
}

/* ── Risk pill ── */
.risk-high {
    background: #fff5f5;
    border-left: 4px solid #e53e3e;
    border-radius: 6px;
    padding: 0.5rem 0.8rem;
    margin: 0.3rem 0;
    font-size: 0.88rem;
    color: #742a2a;
}
.risk-medium {
    background: #fffaf0;
    border-left: 4px solid #ed8936;
    border-radius: 6px;
    padding: 0.5rem 0.8rem;
    margin: 0.3rem 0;
    font-size: 0.88rem;
    color: #7b341e;
}
.risk-low {
    background: #fffff0;
    border-left: 4px solid #ecc94b;
    border-radius: 6px;
    padding: 0.5rem 0.8rem;
    margin: 0.3rem 0;
    font-size: 0.88rem;
    color: #744210;
}
.risk-safe {
    background: #f0fff4;
    border-left: 4px solid #48bb78;
    border-radius: 6px;
    padding: 0.5rem 0.8rem;
    margin: 0.3rem 0;
    font-size: 0.88rem;
    color: #276749;
}

/* ── Metric card ── */
.metric-card {
    background: #fff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    text-align: center;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
}
.metric-val {
    font-size: 1.6rem;
    font-weight: 800;
    color: #1a1a2e;
    font-family: 'JetBrains Mono', monospace;
}
.metric-label {
    font-size: 0.78rem;
    color: #718096;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 0.1rem;
}

/* ── Feature table ── */
.feat-table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
.feat-table th {
    background: #2d3748;
    color: #fff;
    padding: 0.5rem 0.8rem;
    text-align: left;
    font-weight: 600;
    font-size: 0.8rem;
    letter-spacing: 0.04em;
}
.feat-table td { padding: 0.4rem 0.8rem; border-bottom: 1px solid #f0f0f0; }
.feat-table tr:hover td { background: #f7fafc; }

/* ── Section header ── */
.section-hdr {
    font-size: 1.1rem;
    font-weight: 700;
    color: #1a202c;
    border-bottom: 3px solid #4299e1;
    padding-bottom: 0.4rem;
    margin-bottom: 1rem;
}

/* ── Sidebar ── */
.sidebar-brand {
    font-size: 1.4rem;
    font-weight: 800;
    color: #1a1a2e;
    margin-bottom: 0.2rem;
}
.sidebar-sub {
    font-size: 0.78rem;
    color: #718096;
    margin-bottom: 1rem;
    font-family: 'JetBrains Mono', monospace;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════
# LOAD MODEL (cached)
# ══════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def load_detector():
    return get_detector()


@st.cache_data
def load_model_metadata():
    with open(os.path.join(MODELS_DIR, "model_metadata.json")) as f:
        return json.load(f)


# ══════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════

with st.sidebar:
    st.markdown('<div class="sidebar-brand">🛡️ PhishGuard</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-sub">v1.0 · UEL Cybersecurity Lab</div>', unsafe_allow_html=True)

    st.divider()

    # Model Info
    try:
        meta = load_model_metadata()
        st.markdown("**🤖 Active Model**")
        st.info(f"**{meta['best_model_name']}**")

        st.markdown("**📊 Model Performance**")
        best_metrics = meta["metrics"][meta["best_model_name"]]
        cols = st.columns(2)
        cols[0].metric("Accuracy", f"{best_metrics['accuracy']:.1%}")
        cols[1].metric("F1-Score", f"{best_metrics['f1']:.1%}")
        cols2 = st.columns(2)
        cols2[0].metric("Precision", f"{best_metrics['precision']:.1%}")
        cols2[1].metric("Recall", f"{best_metrics['recall']:.1%}")

        st.divider()
    except Exception:
        pass

    # Quick Examples
    st.markdown("**🔗 Quick Test URLs**")
    example_urls = {
        "✅ Google": "https://www.google.com/search?q=python",
        "✅ GitHub": "https://github.com/tensorflow/tensorflow",
        "🔴 IP-based": "http://192.168.100.1/bank/login",
        "🔴 Brand spoof": "http://paypal-verify.account-secure.tk/login.php",
        "🔴 @ attack": "http://amazon.com@evil-site.ru/verify",
    }
    selected_example = st.selectbox("Load an example:", ["— select —"] + list(example_urls.keys()))

    st.divider()

    # About
    st.markdown("**ℹ️ About**")
    st.caption(
        "Phishing URL Detection System built using machine learning "
        "and URL feature engineering.\n\n"
        "**Team:** Youssef Mustafa · Mahmoud Ayman · Shady Ezra\n\n"
        "**University:** University of East London"
    )


# ══════════════════════════════════════════════
# MAIN CONTENT
# ══════════════════════════════════════════════

# Banner
st.markdown("""
<div class="phishguard-banner">
    <div class="banner-title">🛡️ PhishGuard — Intelligent URL Threat Analyser</div>
    <div class="banner-sub">AI-Powered Phishing Detection · Real-Time Analysis · Feature Explainability</div>
    <div class="banner-badge">🎓 University of East London · Cybersecurity ML Project · 2024</div>
</div>
""", unsafe_allow_html=True)

# Load detector
try:
    detector = load_detector()
except Exception as e:
    st.error(f"❌ Model not loaded. Run `python src/train.py` first.\n\n{e}")
    st.stop()

# ── Tabs ──────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔍 URL Analyser", "📊 Model Performance", "📚 About the System"])


# ─────────────────────────────────────────────
# TAB 1: URL ANALYSER
# ─────────────────────────────────────────────
with tab1:
    # URL Input
    st.markdown('<div class="section-hdr">Enter URL for Analysis</div>', unsafe_allow_html=True)

    # Pre-fill from sidebar example
    default_url = ""
    if selected_example and selected_example != "— select —":
        default_url = example_urls[selected_example]

    url_input = st.text_input(
        label="URL Input",
        value=default_url,
        placeholder="e.g. https://www.example.com/page or http://suspicious-site.tk/login",
        label_visibility="collapsed",
        key="url_input",
    )

    col_btn, col_info = st.columns([1, 5])
    with col_btn:
        analyse_btn = st.button("🔍 Analyse URL", type="primary", use_container_width=True)
    with col_info:
        st.caption("Enter any URL and click Analyse. The system will extract features and classify it in real-time.")

    # ── Analysis Result ───────────────────────
    if analyse_btn and url_input.strip():
        url = url_input.strip()

        with st.spinner("Analysing URL..."):
            time.sleep(0.3)  # UX: simulate analysis
            result = detector.predict(url)

        st.markdown("---")

        # Result card
        left, right = st.columns([1, 2])

        with left:
            if result["is_phishing"]:
                st.markdown(f"""
                <div class="result-phishing">
                    <div style="font-size:3rem">🚨</div>
                    <div class="result-label-phishing">PHISHING</div>
                    <div class="result-confidence">Confidence: {result['confidence']:.1f}%</div>
                    <div style="margin-top:0.8rem;font-size:0.85rem;color:#742a2a">
                        ⚠️ This URL shows signs of a phishing attack.<br>Do NOT enter credentials.
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-safe">
                    <div style="font-size:3rem">✅</div>
                    <div class="result-label-safe">LEGITIMATE</div>
                    <div class="result-confidence">Confidence: {result['confidence']:.1f}%</div>
                    <div style="margin-top:0.8rem;font-size:0.85rem;color:#276749">
                        This URL appears safe based on our analysis.<br>
                        Always remain vigilant online.
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # Probability bar
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("**Threat Probability**")
            prob_phish = result["phishing_probability"] / 100
            prob_legit = result["legitimate_probability"] / 100
            st.progress(prob_phish, text=f"Phishing: {result['phishing_probability']:.1f}%")
            st.progress(prob_legit, text=f"Legitimate: {result['legitimate_probability']:.1f}%")

        with right:
            # Risk factors
            st.markdown('<div class="section-hdr">Risk Analysis</div>', unsafe_allow_html=True)

            risks = result["top_risk_factors"]
            if not risks:
                st.success("No significant risk factors detected.")
            else:
                for r in risks:
                    sev = r["severity"]
                    css_class = f"risk-{sev}"
                    st.markdown(f'<div class="{css_class}">{r["description"]}</div>',
                                unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # Key feature metrics
            st.markdown('<div class="section-hdr">Key Feature Values</div>', unsafe_allow_html=True)
            features = result["features"]
            feat_data = {
                "URL Length": features["url_length"],
                "Subdomains": features["subdomain_count"],
                "Suspicious Keywords": features["suspicious_keyword_count"],
                "Has IP Address": "Yes" if features["has_ip"] else "No",
                "Uses HTTPS": "Yes" if features["uses_https"] else "No",
                "Suspicious TLD": "Yes" if features["suspicious_tld"] else "No",
                "@ Symbol": "Yes" if features["num_at_symbols"] > 0 else "No",
                "Domain Entropy": f"{features['domain_entropy']:.3f}",
                "# Dots": features["num_dots"],
                "# Hyphens": features["num_hyphens"],
            }

            rows_html = "".join(
                f"<tr><td><b>{k}</b></td><td style='font-family:monospace'>{v}</td></tr>"
                for k, v in feat_data.items()
            )
            st.markdown(f"""
            <table class="feat-table">
                <thead><tr><th>Feature</th><th>Value</th></tr></thead>
                <tbody>{rows_html}</tbody>
            </table>
            """, unsafe_allow_html=True)

        # Expandable: all features
        with st.expander("🔬 View All 30 Extracted Features"):
            feat_df = pd.DataFrame([
                {"Feature": k.replace("_", " ").title(),
                 "Value": round(v, 4) if isinstance(v, float) else v,
                 "Description": FEATURE_DESCRIPTIONS.get(k, "—")}
                for k, v in features.items()
            ])
            st.dataframe(feat_df, use_container_width=True, hide_index=True)

    elif analyse_btn and not url_input.strip():
        st.warning("⚠️ Please enter a URL to analyse.")

    # ── Batch Analysis ─────────────────────────
    st.markdown("---")
    st.markdown('<div class="section-hdr">Batch URL Analysis</div>', unsafe_allow_html=True)
    batch_input = st.text_area(
        "Enter multiple URLs (one per line):",
        placeholder="https://www.google.com\nhttp://suspicious-bank-login.tk/verify\nhttps://github.com",
        height=120,
        label_visibility="visible"
    )

    if st.button("📋 Analyse All URLs", use_container_width=False):
        urls = [u.strip() for u in batch_input.strip().split("\n") if u.strip()]
        if urls:
            results_batch = []
            progress = st.progress(0, text="Analysing...")
            for i, u in enumerate(urls):
                r = detector.predict(u)
                results_batch.append({
                    "URL": u[:60] + ("..." if len(u) > 60 else ""),
                    "Verdict": r["label"],
                    "Confidence (%)": r["confidence"],
                    "Phishing Prob (%)": r["phishing_probability"],
                })
                progress.progress((i + 1) / len(urls), text=f"Analysed {i+1}/{len(urls)}")

            progress.empty()
            df_batch = pd.DataFrame(results_batch)

            def color_verdict(val):
                if val == "Phishing":
                    return "background-color: #fed7d7; color: #c53030; font-weight: bold"
                return "background-color: #c6f6d5; color: #276749; font-weight: bold"

            styled = df_batch.style.applymap(color_verdict, subset=["Verdict"])
            st.dataframe(styled, use_container_width=True, hide_index=True)
        else:
            st.warning("No URLs entered.")


# ─────────────────────────────────────────────
# TAB 2: MODEL PERFORMANCE
# ─────────────────────────────────────────────
with tab2:
    st.markdown('<div class="section-hdr">Model Comparison — All Classifiers</div>',
                unsafe_allow_html=True)

    try:
        meta = load_model_metadata()
        all_metrics = meta["metrics"]

        # Summary table
        table_data = []
        for model_name, m in all_metrics.items():
            table_data.append({
                "Model": model_name,
                "Accuracy": f"{m.get('accuracy', 0):.4f}",
                "Precision": f"{m.get('precision', 0):.4f}",
                "Recall": f"{m.get('recall', 0):.4f}",
                "F1-Score": f"{m.get('f1', 0):.4f}",
                "AUC-ROC": f"{m.get('auc', 0):.4f}" if m.get('auc') else "N/A",
                "CV F1 (Mean)": f"{m.get('cv_mean', 0):.4f}",
                "Best?": "⭐ Yes" if model_name == meta["best_model_name"] else "",
            })

        df_table = pd.DataFrame(table_data)
        st.dataframe(df_table, use_container_width=True, hide_index=True)

    except Exception as e:
        st.error(f"Could not load model metadata: {e}")

    # Plots
    st.markdown('<div class="section-hdr">Evaluation Visualisations</div>', unsafe_allow_html=True)

    plot_files = {
        "Confusion Matrices": "confusion_matrices.png",
        "Metrics Comparison": "metrics_comparison.png",
        "Feature Importance": "feature_importance.png",
        "ROC Curves": "roc_curves.png",
        "Class Distribution": "class_distribution.png",
        "Feature Distributions": "feature_distributions.png",
        "Correlation Heatmap": "correlation_heatmap.png",
    }

    plot_cols = st.columns(2)
    for i, (title, fname) in enumerate(plot_files.items()):
        fpath = os.path.join(PLOTS_DIR, fname)
        col = plot_cols[i % 2]
        with col:
            st.markdown(f"**{title}**")
            if os.path.exists(fpath):
                st.image(fpath, use_column_width=True)
            else:
                st.caption(f"Plot not found. Run `python src/train.py` to generate.")


# ─────────────────────────────────────────────
# TAB 3: ABOUT
# ─────────────────────────────────────────────
with tab3:
    st.markdown("""
    ## 🛡️ About PhishGuard

    **PhishGuard** is an intelligent phishing URL detection system built using machine learning
    and URL-based feature engineering. It analyses URLs in real-time to classify them as
    *Legitimate* or *Phishing* with a confidence score and explainable risk factors.

    ---

    ### 🎯 How It Works

    1. **Feature Extraction** — 30 features are extracted from the URL including length,
       structural properties, suspicious keywords, domain entropy, and TLD information.

    2. **Machine Learning Classification** — The extracted features are passed through a
       trained classifier (Logistic Regression, Decision Tree, or Random Forest) that has
       been trained on thousands of labelled URLs.

    3. **Explainability** — The system identifies which features contributed most to the
       classification and presents them as human-readable risk factors.

    ---

    ### 🔬 Key Features Explained

    | Feature | Why It Matters |
    |---------|----------------|
    | URL Length | Phishing URLs are often artificially long to hide the true destination |
    | IP in URL | Legitimate sites use domain names; phishing often uses raw IP addresses |
    | @ Symbol | The `@` character in a URL causes browsers to ignore everything before it |
    | Suspicious TLD | Free/cheap TLDs (.tk, .xyz) are commonly used in phishing campaigns |
    | Subdomain Count | Stacked subdomains (paypal.verify.login.evil.com) impersonate real sites |
    | Keyword Count | Words like 'login', 'verify', 'bank' signal social engineering attempts |
    | HTTPS Usage | While not sufficient alone, HTTP is a basic red flag |
    | Domain Entropy | High-entropy domains suggest auto-generated (DGA) malicious domains |

    ---

    ### 👥 Project Team

    | Name | Student ID |
    |------|------------|
    | Youssef Mustafa Sayed Ahmed | 25103592 |
    | Mahmoud Ayman Badry AbdEl-Hamid | 25204177 |
    | Shady Ezra Khalil Labib | 25103029 |

    **Institution:** University of East London
    **Module:** Machine Learning for Cybersecurity
    **Year:** 2025–2026

    ---

    ### ⚠️ Disclaimer

    This tool is an academic prototype. While the model achieves high accuracy on the
    test dataset, no automated system can guarantee 100% detection of phishing URLs.
    Always exercise caution online and verify URLs through multiple means.
    """)
