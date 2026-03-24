import streamlit as st
import torch
from transformers import BertTokenizer, BertForSequenceClassification
import re
import pandas as pd
from datetime import datetime

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Mental Health Monitor",
    page_icon="🧠",
    layout="wide"
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
.risk-high   { background:#ff4b4b22; border-left:5px solid #ff4b4b; padding:15px; border-radius:5px; }
.risk-low    { background:#21c35422; border-left:5px solid #21c354; padding:15px; border-radius:5px; }
.metric-card { background:#1e1e2e; padding:15px; border-radius:10px; text-align:center; }
</style>
""", unsafe_allow_html=True)

# ── Load model ────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model_path = "../models/bert_mental_health"
    tokenizer = BertTokenizer.from_pretrained(model_path)
    model = BertForSequenceClassification.from_pretrained(model_path)
    model.eval()
    return tokenizer, model

tokenizer, model = load_model()

# ── Session state for history ─────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []

# ── Text cleaning ─────────────────────────────────────────────
def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'@\w+|#\w+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ── Prediction ────────────────────────────────────────────────
def predict(text):
    cleaned = clean_text(text)
    inputs = tokenizer(cleaned, return_tensors="pt",
                       truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)
        pred = torch.argmax(probs, dim=1).item()
        suicidal_prob = probs[0][1].item() * 100
        safe_prob     = probs[0][0].item() * 100
    return pred, suicidal_prob, safe_prob

# ── Risk level label ──────────────────────────────────────────
def risk_level(prob):
    if prob >= 80:   return "Critical", "🔴"
    elif prob >= 60: return "High",     "🟠"
    elif prob >= 40: return "Moderate", "🟡"
    else:            return "Low",      "🟢"

# ── Header ────────────────────────────────────────────────────
st.title("🧠 Mental Health Monitoring & Suicide Risk Detection")
st.markdown("Fine-tuned **BERT model** trained on 259,000+ samples with **98% accuracy**")
st.markdown("---")

# ── Layout: two columns ───────────────────────────────────────
col1, col2 = st.columns([3, 2])

with col1:
    st.subheader("Analyze Text")
    user_input = st.text_area(
        "Enter a message or social media post:",
        height=180,
        placeholder="Type or paste text here..."
    )

    if st.button("🔍 Analyze", use_container_width=True):
        if user_input.strip() == "":
            st.warning("Please enter some text first.")
        else:
            with st.spinner("Analyzing with BERT..."):
                label, suicidal_prob, safe_prob = predict(user_input)

            level, emoji = risk_level(suicidal_prob if label == 1 else 100 - suicidal_prob)

            st.markdown("---")

            # ── Metrics row ───────────────────────────────────
            m1, m2, m3 = st.columns(3)
            m1.metric("Suicidal Risk",    f"{suicidal_prob:.1f}%")
            m2.metric("Safe Probability", f"{safe_prob:.1f}%")
            m3.metric("Risk Level",       f"{emoji} {level}")

            st.markdown("---")

            # ── Result box ────────────────────────────────────
            if label == 1:
                st.error(f"⚠️ **{level} Risk Detected** ({suicidal_prob:.1f}% confidence)")
                st.markdown("""
                ### Immediate Help Resources (India):
                | Helpline | Number |
                |----------|--------|
                | iCall | 9152987821 |
                | Vandrevala Foundation | 1860-2662-345 (24/7) |
                | NIMHANS | 080-46110007 |
                | AASRA | 9820466627 |
                | International (Befrienders) | befrienders.org |
                """)
            else:
                st.success(f"✅ **Low Risk — {safe_prob:.1f}% confidence the text is safe**")
                st.info("No immediate suicidal ideation detected. Regular mental health check-ins are still recommended.")

            # ── Save to history ───────────────────────────────
            st.session_state.history.append({
                "Time":       datetime.now().strftime("%H:%M:%S"),
                "Text":       user_input[:60] + "..." if len(user_input) > 60 else user_input,
                "Result":     "⚠️ Risk" if label == 1 else "✅ Safe",
                "Risk %":     f"{suicidal_prob:.1f}%",
                "Risk Level": level
            })

            st.markdown("---")
            st.caption("⚠️ For research purposes only. Always consult a qualified mental health professional.")

with col2:
    st.subheader("Analysis History")

    if st.session_state.history:
        history_df = pd.DataFrame(st.session_state.history)
        st.dataframe(history_df, use_container_width=True, hide_index=True)

        # Count stats
        total   = len(history_df)
        at_risk = sum(1 for r in st.session_state.history if "Risk" in r["Result"] and "✅" not in r["Result"])
        safe    = total - at_risk

        st.markdown("---")
        s1, s2 = st.columns(2)
        s1.metric("Total Analyzed", total)
        s2.metric("At Risk", at_risk)

        if st.button("Clear History", use_container_width=True):
            st.session_state.history = []
            st.rerun()
    else:
        st.info("No analyses yet. Results will appear here after each analysis.")

    st.markdown("---")
    st.subheader("About This Model")
    st.markdown("""
    | Detail | Value |
    |--------|-------|
    | Model | BERT-base-uncased |
    | Accuracy | 98% |
    | Training Data | 259,394 samples |
    | Classes | Suicidal / Non-Suicidal |
    | Dataset | Mental Health + Reddit |
    """)
