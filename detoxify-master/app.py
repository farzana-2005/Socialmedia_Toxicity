import ssl
import certifi
ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())

import streamlit as st
import pandas as pd
from detoxify import Detoxify
import plotly.express as px
from datetime import datetime
import base64

# ------------------ PAGE CONFIG ------------------
st.set_page_config(page_title="AI Toxicity Detector", layout="wide")

st.title("🛡️ AI Toxicity Detection System ")

# ------------------ SESSION STATE ------------------
if "history" not in st.session_state:
    st.session_state.history = []

# ------------------ FUNCTIONS ------------------
def get_severity(score):
    if score < 0.3:
        return "🟢 Safe"
    elif score < 0.6:
        return "🟡 Warning"
    else:
        return "🔴 Toxic"

def analyze_text(text):
    result = Detoxify("original").predict(text)

    toxic_score = result["toxicity"]
    severity = get_severity(toxic_score)

    return result, severity

# ------------------ INPUT MODE ------------------
mode = st.radio("Choose Mode", ["Single Comment", "Batch Comments"])

# ------------------ SINGLE COMMENT ------------------
if mode == "Single Comment":
    text = st.text_area("Enter a comment")

    if st.button("Analyze"):
        if text.strip():

            result, severity = analyze_text(text)

            st.subheader("📊 Result")
            st.write(result)

            st.subheader("⚠️ Severity Level")
            st.markdown(f"### {severity}")

            # Explanation Panel
            st.subheader("🧠 Explanation")
            st.write("Toxicity model analyzes insults, identity attacks, threats, and obscene language probabilities.")

            # Save history
            st.session_state.history.append({
                "text": text,
                "toxicity": result["toxicity"],
                "severe_toxicity": result["severe_toxicity"],
                "insult": result["insult"],
                "threat": result["threat"],
                "identity_attack": result["identity_attack"],
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "severity": severity
            })

# ------------------ BATCH MODE ------------------
else:
    texts = st.text_area("Enter multiple comments (one per line)")

    if st.button("Analyze Batch"):
        if texts.strip():

            lines = texts.split("\n")
            batch_results = []

            for line in lines:
                result, severity = analyze_text(line)

                batch_results.append({
                    "text": line,
                    "toxicity": result["toxicity"],
                    "insult": result["insult"],
                    "threat": result["threat"],
                    "identity_attack": result["identity_attack"],
                    "severity": severity
                })

                st.session_state.history.append({
                    "text": line,
                    "toxicity": result["toxicity"],
                    "severe_toxicity": result["severe_toxicity"],
                    "insult": result["insult"],
                    "threat": result["threat"],
                    "identity_attack": result["identity_attack"],
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "severity": severity
                })

            df = pd.DataFrame(batch_results)

            st.subheader("📋 Batch Results")
            st.dataframe(df)

# ------------------ DASHBOARD ------------------
st.divider()
st.subheader("📊 Analytics Dashboard")

if len(st.session_state.history) > 0:

    df_history = pd.DataFrame(st.session_state.history)

    col1, col2 = st.columns(2)

    with col1:
        fig = px.histogram(df_history, x="severity", title="Severity Distribution")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = px.line(df_history, x="timestamp", y="toxicity", title="Toxicity Over Time")
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("📁 Full History")
    st.dataframe(df_history)

    # ------------------ DOWNLOAD REPORT ------------------
    csv = df_history.to_csv(index=False).encode()

    st.download_button(
        "⬇️ Download Report (CSV)",
        data=csv,
        file_name="toxicity_report.csv",
        mime="text/csv"
    )

else:
    st.info("No data yet. Start analyzing comments.")