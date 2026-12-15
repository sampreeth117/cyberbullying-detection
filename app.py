"""Streamlit web application for Detection & Classification of Cyberbullying Words."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.config import BENCHMARK_METRICS_PATH, CATEGORY_DISPLAY_NAMES
from src.predict import CyberbullyingPredictor
from src.train import train_and_benchmark

st.set_page_config(
    page_title="Cyberbullying Words Detection & Classification",
    page_icon="🛡️",
    layout="wide",
)

EXAMPLE_TEXTS = {
    "Not Cyberbullying": "Great job on the presentation today, really impressive work!",
    "Gender-Based": "Girls shouldn't even be allowed in coding competitions, stick to makeup.",
    "Religion-Based": "Your religion is a joke and doesn't belong in this country.",
    "Age-Based": "Shut up boomer, you're too old to understand how technology works.",
    "Ethnicity-Based": "People from your race are all lazy and dishonest, go back to your own country.",
    "Other Cyberbullying": "You are an absolute loser and nobody likes your worthless posts, delete your account.",
}


@st.cache_resource
def load_predictor() -> CyberbullyingPredictor:
    if not BENCHMARK_METRICS_PATH.exists():
        train_and_benchmark()
    return CyberbullyingPredictor()


def load_benchmarks() -> dict:
    if not BENCHMARK_METRICS_PATH.exists():
        return train_and_benchmark()
    with open(BENCHMARK_METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _select_sample(sample_text: str) -> None:
    st.session_state.input_text = sample_text
    st.session_state.auto_analyze = True


def render_single_classifier(predictor: CyberbullyingPredictor) -> None:
    st.subheader("Real-Time Text Classification")
    st.write("Enter a message or pick a sample below to detect and classify cyberbullying across 6 categories.")

    if "input_text" not in st.session_state:
        st.session_state.input_text = ""
    if "auto_analyze" not in st.session_state:
        st.session_state.auto_analyze = False

    cols = st.columns(len(EXAMPLE_TEXTS))
    for col, (label, sample) in zip(cols, EXAMPLE_TEXTS.items()):
        col.button(
            label,
            width="stretch",
            on_click=_select_sample,
            args=(sample,),
        )

    user_text = st.text_area(
        "Text to analyze",
        key="input_text",
        height=130,
        placeholder="Type or paste a comment, tweet, or message here...",
    )

    analyze_clicked = st.button("Analyze Text", type="primary")
    should_analyze = analyze_clicked or st.session_state.auto_analyze
    if st.session_state.auto_analyze:
        st.session_state.auto_analyze = False

    if should_analyze:
        if not user_text.strip():
            st.warning("Please enter some text before analyzing.")
            return

        result = predictor.predict(user_text)

        col_res, col_conf = st.columns([2, 1])
        with col_res:
            if result.is_cyberbullying:
                st.error(f"**Cyberbullying Detected** — Category: **{result.display_label}** (`{result.label}`)")
            else:
                st.success(f"**Safe Content** — Category: **{result.display_label}** (`{result.label}`)")
        with col_conf:
            st.metric("Model Confidence", f"{result.confidence * 100:.1f}%")

        chart_col, words_col = st.columns([3, 2])
        with chart_col:
            st.markdown("#### Category Probabilities")
            prob_df = pd.DataFrame(
                [
                    {
                        "Category": CATEGORY_DISPLAY_NAMES.get(k, k),
                        "Probability": v,
                    }
                    for k, v in result.probabilities.items()
                ]
            ).sort_values("Probability", ascending=True)
            st.bar_chart(prob_df.set_index("Category"))

        with words_col:
            st.markdown("#### Key Detected Terms (TF-IDF)")
            if result.top_words:
                words_df = pd.DataFrame(result.top_words, columns=["Term", "TF-IDF Weight"])
                st.dataframe(words_df, width="stretch", hide_index=True)
            else:
                st.info("No significant vocabulary tokens extracted after cleaning.")


def render_batch_classifier(predictor: CyberbullyingPredictor) -> None:
    st.subheader("Batch CSV Classification")
    st.write("Upload a CSV file containing a text column to classify all rows at once.")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is None:
        return

    df = pd.read_csv(uploaded)
    if df.empty:
        st.warning("The uploaded CSV is empty.")
        return

    text_col = st.selectbox("Select text column", options=list(df.columns))
    if st.button("Run Batch Prediction", type="primary"):
        results = predictor.predict_batch(df[text_col].fillna("").astype(str).tolist())
        out_df = df.copy()
        out_df["predicted_label"] = [r.label for r in results]
        out_df["predicted_category"] = [r.display_label for r in results]
        out_df["is_cyberbullying"] = [r.is_cyberbullying for r in results]
        out_df["confidence"] = [r.confidence for r in results]

        flagged = int(out_df["is_cyberbullying"].sum())
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Rows", len(out_df))
        c2.metric("Cyberbullying Flagged", flagged)
        c3.metric("Safe Rows", len(out_df) - flagged)

        st.dataframe(out_df.head(100), width="stretch")
        csv_bytes = out_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Predictions CSV",
            data=csv_bytes,
            file_name="cyberbullying_predictions.csv",
            mime="text/csv",
        )


def render_benchmark_dashboard() -> None:
    st.subheader("Supervised Model Benchmarking & SVC Diagnostics")
    report = load_benchmarks()

    m1, m2, m3 = st.columns(3)
    m1.metric("Dataset Samples", report["total_samples"])
    m2.metric("Train / Test Split", f"{report['train_samples']} / {report['test_samples']}")
    top_model = report["benchmarks"][0]
    m3.metric("Top Model", f"{top_model['model']} ({top_model['accuracy'] * 100:.2f}%)")

    bench_df = pd.DataFrame(report["benchmarks"])
    st.markdown("#### Model Comparison")
    st.dataframe(bench_df, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Accuracy vs. False Positive Rate")
        plot_df = bench_df.set_index("model")[["accuracy", "false_positive_rate"]]
        st.bar_chart(plot_df)

    with c2:
        st.markdown("#### SVC Confusion Matrix")
        cm = np.array(report["svc_confusion_matrix"])
        labels = [CATEGORY_DISPLAY_NAMES.get(c, c) for c in report["categories"]]

        fig, ax = plt.subplots(figsize=(6, 4.5))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8)

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        plt.tight_layout()
        st.pyplot(fig)

    if st.button("Retrain & Refresh Benchmarks"):
        with st.spinner("Training models and updating benchmarks..."):
            train_and_benchmark()
            st.cache_resource.clear()
        st.success("Models retrained and benchmarks updated!")
        st.rerun()


def main() -> None:
    st.title("🛡️ Detection & Classification of Cyberbullying Words")
    st.caption("Python • Scikit-Learn • Support Vector Classifier (SVC) • Streamlit")

    predictor = load_predictor()

    tab1, tab2, tab3 = st.tabs(["Single Text Classifier", "Batch CSV Analysis", "Model Benchmarks"])
    with tab1:
        render_single_classifier(predictor)
    with tab2:
        render_batch_classifier(predictor)
    with tab3:
        render_benchmark_dashboard()


if __name__ == "__main__":
    main()
