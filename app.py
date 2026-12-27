"""Interactive synthetic lending decision review application."""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.model import TARGET, evaluate_lending_models, generate_lending_data

st.set_page_config(
    page_title="Explainable Lending Decision Intelligence",
    page_icon="L",
    layout="wide",
)
st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] { background: #07111f; color: #eef5ff; }
    [data-testid="stSidebar"] { background: #0d1b2a; }
    .lab-banner { border: 1px solid #20cddd; border-radius: 16px; padding: 1.1rem 1.4rem;
        background: linear-gradient(115deg, #102235, #0b1524); margin-bottom: 1.2rem; }
    .lab-kicker { color: #20cddd; letter-spacing: .16em; font-size: .72rem; font-weight: 700; }
    div[data-testid="stMetric"] { background: #102235; border: 1px solid #1a5663;
        border-radius: 12px; padding: .8rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="lab-banner">
      <div class="lab-kicker">THE PREDICTIVE INTELLIGENCE LAB / PROJECT 01</div>
      <h1>Explainable Lending Decision Intelligence</h1>
      <p>Synthetic probability calibration, reason codes, and policy-threshold review.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.warning(
    "Synthetic demonstration only. This model is not credit advice and must not make "
    "real lending decisions."
)

with st.sidebar:
    st.header("Simulation controls")
    sample_count = st.slider("Synthetic applications", 400, 2_500, 1_200, step=100)
    seed = st.number_input("Random seed", min_value=0, max_value=99_999, value=42)
    threshold = st.slider("Enhanced-review threshold", 0.05, 0.90, 0.35, step=0.01)
    st.caption("The synthetic member segment is used only for a group-level diagnostic.")

data = generate_lending_data(sample_count, int(seed))
analysis = evaluate_lending_models(data, float(threshold), int(seed))
metrics = analysis["metrics"]
boost_metrics = metrics.loc[metrics["model"] == "Calibrated gradient boosting"].iloc[0]
flagged = analysis["scored_data"]["review_flag"]

metric_columns = st.columns(4)
metric_columns[0].metric("Holdout ROC-AUC", f"{boost_metrics['roc_auc']:.3f}")
metric_columns[1].metric("Holdout Brier score", f"{boost_metrics['brier_score']:.3f}")
metric_columns[2].metric("Applications flagged", f"{int(flagged.sum()):,}")
metric_columns[3].metric("Synthetic event rate", f"{data[TARGET].mean():.1%}")

overview_tab, model_tab, fairness_tab, workflow_tab = st.tabs(
    ["Data exploration", "Model evaluation", "Fairness & explanations", "Technical workflow"]
)

with overview_tab:
    left, right = st.columns(2)
    with left:
        fig = px.histogram(
            data,
            x="debt_to_income",
            color=TARGET,
            nbins=28,
            barmode="overlay",
            opacity=0.75,
            title="Debt-to-income distribution<br>by synthetic outcome",
            labels={TARGET: "Default event"},
            color_discrete_sequence=["#20cddd", "#ff8b72"],
        )
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = px.scatter(
            data.sample(min(700, len(data)), random_state=int(seed)),
            x="revolving_utilization",
            y="debt_to_income",
            color=TARGET,
            hover_data=["annual_income_k", "recent_delinquencies"],
            title="Synthetic application<br>feature space",
            color_discrete_sequence=["#20cddd", "#ff8b72"],
        )
        st.plotly_chart(fig, width="stretch")
    st.dataframe(data.head(30), width="stretch", hide_index=True)

with model_tab:
    st.subheader("Stratified holdout comparison")
    st.dataframe(metrics, width="stretch", hide_index=True)
    curve = go.Figure()
    curve.add_trace(
        go.Scatter(
            x=analysis["threshold_curve"]["recall"],
            y=analysis["threshold_curve"]["precision"],
            mode="lines",
            line={"color": "#20cddd", "width": 3},
            name="Calibrated gradient boosting",
        )
    )
    curve.update_layout(
        title="Holdout precision-recall curve",
        xaxis_title="Recall",
        yaxis_title="Precision",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(13,27,42,.72)",
    )
    st.plotly_chart(curve, width="stretch")
    st.caption(
        f"The review threshold is {threshold:.2f}. Threshold changes review volume and "
        "error trade-offs; they do not establish an approval policy."
    )

with fairness_tab:
    left, right = st.columns(2)
    with left:
        st.subheader("Synthetic-segment diagnostics")
        st.dataframe(analysis["fairness"], width="stretch", hide_index=True)
        st.caption(
            "These segments are fictional and are not protected-class measurements. "
            "Rate differences are a prompt for review, not a fairness certification."
        )
    with right:
        fig = px.bar(
            analysis["explanation"],
            x="mean_absolute_shap",
            y="feature",
            orientation="h",
            title="Logistic baseline: mean absolute SHAP contribution",
            color_discrete_sequence=["#20cddd"],
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(13,27,42,.72)",
        )
        st.plotly_chart(fig, width="stretch")

with workflow_tab:
    st.subheader("Decision-support workflow")
    st.markdown(
        """
        1. Generate fictional borrower records with a fixed seed.
        2. Hold out applications before model fitting; the synthetic segment is not a feature.
        3. Compare logistic regression with calibrated gradient boosting.
        4. Inspect calibration, threshold trade-offs, group rates, and SHAP reason signals.
        5. Route flagged records to a human reviewer; no automated approval is produced.
        """
    )
    st.info(
        "The SHAP chart describes the logistic-regression baseline. It is not a causal "
        "explanation and does not establish regulatory compliance."
    )

st.subheader("Download synthetic records and model outputs")
download_columns = st.columns(2)
download_columns[0].download_button(
    "Download synthetic applications",
    data=data.to_csv(index=False).encode("utf-8"),
    file_name="synthetic_lending_applications.csv",
    mime="text/csv",
)
download_columns[1].download_button(
    "Download scored review queue",
    data=analysis["scored_data"].to_csv(index=False).encode("utf-8"),
    file_name="synthetic_lending_review_queue.csv",
    mime="text/csv",
)
st.caption(
    "All records, labels, scores, and displayed metrics are generated from synthetic data "
    "at runtime. No client history or production result is represented."
)
