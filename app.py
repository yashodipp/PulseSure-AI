from __future__ import annotations

from datetime import datetime

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from core.data import encode_single_input, iqr_outlier_counts, load_data
from core.model import evaluate_model, feature_importance, load_model
from core.ui import apply_theme, card, hero, plotly_config, section


st.set_page_config(
    page_title="PulseSure AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = ["Home", "Prediction", "Analytics Dashboard", "Data Insights", "Model Performance", "About Project"]


@st.cache_data(show_spinner=False)
def csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8")


def money(value: float) -> str:
    return f"${value:,.0f}"


def chart_style(fig: go.Figure, theme: str, height: int = 390) -> go.Figure:
    dark = theme == "Dark"
    fig.update_layout(
        height=height,
        margin=dict(l=20, r=20, t=55, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#dbeafe" if dark else "#213247", family="DM Sans"),
        title_font=dict(size=18, family="Manrope"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,.12)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,.12)", zeroline=False)
    return fig


def navigation() -> tuple[str, str]:
    with st.sidebar:
        st.markdown("## 🩺 PulseSure AI")
        st.caption("Insurance behavior intelligence")
        st.markdown("---")
        page = st.radio("Workspace", PAGES, label_visibility="collapsed")
        st.markdown("---")
        theme = st.selectbox("Interface theme", ["Dark", "Light"])
        st.markdown('<span class="status"><span class="dot"></span>Model online</span>', unsafe_allow_html=True)
        st.caption("Gradient Boosting · production build")
    return page, theme


def home(df: pd.DataFrame) -> None:
    hero(
        "Clinical insurance intelligence",
        "Understand smoking risk with explainable AI.",
        "PulseSure combines behavioral classification, healthcare cost analytics, and model transparency in one decision-ready workspace.",
    )
    section("Portfolio pulse", "A live snapshot of the insurance population represented by the dataset.")
    smoker_rate = (df["smoker"].eq("yes").mean())
    cols = st.columns(4)
    with cols[0]: card("Members", f"{len(df):,}", "Complete member records")
    with cols[1]: card("Smoker prevalence", f"{smoker_rate:.1%}", "Observed positive class")
    with cols[2]: card("Average annual charge", money(df["charges"].mean()), "Across all policyholders")
    with cols[3]: card("Data readiness", f"{(1-df.isna().sum().sum()/df.size):.0%}", "Non-missing field coverage")

    section("Built for clearer decisions")
    features = [
        ("⚡ Instant classification", "Score a member in seconds with strict training-feature alignment."),
        ("📊 Portfolio analytics", "Explore costs, demographics, BMI, geography, and class patterns."),
        ("🧠 Model transparency", "Review test metrics, ROC performance, confusion matrix, and feature importance."),
    ]
    cols = st.columns(3)
    for col, (title, copy) in zip(cols, features):
        with col: st.markdown(f'<div class="glass"><h3>{title}</h3><p class="section-copy">{copy}</p></div>', unsafe_allow_html=True)

    section("Cost signal")
    summary = df.groupby("smoker", as_index=False)["charges"].mean()
    fig = px.bar(summary, x="smoker", y="charges", color="smoker", title="Average medical charges by smoking status",
                 color_discrete_map={"no": "#2dd4bf", "yes": "#fb7185"}, labels={"charges": "Average charges ($)", "smoker": "Smoking status"})
    st.plotly_chart(chart_style(fig, st.session_state.theme), use_container_width=True, config=plotly_config())

    section("Technology stack")
    st.markdown("`Python`  ·  `Streamlit`  ·  `scikit-learn`  ·  `pandas`  ·  `Plotly`  ·  `Gradient Boosting`")


def prediction(df: pd.DataFrame, model: object) -> None:
    hero("AI risk studio", "Member smoking-risk prediction", "Enter the member profile used by the trained model. Results include probability, confidence, and an actionable review pathway.")
    section("Member profile", "All values are validated against observed dataset ranges.")
    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Age", int(df.age.min()), int(df.age.max()), 35)
        sex = c2.selectbox("Sex", sorted(df.sex.unique()))
        bmi = c3.number_input("BMI", float(df.bmi.min()), float(df.bmi.max()), 28.0, 0.1)
        children = c1.number_input("Children", int(df.children.min()), int(df.children.max()), 1)
        region = c2.selectbox("Region", sorted(df.region.unique()))
        charges = c3.number_input("Annual medical charges ($)", float(df.charges.min()), float(df.charges.max()), float(df.charges.median()), 100.0)
        b1, b2, _ = st.columns([1, 1, 4])
        predict = b1.form_submit_button("Run prediction", use_container_width=True)
        reset = b2.form_submit_button("Reset", use_container_width=True)
    if reset:
        st.session_state.pop("prediction", None)
        st.rerun()
    if predict:
        payload = {"age": int(age), "sex": sex, "bmi": float(bmi), "children": int(children), "region": region, "charges": float(charges)}
        try:
            aligned = encode_single_input(payload, model)
            probabilities = model.predict_proba(aligned)[0]
            predicted = int(model.predict(aligned)[0])
            st.session_state.prediction = {"payload": payload, "predicted": predicted, "probabilities": probabilities.tolist(), "timestamp": datetime.now().isoformat(timespec="seconds")}
        except Exception as exc:
            st.error(f"Prediction failed safely: {exc}")

    result = st.session_state.get("prediction")
    if not result:
        st.info("Complete the member profile and run the model to generate an assessment.")
        return
    positive = float(result["probabilities"][1])
    predicted = int(result["predicted"])
    confidence = max(result["probabilities"])
    section("Assessment result")
    a, b, c = st.columns(3)
    with a: card("Classification", "Likely smoker" if predicted else "Likely non-smoker", "Model-estimated behavioral class")
    with b: card("Confidence", f"{confidence:.1%}", "Probability of predicted class")
    with c: card("Positive-class risk", f"{positive:.1%}", "Estimated smoker probability")
    left, right = st.columns([1.1, 1])
    gauge = go.Figure(go.Indicator(mode="gauge+number", value=positive * 100, number={"suffix": "%"}, title={"text": "Smoker probability"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#fb7185" if positive >= .5 else "#2dd4bf"},
               "steps": [{"range": [0, 35], "color": "rgba(45,212,191,.18)"}, {"range": [35, 65], "color": "rgba(250,204,21,.16)"}, {"range": [65, 100], "color": "rgba(251,113,133,.18)"}], "threshold": {"line": {"color": "#ffffff", "width": 3}, "value": 50}}))
    left.plotly_chart(chart_style(gauge, st.session_state.theme, 330), use_container_width=True, config=plotly_config())
    recommendation = ("Route for eligibility verification and a respectful lifestyle-risk review. Do not use this prediction as a substitute for member disclosure or clinical assessment." if predicted else "Standard review pathway. Continue routine eligibility verification; the model result should not override documented member information.")
    right.markdown(f'<div class="glass"><div class="eyebrow">Recommended next action</div><h3>{"Enhanced review" if predicted else "Standard review"}</h3><p class="section-copy">{recommendation}</p><span class="status"><span class="dot"></span>{"Review suggested" if predicted else "Low model signal"}</span></div>', unsafe_allow_html=True)
    report = pd.DataFrame([{**result["payload"], "prediction": "smoker" if predicted else "non-smoker", "smoker_probability": positive, "confidence": confidence, "generated_at": result["timestamp"]}])
    st.download_button("Download prediction report", csv_bytes(report), "pulsesure_prediction_report.csv", "text/csv")


def analytics(df: pd.DataFrame) -> None:
    hero("Portfolio observatory", "Healthcare and insurance analytics", "Filter the population and explore the strongest cost, demographic, and behavioral patterns with interactive views.")
    with st.expander("Dashboard filters", expanded=True):
        c1, c2, c3 = st.columns(3)
        statuses = c1.multiselect("Smoking status", sorted(df.smoker.unique()), default=sorted(df.smoker.unique()))
        regions = c2.multiselect("Regions", sorted(df.region.unique()), default=sorted(df.region.unique()))
        age_range = c3.slider("Age range", int(df.age.min()), int(df.age.max()), (int(df.age.min()), int(df.age.max())))
    view = df[df.smoker.isin(statuses) & df.region.isin(regions) & df.age.between(*age_range)]
    if view.empty:
        st.warning("No records match the selected filters.")
        return
    cols = st.columns(4)
    with cols[0]: card("Filtered members", f"{len(view):,}", f"{len(view)/len(df):.0%} of portfolio")
    with cols[1]: card("Avg. charge", money(view.charges.mean()), "Filtered population")
    with cols[2]: card("Avg. BMI", f"{view.bmi.mean():.1f}", "kg/m²")
    with cols[3]: card("Smoker rate", f"{view.smoker.eq('yes').mean():.1%}", "Filtered prevalence")
    a, b = st.columns(2)
    fig = px.histogram(view, x="charges", color="smoker", nbins=35, marginal="box", title="Medical charge distribution", color_discrete_map={"no": "#2dd4bf", "yes": "#fb7185"})
    a.plotly_chart(chart_style(fig, st.session_state.theme), use_container_width=True, config=plotly_config())
    counts = view.groupby(["region", "smoker"]).size().reset_index(name="members")
    fig = px.bar(counts, x="region", y="members", color="smoker", barmode="group", title="Members by region and class", color_discrete_map={"no": "#60a5fa", "yes": "#fb7185"})
    b.plotly_chart(chart_style(fig, st.session_state.theme), use_container_width=True, config=plotly_config())
    a, b = st.columns(2)
    fig = px.scatter(view, x="bmi", y="charges", color="smoker", size="age", hover_data=["sex", "region", "children"], title="BMI, age, and cost relationship", color_discrete_map={"no": "#2dd4bf", "yes": "#fb7185"})
    a.plotly_chart(chart_style(fig, st.session_state.theme), use_container_width=True, config=plotly_config())
    pie = view.smoker.value_counts().rename_axis("status").reset_index(name="members")
    fig = px.pie(pie, names="status", values="members", hole=.62, title="Class composition", color="status", color_discrete_map={"no": "#2dd4bf", "yes": "#fb7185"})
    b.plotly_chart(chart_style(fig, st.session_state.theme), use_container_width=True, config=plotly_config())
    numeric = view[["age", "bmi", "children", "charges"]].corr()
    fig = px.imshow(numeric, text_auto=".2f", color_continuous_scale="Tealrose", zmin=-1, zmax=1, title="Numeric correlation heatmap")
    st.plotly_chart(chart_style(fig, st.session_state.theme), use_container_width=True, config=plotly_config())
    age_cost = view.assign(age_band=pd.cut(view.age, bins=[17, 25, 35, 45, 55, 65], labels=["18–25", "26–35", "36–45", "46–55", "56–64"])).groupby(["age_band", "smoker"], observed=False)["charges"].mean().reset_index()
    fig = px.line(age_cost, x="age_band", y="charges", color="smoker", markers=True, title="Average charges across age bands", color_discrete_map={"no": "#2dd4bf", "yes": "#fb7185"})
    st.plotly_chart(chart_style(fig, st.session_state.theme), use_container_width=True, config=plotly_config())


def insights(df: pd.DataFrame) -> None:
    hero("Data trust center", "Dataset quality and statistical profile", "Inspect completeness, consistency, schema, summary statistics, and univariate outliers before trusting downstream decisions.")
    cols = st.columns(4)
    with cols[0]: card("Rows", f"{df.shape[0]:,}", "Policyholder records")
    with cols[1]: card("Columns", str(df.shape[1]), "Six predictors + target")
    with cols[2]: card("Missing cells", f"{df.isna().sum().sum():,}", "Across the complete dataset")
    with cols[3]: card("Duplicate rows", f"{df.duplicated().sum():,}", "Exact record duplicates")
    section("Schema and completeness")
    schema = pd.DataFrame({"Column": df.columns, "Data type": df.dtypes.astype(str).values, "Missing": df.isna().sum().values, "Unique": df.nunique().values})
    st.dataframe(schema, use_container_width=True, hide_index=True)
    section("Statistical summary")
    st.dataframe(df.describe(include="all").transpose().reset_index(names="Feature"), use_container_width=True, hide_index=True)
    section("Outlier analysis", "IQR method: observations below Q1 − 1.5×IQR or above Q3 + 1.5×IQR.")
    outliers = iqr_outlier_counts(df)
    fig = px.bar(outliers, x="Feature", y="Outliers", color="Rate", title="Numeric outlier counts", color_continuous_scale="Tealrose")
    st.plotly_chart(chart_style(fig, st.session_state.theme), use_container_width=True, config=plotly_config())
    st.dataframe(outliers.style.format({"Rate": "{:.1%}"}), use_container_width=True, hide_index=True)
    section("Dataset preview")
    st.dataframe(df, use_container_width=True, hide_index=True, height=420)
    st.download_button("Download dataset snapshot", csv_bytes(df), "expenses_snapshot.csv", "text/csv")


def performance(df: pd.DataFrame, model: object) -> None:
    hero("Model assurance", "Gradient Boosting performance", "Review predictive quality on the notebook's reproducible 20% holdout split, plus ranking behavior and feature contribution.")
    with st.spinner("Evaluating the model…"):
        metrics = evaluate_model(model, df)
    cols = st.columns(5)
    for col, label, key in zip(cols, ["Accuracy", "Precision", "Recall", "F1 score", "ROC AUC"], ["accuracy", "precision", "recall", "f1", "auc"]):
        with col: card(label, f"{metrics[key]:.1%}", f"{metrics['test_size']} holdout records")
    a, b = st.columns(2)
    matrix = metrics["matrix"]
    fig = px.imshow(matrix, text_auto=True, labels=dict(x="Predicted class", y="Actual class", color="Members"), x=["Non-smoker", "Smoker"], y=["Non-smoker", "Smoker"], color_continuous_scale="Teal", title="Confusion matrix")
    a.plotly_chart(chart_style(fig, st.session_state.theme), use_container_width=True, config=plotly_config())
    roc = go.Figure()
    roc.add_trace(go.Scatter(x=metrics["fpr"], y=metrics["tpr"], mode="lines", name=f"Gradient Boosting (AUC {metrics['auc']:.3f})", line=dict(color="#2dd4bf", width=3)))
    roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random baseline", line=dict(color="#94a3b8", dash="dash")))
    roc.update_layout(title="Receiver operating characteristic", xaxis_title="False positive rate", yaxis_title="True positive rate")
    b.plotly_chart(chart_style(roc, st.session_state.theme), use_container_width=True, config=plotly_config())
    section("Feature importance", "Relative split contribution within the fitted Gradient Boosting ensemble.")
    importance = feature_importance(model).head(18).sort_values("importance")
    if importance.empty:
        st.info("This model does not expose native feature importance.")
    else:
        fig = px.bar(importance, x="importance", y="feature", orientation="h", color="importance", color_continuous_scale="Teal", title="Top model drivers")
        st.plotly_chart(chart_style(fig, st.session_state.theme, 520), use_container_width=True, config=plotly_config())
    section("Model controls")
    st.markdown("`Algorithm: GradientBoostingClassifier` · `Validation: 80/20 holdout` · `Random state: 42` · `Serialized with scikit-learn 1.6.1`")
    st.warning("This model predicts smoking status from insurance data. It is a decision-support signal, not verified disclosure, diagnosis, or a basis for autonomous adverse action.")


def about(df: pd.DataFrame) -> None:
    hero("About PulseSure", "A responsible insurance intelligence product", "A polished Streamlit application built around a tuned Gradient Boosting classifier trained on the Medical Insurance Payout dataset.")
    section("Project objective")
    st.markdown("PulseSure AI estimates whether a policyholder is likely to be a smoker using **age, sex, BMI, number of children, region, and annual medical charges**. The target is the binary `smoker` field.")
    a, b = st.columns(2)
    a.markdown('<div class="glass"><div class="eyebrow">Machine learning</div><h3>Gradient Boosting Classifier</h3><p class="section-copy">The supplied notebook performs one-hot encoding, a reproducible train/test split, randomized hyperparameter search, and model serialization.</p></div>', unsafe_allow_html=True)
    b.markdown('<div class="glass"><div class="eyebrow">Product principle</div><h3>Human review stays in the loop</h3><p class="section-copy">Predictions are probabilistic signals. Sensitive insurance decisions require documented evidence, fairness checks, governance, and qualified human oversight.</p></div>', unsafe_allow_html=True)
    section("Data card")
    st.markdown(f"**{len(df):,} records** · **{df.shape[1]} columns** · **{df.smoker.eq('yes').mean():.1%} positive class** · **{df.isna().sum().sum()} missing values**")
    section("Responsible-use checklist")
    st.markdown("- Verify consent, lawful purpose, and data minimization.\n- Monitor performance and calibration across demographic groups.\n- Never interpret the output as clinical diagnosis or confirmed disclosure.\n- Log model version, inputs, reviewer outcome, and overrides.\n- Retrain only through a governed, reproducible validation process.")
    st.caption("PulseSure AI · Streamlit + scikit-learn · v1.0.0")


def main() -> None:
    page, theme = navigation()
    st.session_state.theme = theme
    apply_theme(theme)
    try:
        df = load_data()
        model = load_model()
    except Exception as exc:
        st.error(f"Application startup failed safely: {exc}")
        st.stop()
    routes = {
        "Home": lambda: home(df),
        "Prediction": lambda: prediction(df, model),
        "Analytics Dashboard": lambda: analytics(df),
        "Data Insights": lambda: insights(df),
        "Model Performance": lambda: performance(df, model),
        "About Project": lambda: about(df),
    }
    routes[page]()


if __name__ == "__main__":
    main()
