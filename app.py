"""Insurance claims fraud detection: data exploration, model comparison and an investigation-threshold tool."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from fraud_model import SEED, compare_models, load_data, make_models, split

INK, TEAL, AMBER, RED = "#1B2733", "#0B6E69", "#B7791F", "#B3261E"
LAYOUT = dict(template="plotly_white", margin=dict(l=0, r=0, t=10, b=0))

st.set_page_config(page_title="Insurance fraud detection", layout="wide")


@st.cache_resource(show_spinner="Training and comparing models (about 20 seconds on first load)")
def train():
    X, y = load_data()
    models = make_models(X)
    cv = compare_models(X, y, models)
    best = cv["ROC AUC"].idxmax()
    Xtr, Xte, ytr, yte = split(X, y)
    model = clone(models[best]).fit(Xtr, ytr)
    proba = model.predict_proba(Xte)[:, 1]
    imp = permutation_importance(model, Xte, yte, scoring="roc_auc", n_repeats=10, random_state=SEED)
    importance = pd.Series(imp.importances_mean, index=Xte.columns).sort_values(ascending=False).head(10)
    return X, y, cv, best, Xte, yte, proba, importance


X, y, cv, best, Xte, yte, proba, importance = train()
data = X.assign(fraud=y)

st.title("Insurance fraud detection")
st.caption("A public auto-insurance claims sample: explore the data, compare models and test how many claims to investigate.")
tab1, tab2, tab3, tab4 = st.tabs(["Claims overview", "Models", "Investigation threshold", "Score a claim"])

with tab1:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Claims", f"{len(data):,}")
    k2.metric("Fraud rate", f"{y.mean():.1%}")
    k3.metric("Average claim, not fraud", f"{data.loc[data.fraud == 0, 'total_claim_amount'].mean():,.0f}")
    k4.metric("Average claim, fraud", f"{data.loc[data.fraud == 1, 'total_claim_amount'].mean():,.0f}")
    cats = X.select_dtypes(exclude="number").columns.tolist()
    col = st.selectbox("Break down the fraud rate by", cats, index=cats.index("incident_severity"))
    rate = data.groupby(col)["fraud"].agg(["mean", "size"]).sort_values("mean")
    left, right = st.columns(2)
    bar = go.Figure(go.Bar(x=rate["mean"], y=rate.index.astype(str), orientation="h", marker_color=TEAL, customdata=rate["size"],
                           hovertemplate="%{y}: %{x:.0%} fraud (%{customdata} claims)<extra></extra>"))
    bar.add_vline(x=y.mean(), line_dash="dot", line_color=INK, annotation_text="overall")
    bar.update_layout(height=max(300, 30 * len(rate)), xaxis_tickformat=".0%", xaxis_title="Share of claims flagged as fraud", **LAYOUT)
    left.plotly_chart(bar)
    box = go.Figure()
    for flag, label, color in ((0, "Not fraud", INK), (1, "Fraud", RED)):
        box.add_trace(go.Box(y=data.loc[data.fraud == flag, "total_claim_amount"], name=label, marker_color=color))
    box.update_layout(height=320, yaxis_title="Total claim amount", showlegend=False, **LAYOUT)
    right.plotly_chart(box)

with tab2:
    st.markdown("**5-fold cross-validation on all 1,000 claims**")
    st.dataframe(cv.rename(columns={"AUC std": "AUC std dev"}).round(3))
    st.write(
        f"Selected model: **{best}**, the highest cross-validated ROC AUC. On a held-out test set of {len(yte)} claims it scores "
        f"ROC AUC {roc_auc_score(yte, proba):.3f} and average precision {average_precision_score(yte, proba):.3f}."
    )
    fpr, tpr, _ = roc_curve(yte, proba)
    prec, rec, _ = precision_recall_curve(yte, proba)
    a, b = st.columns(2)
    roc = go.Figure()
    roc.add_scatter(x=fpr, y=tpr, line=dict(color=TEAL))
    roc.add_scatter(x=[0, 1], y=[0, 1], line=dict(color="grey", dash="dot"))
    roc.update_layout(height=320, xaxis_title="False positive rate", yaxis_title="True positive rate", showlegend=False, **LAYOUT)
    a.plotly_chart(roc)
    pr = go.Figure()
    pr.add_scatter(x=rec, y=prec, line=dict(color=AMBER))
    pr.update_layout(height=320, xaxis_title="Recall", yaxis_title="Precision", showlegend=False, **LAYOUT)
    b.plotly_chart(pr)
    st.markdown("**What drives the score** (drop in test ROC AUC when a column is shuffled)")
    imp = go.Figure(go.Bar(x=importance.values[::-1], y=importance.index[::-1], orientation="h", marker_color=TEAL))
    imp.update_layout(height=340, **LAYOUT)
    st.plotly_chart(imp)

with tab3:
    c1, c2, c3 = st.columns(3)
    thr = c1.slider("Investigate claims with a fraud score of at least", 0.05, 0.95, 0.5, 0.05)
    cost = c2.number_input("Cost to investigate one claim", 0, 10000, 500, 50)
    saved = c3.slider("Share of a caught fraudulent claim that is saved", 0.5, 1.0, 0.8, 0.05)
    avg_fraud = Xte.loc[yte == 1, "total_claim_amount"].mean()

    def outcome(t):
        flag = proba >= t
        actual = yte.values == 1
        tp, fp = int((flag & actual).sum()), int((flag & ~actual).sum())
        fn, tn = int((~flag & actual).sum()), int((~flag & ~actual).sum())
        return dict(tp=tp, fp=fp, fn=fn, tn=tn, net=tp * avg_fraud * saved - flag.sum() * cost)

    o = outcome(thr)
    flagged = o["tp"] + o["fp"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Claims investigated", f"{flagged / len(yte):.0%}")
    m2.metric("Precision", f"{o['tp'] / flagged:.0%}" if flagged else "n/a")
    m3.metric("Fraud caught (recall)", f"{o['tp'] / (o['tp'] + o['fn']):.0%}")
    m4.metric("Net value on the test claims", f"{o['net']:,.0f}")
    st.dataframe(pd.DataFrame([[o["tn"], o["fp"]], [o["fn"], o["tp"]]], index=["Actually not fraud", "Actually fraud"], columns=["Fast-tracked", "Investigated"]))
    ts = np.arange(0.05, 0.96, 0.01)
    net = go.Figure()
    net.add_scatter(x=ts, y=[outcome(t)["net"] for t in ts], line=dict(color=TEAL), name="Net value")
    net.add_vline(x=thr, line_dash="dot", line_color=INK)
    net.update_layout(height=320, xaxis_title="Fraud score threshold", yaxis_title="Net value", showlegend=False, **LAYOUT)
    st.plotly_chart(net)
    st.caption(
        f"Net value = fraud caught x average fraudulent claim ({avg_fraud:,.0f}) x share saved, minus investigation costs. "
        "Cost and share saved are illustrative assumptions, and the test set is only 250 claims, so treat the curve as indicative."
    )

with tab4:
    n = st.number_input("Test-set claim number", 1, len(Xte), 1)
    score = proba[n - 1]
    s1, s2, s3 = st.columns(3)
    s1.metric("Fraud score", f"{score:.0%}")
    s2.metric("Decision at the chosen threshold", "Investigate" if score >= thr else "Fast-track")
    s3.metric("Actual outcome", "Fraud" if yte.iloc[n - 1] else "Not fraud")
    st.dataframe(Xte.iloc[[n - 1]].T.astype(str))

with st.expander("How this works"):
    st.markdown(
        "- **Data:** 1,000 anonymised auto-insurance claims, about a quarter labelled fraudulent. Identifiers and raw dates are dropped.\n"
        "- **Models:** logistic regression, random forest and gradient boosting in scikit-learn pipelines (one-hot encoding, class weighting), "
        "compared with stratified 5-fold cross-validation.\n"
        "- **Evaluation:** a stratified 25% hold-out set scores the selected model, so none of its numbers come from training data.\n"
        "- **Limits:** a small public sample, so results are indicative only. This is an educational project, not a production fraud system."
    )
st.caption("Data: Aqqad, A. (2023). insurance_claims. Mendeley Data, V2, doi:10.17632/992mh7dk9y.2, licensed CC BY 4.0.")
