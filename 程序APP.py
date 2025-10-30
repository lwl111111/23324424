# 程序APP.py — Clinician view：只给风险徽章着色；Top-7 + Other；两位小数文本不截断
import os
os.environ["OMP_NUM_THREADS"] = "1"

import streamlit as st
import joblib
import numpy as np
import pandas as pd
import shap
import plotly.graph_objects as go
import textwrap

# ---------------- 页面样式 ----------------
CONTAINER_W = 900
st.set_page_config(page_title="10-Year MACE Risk Prediction", layout="centered")
st.markdown(f"""
<style>
.main .block-container {{
  max-width: {CONTAINER_W}px;
  padding-top: 1.2rem;
  padding-bottom: 2rem;
}}
div[data-testid="stPlotlyChart"] {{
  padding: 12px 10px;
  background: #ffffff;
  border-radius: 12px;
  box-shadow: 0 2px 10px rgba(0,0,0,0.06);
}}
.badge {{
  display:inline-block; padding:2px 10px; border-radius:999px;
  font-size:14px; font-weight:600; color:#fff; margin-left:10px; vertical-align:middle;
}}
</style>
""", unsafe_allow_html=True)

# ---------------- 加载模型 ----------------
model = joblib.load("vote排名前6.pkl")  # ← 替换为你的模型文件名

# ---------------- 特征与默认值（与训练顺序一致） ----------------
feature_list = [
    ("Sex",                                 "Sex",                                 "categorical", "Female"),
    ("Long-standing illness or disability", "Long-standing illness or disability", "categorical", "No"),
    ("Age",                                 "Age (years)",                         "numerical",   55.0),
    ("Number of non-cancer illnesses",      "Number of non-cancer illnesses",      "numerical",   1.0),
    ("Number of medications taken",         "Number of medications taken",         "numerical",   2.0),
    ("Systolic Blood Pressure",             "Systolic Blood Pressure (mmHg)",      "numerical",   130.0),
    ("Cholesterol ratio",                   "Cholesterol ratio (Total/HDL)",       "numerical",   4.50),
    ("Plasma GDF15",                        "Plasma GDF15",                        "numerical",   0.00),
    ("Plasma MMP12",                        "Plasma MMP12",                        "numerical",   0.00),
    ("Plasma NTproBNP",                     "Plasma NTproBNP",                     "numerical",   0.00),
    ("Plasma AGER",                         "Plasma AGER",                         "numerical",   0.00),
    ("Plasma PRSS8",                        "Plasma PRSS8",                        "numerical",   0.00),
    ("Plasma PSPN",                         "Plasma PSPN",                         "numerical",   0.00),
    ("Plasma WFDC2",                        "Plasma WFDC2",                        "numerical",   0.00),
    ("Plasma LPA",                          "Plasma LPA",                          "numerical",   0.00),
    ("Plasma CXCL17",                       "Plasma CXCL17",                       "numerical",   0.00),
    ("Plasma GAST",                         "Plasma GAST",                         "numerical",   0.00),
    ("Plasma RGMA",                         "Plasma RGMA",                         "numerical",   0.00),
    ("Plasma EPHA4",                        "Plasma EPHA4",                        "numerical",   0.00),
]
FEATURES = [x[0] for x in feature_list]
TOP_N = 7  # 只展示7个

# ---------------- 风险分层（只徽章着色） ----------------
def classify_risk(p: float):
    """
    固定阈值（示例：10年绝对风险）
    Low <5%, Borderline 5–7.4%, Intermediate 7.5–19.9%, High ≥20%
    """
    if p < 0.05:
        return "Low risk", "#2E7D32"            # green
    elif p < 0.075:
        return "Borderline risk", "#F9A825"     # amber
    elif p < 0.20:
        return "Intermediate risk", "#FB8C00"   # orange
    else:
        return "High risk", "#C62828"           # red

# ---------------- SHAP（以 logit 解释） ----------------
def shap_logit(model, X):
    explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
    sv = explainer.shap_values(X)
    if isinstance(sv, list):  # [class0, class1]
        return sv[1][0]
    return sv[0]

# ---------------- Top-k + Other（Other 固定在最后） ----------------
def build_topk_other(df_sorted, k=7):
    top = df_sorted.iloc[:k].copy()
    rest = df_sorted.iloc[k:]
    if len(rest) > 0:
        other = pd.DataFrame([{
            "feature": f"Other ({len(rest)})",
            "value": 0.0,
            "shap":  rest["shap"].sum(),
            "dpp":   rest["dpp"].sum(),
        }])
        top = pd.concat([top, other], ignore_index=True)
    return top

# ---------------- 绘图（Clinician view） ----------------
def plot_pp_bar(top_df):
    is_other = top_df["feature"].astype(str).str.startswith("Other (")
    main_df  = top_df[~is_other]
    other_df = top_df[is_other]
    final_df = pd.concat([main_df, other_df], ignore_index=True)

    labels = [
        (str(f) if str(f).startswith("Other (") else textwrap.fill(f"{f} = {v:.2f}", width=28))
        for f, v in zip(final_df["feature"], final_df["value"])
    ]
    x_vals = final_df["dpp"].to_numpy()
    colors = np.where(x_vals >= 0, "#E45756", "#4C78A8")  # 红=升高，蓝=降低

    texts, textpos, textcolor = [], [], []
    for x in x_vals:
        texts.append(f"{x:+.2f}")
        if x < 0:
            textpos.append("inside"); textcolor.append("white")
        else:
            if abs(x) >= 1:
                textpos.append("inside"); textcolor.append("white")
            else:
                textpos.append("outside"); textcolor.append("black")

    labels_rev    = labels[::-1]
    x_vals_rev    = x_vals[::-1]
    colors_rev    = colors[::-1]
    texts_rev     = texts[::-1]
    textpos_rev   = textpos[::-1]
    textcolor_rev = textcolor[::-1]

    fig = go.Figure(go.Bar(
        y=labels_rev,
        x=x_vals_rev,
        orientation="h",
        marker_color=colors_rev,
        text=texts_rev,
        texttemplate="%{text}",
        textposition=textpos_rev,
        insidetextanchor="end",
        textfont=dict(color=textcolor_rev, size=14),
        cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>Δ risk: %{x:+.2f}<extra></extra>",
    ))

    fig.update_layout(
        height=max(140, 38 * len(labels) + 60),
        margin=dict(l=240, r=60, t=12, b=12),
        font=dict(family="Times New Roman", size=17),
        yaxis=dict(title="", type="category", tickfont=dict(size=15), automargin=True),
        xaxis=dict(
            title="Contribution to 10-year MACE risk (percentage points)",
            zeroline=True, zerolinewidth=1.2, zerolinecolor="#B0BEC5",
            showgrid=True, gridcolor="#EFEFEF", automargin=True,
        ),
        showlegend=False,
        plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
        uniformtext_minsize=12, uniformtext_mode="hide",
    )
    fig.add_vline(x=0, line_dash="dot", line_color="#B0BEC5", line_width=1)
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})

# ---------------- 标题 ----------------
st.title("10-Year MACE Risk Prediction")

# ---------------- 首次加载：写入默认值 ----------------
for feat_name, label, ftype, default in feature_list:
    key = f"{feat_name}_input"
    if key not in st.session_state:
        st.session_state[key] = default

# ---------------- 输入表单 ----------------
with st.form("mace_form", clear_on_submit=False):
    col1, col2 = st.columns([1, 1], gap="large")

    for i, (feat_name, label, ftype, default) in enumerate(feature_list):
        c = col1 if i % 2 == 0 else col2
        with c:
            key = f"{feat_name}_input"
            if ftype == "categorical":
                if feat_name == "Sex":
                    st.radio(label, ["Female", "Male"], key=key,
                             index=(0 if st.session_state[key] == "Female" else 1))
                else:
                    st.radio(label, ["No", "Yes"], key=key,
                             index=(0 if st.session_state[key] == "No" else 1))
            else:
                st.number_input(label, value=float(st.session_state[key]),
                                step=0.01, format="%.2f", key=key)

    submitted = st.form_submit_button("Predict", type="primary")

# ---------------- 预测与解释（点击按钮后执行） ----------------
if submitted:
    # 1) 取值构造 X
    vals = []
    for feat_name, label, ftype, default in feature_list:
        key = f"{feat_name}_input"
        if ftype == "categorical":
            if feat_name == "Sex":
                v = 0 if st.session_state[key] == "Female" else 1
            else:
                v = 0 if st.session_state[key] == "No" else 1
        else:
            v = float(st.session_state[key])
        vals.append(v)
    X = pd.DataFrame([vals], columns=[x[0] for x in feature_list])

    # 2) 概率
    p1 = float(model.predict_proba(X)[0, 1])

    # ——只给徽章着色，概率文本不着色——
    risk_label, risk_color = classify_risk(p1)
    st.markdown(
        f"""
        <div style='font-family:Times New Roman; font-size:20px;'>
          <b>Predicted probability of MACE in the next 10 years: {p1*100:.2f}%.</b>
          <span class="badge" style="background:{risk_color};">{risk_label}</span>
        </div>
        """,
        unsafe_allow_html=True
    )

    # 3) Δrisk（百分点）近似：Δp ≈ p(1-p) * shap(logit) * 100
    shap_vals = shap_logit(model, X)
    feat_vals  = X.iloc[0].to_numpy()
    dpp = p1 * (1 - p1) * shap_vals * 100.0

    # 4) 按 |Δrisk| 降序（稳定排序）
    order = np.argsort(-np.abs(dpp), kind="mergesort")
    df_sorted = pd.DataFrame({
        "feature": X.columns.to_numpy()[order],
        "value":   feat_vals[order],
        "shap":    shap_vals[order],
        "dpp":     dpp[order],
    })

    # 5) Top-7 + Other（Other 在最后）
    top_df = build_topk_other(df_sorted, k=TOP_N)

    # 6) 绘图
    plot_pp_bar(top_df)

    # 7) 明细表（Rank 从 1 开始；列名带全称单位）
    with st.expander("Show full contributions"):
        table = df_sorted[["feature", "value", "dpp"]].copy()
        table.columns = ["Feature", "Value", "Δ risk (percentage points)"]
        table.insert(0, "Rank", np.arange(1, len(table) + 1))
        st.dataframe(table, use_container_width=True, hide_index=True)