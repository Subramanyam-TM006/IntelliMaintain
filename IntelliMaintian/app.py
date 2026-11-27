# app.py
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / 'models'

st.set_page_config(page_title="IntelliMaintain", page_icon="🔧", layout="wide")
st.title("🔧 IntelliMaintain: Machine Failure Prediction")

# ---------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_DIR / 'best_model.joblib')

@st.cache_data
def load_data():
    return pd.read_csv(BASE_DIR / 'dataset' / 'ai4i2020.csv')

@st.cache_data
def load_comparison():
    return pd.read_csv(MODEL_DIR / 'model_comparison.csv')

model = load_model()
data = load_data()
comparison = load_comparison()

def build_row(mtype, air, proc, rpm, torque, wear):
    row = pd.DataFrame([{
        'Type': mtype, 'air_temp': air, 'process_temp': proc,
        'rpm': rpm, 'torque': torque, 'tool_wear': wear,
    }])
    row['temp_diff'] = row['process_temp'] - row['air_temp']
    row['power'] = row['torque'] * row['rpm'] * 2 * 3.14159 / 60
    return row[['Type', 'air_temp', 'process_temp', 'rpm', 'torque',
                'tool_wear', 'temp_diff', 'power']]

tab1, tab2, tab3, tab4 = st.tabs(
    ["🔮 Predict", "📊 Data Overview", "🏆 Model Comparison", "🧠 Feature Importance"])

# ---------------------------------------------------------------
# Tab 1: live prediction
# ---------------------------------------------------------------
with tab1:
    st.sidebar.header("Machine inputs")
    mtype = st.sidebar.selectbox("Product type", ['L', 'M', 'H'])
    air = st.sidebar.slider("Air temperature [K]", 295.0, 305.0, 300.0, 0.1)
    proc = st.sidebar.slider("Process temperature [K]", 305.0, 314.0, 310.0, 0.1)
    rpm = st.sidebar.slider("Rotational speed [rpm]", 1100, 2900, 1500)
    torque = st.sidebar.slider("Torque [Nm]", 3.0, 80.0, 40.0, 0.1)
    wear = st.sidebar.slider("Tool wear [min]", 0, 260, 100)
    threshold = st.sidebar.slider("Alert threshold", 0.05, 0.95, 0.50, 0.05)

    row = build_row(mtype, air, proc, rpm, torque, wear)
    prob = float(model.predict_proba(row)[0, 1])

    c1, c2 = st.columns([1, 1])
    with c1:
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=prob * 100,
            number={'suffix': '%'}, title={'text': "Failure probability"},
            gauge={'axis': {'range': [0, 100]},
                   'bar': {'color': "#1f77b4"},
                   'steps': [{'range': [0, 20], 'color': "#d4edda"},
                             {'range': [20, 50], 'color': "#fff3cd"},
                             {'range': [50, 100], 'color': "#f8d7da"}],
                   'threshold': {'line': {'color': "red", 'width': 4},
                                 'value': threshold * 100}}))
        fig.update_layout(height=320, margin=dict(t=60, b=10))
        st.plotly_chart(fig, width='stretch')
    with c2:
        st.subheader("Result")
        if prob >= threshold:
            st.error("⚠️ HIGH RISK: schedule maintenance")
        elif prob >= threshold / 2:
            st.warning("🟡 Moderate risk: monitor closely")
        else:
            st.success("✅ Low risk: normal operation")
        st.metric("Temperature difference [K]", f"{proc - air:.1f}")
        st.metric("Mechanical power [W]", f"{torque * rpm * 2 * 3.14159 / 60:,.0f}")
    with st.expander("Model input row"):
        st.dataframe(row)

# ---------------------------------------------------------------
# Tab 2: data overview
# ---------------------------------------------------------------
with tab2:
    k1, k2, k3 = st.columns(3)
    k1.metric("Machines", f"{len(data):,}")
    k2.metric("Failures", int(data['Machine failure'].sum()))
    k3.metric("Failure rate", f"{data['Machine failure'].mean():.1%}")

    counts = (data['Machine failure']
              .map({0: 'No failure', 1: 'Failure'}).value_counts().reset_index())
    counts.columns = ['Status', 'Machines']
    st.plotly_chart(px.bar(counts, x='Status', y='Machines', color='Status',
                           title="Failure distribution"), use_container_width=True)

    feat = st.selectbox("Compare a feature by failure status",
                        ['Air temperature [K]', 'Process temperature [K]',
                         'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]'])
    plot_df = data.assign(Status=data['Machine failure'].map({0: 'No failure', 1: 'Failure'}))
    st.plotly_chart(px.box(plot_df, x='Status', y=feat, color='Status'),
                    use_container_width=True)

    modes = data[['TWF', 'HDF', 'PWF', 'OSF', 'RNF']].sum().reset_index()
    modes.columns = ['Failure mode', 'Count']
    st.plotly_chart(px.bar(modes, x='Failure mode', y='Count',
                           title="Failure modes"), use_container_width=True)
    st.dataframe(data.describe())

# ---------------------------------------------------------------
# Tab 3: model comparison
# ---------------------------------------------------------------
with tab3:
    st.dataframe(comparison, use_container_width=True)
    long = comparison.melt(id_vars='Model', var_name='Metric', value_name='Score')
    st.plotly_chart(px.bar(long, x='Model', y='Score', color='Metric',
                           barmode='group'), use_container_width=True)
    st.caption("Accuracy is misleading here (about 96.6% by always predicting no failure). "
               "Focus on Recall, F1 and PR-AUC.")
    for img in ['confusion_matrices.png', 'roc_curves.png']:
        if (MODEL_DIR / img).exists():
            st.image(str(MODEL_DIR / img))

# ---------------------------------------------------------------
# Tab 4: feature importance
# ---------------------------------------------------------------
with tab4:
    clf = model.named_steps['clf']
    names = model.named_steps['prep'].get_feature_names_out()
    names = [n.split('__')[-1] for n in names]
    if hasattr(clf, 'feature_importances_'):
        vals = clf.feature_importances_
    elif hasattr(clf, 'coef_'):
        vals = np.abs(clf.coef_[0])
    else:
        vals = None
    if vals is not None:
        imp = pd.DataFrame({'Feature': names, 'Importance': vals}).sort_values('Importance')
        st.plotly_chart(px.bar(imp, x='Importance', y='Feature', orientation='h',
                               title="What drives failure predictions"),
                        use_container_width=True)
    else:
        st.info("This model type doesn't expose feature importances.")