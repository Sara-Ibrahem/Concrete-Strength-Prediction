from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

FEATURES = {
    "Cement": ("Cement (kg/m³)", 300.0),
    "Slag": ("Blast furnace slag (kg/m³)", 0.0),
    "Fly_Ash": ("Fly ash (kg/m³)", 0.0),
    "Water": ("Water (kg/m³)", 180.0),
    "Superplasticizer": ("Superplasticizer (kg/m³)", 5.0),
    "Coarse_Aggregate": ("Coarse aggregate (kg/m³)", 1000.0),
    "Fine_Aggregate": ("Fine aggregate (kg/m³)", 750.0),
}


@st.cache_resource
def load_model(name):
    filename = name.lower().replace(" ", "_") + ".joblib"
    return joblib.load(ROOT / "models" / filename)


st.set_page_config(page_title="Concrete Strength Predictor", layout="wide")
st.title("Concrete Strength Predictor")

try:
    metrics = pd.read_csv(RESULTS / "metrics.csv").set_index("Model")
    overfitting = pd.read_csv(RESULTS / "overfitting.csv").set_index("Model")
except FileNotFoundError:
    st.error("Run Concrete_Strength_Prediction.ipynb to generate the model and evaluation files.")
    st.stop()

prediction_tab, performance_tab = st.tabs(["Prediction", "Model Performance"])
with prediction_tab:
    default = metrics["CV mean R2"].idxmax()
    model_names = metrics.index.tolist()
    with st.form("concrete_mix"):
        selected = st.selectbox("Model", model_names, index=model_names.index(default))
        columns = st.columns(2)
        values = {}
        for index, (feature, (label, initial)) in enumerate(FEATURES.items()):
            values[feature] = columns[index % 2].number_input(
                label, min_value=0.0, value=initial, step=1.0
            )
        values["Age"] = columns[1].number_input("Age (days)", min_value=1, value=28, step=1)
        submitted = st.form_submit_button("Predict strength")

    if submitted:
        try:
            model = load_model(selected)
        except FileNotFoundError:
            st.error("Run the Saving the Models section of the notebook to regenerate this model.")
        else:
            inputs = pd.DataFrame([values], columns=model.feature_names_in_)
            strength = model.predict(inputs)[0]
            st.metric("Predicted compressive strength", f"{strength:.2f} MPa")

with performance_tab:
    st.subheader("Test and cross-validation results")
    st.dataframe(metrics.round(4))
    st.subheader("Training and test performance")
    st.dataframe(overfitting.round(4))
    st.image(str(RESULTS / "actual_vs_predicted.png"), caption="Actual vs. predicted strength")
    st.image(str(RESULTS / "residual_plot.png"), caption="Residuals on the test set")
    st.image(str(RESULTS / "feature_importance.png"), caption="Random Forest feature importance")
