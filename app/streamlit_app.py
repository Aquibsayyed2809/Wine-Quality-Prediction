from pathlib import Path
import importlib

try:
    st = importlib.import_module("streamlit")
except ModuleNotFoundError:
    raise SystemExit("The streamlit package is required to run this app. Install it with: pip install streamlit. The script cannot proceed without it.")

try:
    pd = importlib.import_module("pandas")
except ModuleNotFoundError:
    pd = None

try:
    joblib = importlib.import_module("joblib")
except ModuleNotFoundError:
    joblib = None

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "wine_quality_model.joblib"

FEATURES = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]

def quality_category(score: int) -> str:
    if score <= 4:
        return "Poor"
    if score == 5:
        return "Average"
    if score == 6:
        return "Good"
    return "Excellent"

st.set_page_config(page_title="Wine Quality Prediction", page_icon="🍷", layout="centered")
st.title("🍷 Wine Quality Prediction System")
st.write("Enter the chemical properties of a wine sample to estimate its quality score.")

if joblib is None:
    st.error("The joblib package is required to load the trained model. Install it with: pip install joblib")
    st.stop()

if pd is None:
    st.error("The pandas package is required to prepare model input. Install it with: pip install pandas")
    st.stop()

if not MODEL_PATH.exists():
    st.error("Trained model not found. First run all cells in notebooks/wine_analysis.ipynb. The notebook saves the model in the models folder.")
    st.stop()

model = joblib.load(MODEL_PATH)

defaults = {
    "fixed acidity": 7.4,
    "volatile acidity": 0.70,
    "citric acid": 0.00,
    "residual sugar": 1.9,
    "chlorides": 0.076,
    "free sulfur dioxide": 11.0,
    "total sulfur dioxide": 34.0,
    "density": 0.9978,
    "pH": 3.51,
    "sulphates": 0.56,
    "alcohol": 9.4,
}

with st.form("wine_inputs"):
    values = {}
    left, right = st.columns(2)
    for i, feature in enumerate(FEATURES):
        column = left if i % 2 == 0 else right
        with column:
            values[feature] = st.number_input(
                feature.title(),
                value=float(defaults[feature]),
                format="%.4f",
            )
    submitted = st.form_submit_button("Predict quality", use_container_width=True)

if submitted:
    sample = pd.DataFrame([values], columns=FEATURES)
    prediction = int(model.predict(sample)[0])
    st.subheader("Prediction result")
    st.metric("Predicted wine quality", prediction)
    st.success(f"Quality category: {quality_category(prediction)}")

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(sample)[0]
        confidence = float(probabilities.max()) * 100
        st.metric("Prediction confidence", f"{confidence:.1f}%")
        st.caption("Confidence is the model's estimated probability for its selected class, not a guarantee.")
