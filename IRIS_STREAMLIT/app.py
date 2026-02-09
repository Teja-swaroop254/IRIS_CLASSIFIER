import streamlit as st
import pandas as pd
import pickle

# ---------------------------
# Page Config
# ---------------------------
st.set_page_config(
    page_title="Iris Classifier",
    page_icon="🌸",
    layout="centered"
)

# 🌸 Image Background Styling
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background-image: url("https://images.unsplash.com/photo-1501004318641-b39e6451bec6");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}

/* Readable white content panel */
.block-container {
    background-color: rgba(255,255,255,0.85);
    padding: 25px;
    border-radius: 15px;
}
</style>
""", unsafe_allow_html=True)

st.title("🌸 Iris Flower Predictor")
st.markdown("### Enter Measurements")

# ---------------------------
# Load Model
# ---------------------------
@st.cache_resource
def load_model():
    with open("IRIS_model.pkl", "rb") as f:
        ts, model = pickle.load(f)
    return ts, model

ts, model = load_model()

# ---------------------------
# Inputs
# ---------------------------
sepal_length = st.number_input(
    "Sepal Length (cm)",
    min_value=4.0, max_value=8.0,
    value=5.4, step=0.1
)

sepal_width = st.number_input(
    "Sepal Width (cm)",
    min_value=2.0, max_value=4.5,
    value=3.4, step=0.1
)

petal_length = st.number_input(
    "Petal Length (cm)",
    min_value=1.0, max_value=7.0,
    value=1.3, step=0.1
)

petal_width = st.number_input(
    "Petal Width (cm)",
    min_value=0.1, max_value=2.5,
    value=0.2, step=0.1
)

# ---------------------------
# Prediction
# ---------------------------
if st.button("Predict Species", use_container_width=True):

    input_df = pd.DataFrame([{
        "SepalLengthCm": sepal_length,
        "SepalWidthCm": sepal_width,
        "PetalLengthCm": petal_length,
        "PetalWidthCm": petal_width
    }])

    transformed = ts.transform(input_df)
    prediction = model.predict(transformed)[0]

    st.success(f"Prediction: {prediction}")

    image_map = {
        "Iris-setosa": "Setosa.png",
        "Iris-versicolor": "Vesicolor.png",
        "Iris-virginica": "Verginika.png"
    }

    # ⭐ Normal Image Display
    if prediction in image_map:
        st.image(image_map[prediction], caption=prediction)
