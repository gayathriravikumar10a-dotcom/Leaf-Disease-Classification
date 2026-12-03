import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "mobilenetv2_best.keras"
CLASS_NAMES_PATH = BASE_DIR / "data" / "processed" / "class_names.json"

# --------------------------------------------------
# STREAMLIT PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Leaf Disease Detection",
    page_icon="🌿",
    layout="wide"
)

st.title("🌿 Leaf Disease Detection System")
st.write(
    "Upload a plant leaf image to identify its likely disease "
    "using a trained MobileNetV2 deep learning model."
)

st.info(
    "This application provides image-based predictions for "
    "the 38 classes in the PlantVillage dataset."
)

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    return tf.keras.models.load_model(MODEL_PATH)


# --------------------------------------------------
# LOAD CLASS NAMES
# --------------------------------------------------

@st.cache_data
def load_class_names():
    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(
            f"Class names file not found: {CLASS_NAMES_PATH}"
        )

    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict):
        names = data.get("class_names", list(data.keys()))
    else:
        names = data

    return names


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize((224, 224))

    image_array = np.asarray(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    return image_array


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

def predict_disease(model, image, class_names):
    processed_image = preprocess_image(image)

    predictions = model.predict(processed_image, verbose=0)[0]

    if len(predictions) != len(class_names):
        raise ValueError(
            "Number of model outputs does not match class names."
        )

    top_indices = np.argsort(predictions)[::-1][:3]

    results = []

    for index in top_indices:
        results.append({
            "class_name": class_names[index],
            "confidence": float(predictions[index])
        })

    return results


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

try:
    model = load_model()
    class_names = load_class_names()

    if len(class_names) != model.output_shape[-1]:
        raise ValueError(
            "The number of class names does not match model outputs."
        )

    st.success("MobileNetV2 model loaded successfully!")

except Exception as error:
    st.error(f"Application initialization failed: {error}")
    st.stop()


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

st.subheader("Upload a Leaf Image")

uploaded_file = st.file_uploader(
    "Choose a leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file)

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                image,
                caption="Uploaded Leaf Image",
                use_container_width=True
            )

        with col2:
            st.subheader("Image Information")
            st.write(f"**File name:** {uploaded_file.name}")
            st.write(f"**Image dimensions:** {image.size[0]} × {image.size[1]}")
            st.write(f"**Image format:** {image.format}")

        if st.button("🔍 Detect Leaf Disease", type="primary"):

            with st.spinner("Analyzing leaf image..."):

                results = predict_disease(
                    model,
                    image,
                    class_names
                )

            best_result = results[0]
            predicted_class = best_result["class_name"]
            confidence = best_result["confidence"] * 100

            readable_name = predicted_class.replace("___", " - ").replace("_", " ")

            st.divider()
            st.header("Prediction Results")

            st.metric(
                label="Prediction Confidence",
                value=f"{confidence:.2f}%"
            )

            st.subheader("Predicted Class")
            st.write(f"### {readable_name}")

            if "healthy" in predicted_class.lower():
                st.success("The model predicts a healthy leaf.")
            else:
                st.warning(
                    "The model predicts a leaf disease category."
                )

            st.subheader("Top 3 Predictions")

            for rank, result in enumerate(results, start=1):

                name = (
                    result["class_name"]
                    .replace("___", " - ")
                    .replace("_", " ")
                )

                score = result["confidence"] * 100

                st.write(f"**{rank}. {name} — {score:.2f}%**")
                st.progress(float(result["confidence"]))

            st.caption(
                "Note: Predictions are based on the PlantVillage "
                "dataset classes. They are not a substitute for "
                "professional agricultural diagnosis. Results may "
                "be less reliable for field images or unfamiliar conditions."
            )

    except Exception as error:
        st.error(f"Could not process this image: {error}")

else:
    st.info("Upload a leaf image to begin disease detection.")

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()
st.caption(
    "Leaf Disease Classification | Custom CNN vs MobileNetV2 | "
    "Deep Learning Project"
)
