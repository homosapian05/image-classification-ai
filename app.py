import streamlit as st
import numpy as np
from PIL import Image, ImageOps
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions,
)

st.set_page_config(
    page_title="Everyday Object Classifier | AI 843",
    page_icon="🔎",
    layout="centered",
)

# A pre-trained MobileNetV2 model is downloaded and cached on first use.
@st.cache_resource(show_spinner="Loading the AI model for the first time…")
def load_model():
    return MobileNetV2(weights="imagenet", include_top=True)

def prepare_image(image: Image.Image) -> np.ndarray:
    """Convert an uploaded image into the input format expected by MobileNetV2."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = image.resize((224, 224))
    array = np.asarray(image, dtype=np.float32)
    array = np.expand_dims(array, axis=0)
    return preprocess_input(array)

st.title("🔎 Image Classification Using Artificial Intelligence")
st.caption("Class XII · CBSE Artificial Intelligence (843) · Academic Session 2026–27")

st.write(
    "Upload a photograph of an everyday object. The application uses a "
    "pre-trained MobileNetV2 deep-learning model to suggest likely ImageNet categories."
)

with st.expander("How does this application work?"):
    st.markdown(
        """
        1. **Input:** The user uploads an image.
        2. **Pre-processing:** Python resizes the image and prepares its pixel values.
        3. **Classification:** MobileNetV2 analyses the image and calculates scores for its learned categories.
        4. **Output:** The application displays the five highest-scoring category labels.

        **AI domain:** Computer Vision  
        **AI task:** Image Classification  
        **Programming language:** Python  
        **Interface:** Streamlit
        """
    )

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png", "webp"],
    help="For best results, use a clear image with one main object.",
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file)
        image = ImageOps.exif_transpose(image).convert("RGB")
        st.image(image, caption="Uploaded image", use_container_width=True)

        if st.button("Classify image", type="primary", use_container_width=True):
            with st.spinner("Analysing the image…"):
                model = load_model()
                batch = prepare_image(image)
                predictions = model.predict(batch, verbose=0)
                top_predictions = decode_predictions(predictions, top=5)[0]

            st.subheader("Prediction results")
            best_label, best_score = top_predictions[0][1], float(top_predictions[0][2])
            st.metric("Top predicted category", best_label.replace("_", " ").title(),
                      f"{best_score * 100:.1f}% model score")

            st.write("**Top five model predictions**")
            for _, label, score in top_predictions:
                readable_label = label.replace("_", " ").title()
                st.write(f"**{readable_label}** — {score * 100:.1f}%")
                st.progress(float(score))

            st.info(
                "These scores indicate how the model ranks its learned categories; "
                "they are not a guarantee that a prediction is correct."
            )
            st.caption(
                "Model: MobileNetV2 pre-trained on ImageNet. "
                "This project uses an existing model; it does not train a new model "
                "on a student-created dataset."
            )

    except Exception as error:
        st.error(
            "The image could not be processed. Please try a different JPG, PNG or WEBP image."
        )
        st.caption(f"Technical information: {type(error).__name__}")

st.divider()
st.subheader("About the project")
st.write(
    "Image classification is a Computer Vision task in which an AI model assigns "
    "one or more category labels to an image. This demonstration shows how a "
    "pre-trained neural network can be used in a Python application."
)

st.warning(
    "**Limitations:** MobileNetV2 was trained on ImageNet, which contains a fixed "
    "set of categories. It may not recognise every everyday object, may return a "
    "similar-looking category, and may perform poorly on blurry, crowded or unusual "
    "images. It is not a custom model trained specifically for this school project."
)

st.caption(
    "Educational demonstration. Test the application with several images and record "
    "the actual outputs before writing your project observations."
)
