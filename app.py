import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps
import matplotlib.pyplot as plt

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="AI Handwritten Digit Classifier",
    page_icon="AI",
    layout="centered"
)

# --------------------------------------------------
# Load Trained Model
# --------------------------------------------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("mnist_cnn.keras")

model = load_model()

# --------------------------------------------------
# Header
# --------------------------------------------------

st.title("AI Handwritten Digit Classifier")
st.write(
    "Upload an image of a handwritten digit and let a CNN model "
    "predict the digit using artificial intelligence."
)

st.divider()

# --------------------------------------------------
# Image Upload
# --------------------------------------------------

st.subheader("Upload Your Digit")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    # --------------------------------------------------
    # Display Original Image
    # --------------------------------------------------

    image = Image.open(uploaded_file)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, width=220)

    # --------------------------------------------------
    # Image Preprocessing
    # --------------------------------------------------

    processed_image = ImageOps.grayscale(image)
    processed_image = processed_image.resize((28, 28))

    image_array = np.array(processed_image).astype("float32")

    # Invert image if background is white
    if np.mean(image_array) > 127:
        image_array = 255 - image_array

    # Normalize
    image_array = image_array / 255.0

    # Add CNN dimensions
    image_array = image_array.reshape(1, 28, 28, 1)

    with col2:
        st.subheader("Processed Image")
        st.image(
            image_array[0, :, :, 0],
            width=220,
            clamp=True
        )

    st.divider()

    # --------------------------------------------------
    # Prediction
    # --------------------------------------------------

    prediction = model.predict(
        image_array,
        verbose=0
    )

    predicted_digit = int(np.argmax(prediction))
    confidence = float(np.max(prediction) * 100)

    # --------------------------------------------------
    # Prediction Result
    # --------------------------------------------------

    st.subheader("Prediction Result")

    st.success(
        f"Predicted Digit: {predicted_digit}"
    )

    st.info(
        f"Confidence: {confidence:.2f}%"
    )

    # --------------------------------------------------
    # Probability Chart
    # --------------------------------------------------

    st.subheader("Prediction Probabilities")

    probabilities = prediction[0] * 100

    fig, ax = plt.subplots()

    digits = list(range(10))

    ax.bar(
        digits,
        probabilities
    )

    ax.set_xlabel("Digit")
    ax.set_ylabel("Probability (%)")
    ax.set_title("Model Prediction Probabilities")

    ax.set_xticks(digits)

    st.pyplot(fig)

    # --------------------------------------------------
    # Probability Details
    # --------------------------------------------------

    st.subheader("Detailed Probabilities")

    for digit, probability in enumerate(probabilities):

        st.write(
            f"Digit {digit}: {probability:.2f}%"
        )

        st.progress(
            float(probability / 100)
        )

# --------------------------------------------------
# About Section
# --------------------------------------------------

st.divider()

st.subheader("About This Project")

st.write(
    """
    This application uses a Convolutional Neural Network (CNN)
    trained on the MNIST handwritten digit dataset.

    The model processes an uploaded image, converts it into a
    28 × 28 grayscale image, normalizes the pixels, and predicts
    which digit from 0 to 9 is present.
    """
)

st.caption(
    "AI Internship Task 1 • Handwritten Digit Classification"
)