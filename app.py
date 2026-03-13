import streamlit as st
from PIL import Image
from model import load_model
from utils import classify_image

st.set_page_config(
    page_title="AI Vision App",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 AI Vision Classifier")

st.write(
"""
Upload an image and the AI will identify what it sees.
Powered by **MobileNetV2** trained on **ImageNet**.
"""
)

model = load_model()

option = st.radio(
    "Choose input method",
    ["Upload Image", "Use Webcam"]
)

image = None

if option == "Upload Image":
    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:
        image = Image.open(uploaded_file)

if option == "Use Webcam":
    camera_image = st.camera_input("Take a picture")

    if camera_image:
        image = Image.open(camera_image)

if image:
    st.image(image, caption="Input Image", use_container_width=True)

    if st.button("Classify Image"):

        with st.spinner("Analyzing image..."):
            predictions = classify_image(model, image)

        st.subheader("Predictions")

        for _, label, score in predictions:

            col1, col2 = st.columns([3,1])

            with col1:
                st.progress(float(score))

            with col2:
                st.write(f"{label} {score:.2%}")