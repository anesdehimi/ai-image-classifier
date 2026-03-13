from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2
import streamlit as st

@st.cache_resource
def load_model():
    model = MobileNetV2(weights="imagenet")
    return model