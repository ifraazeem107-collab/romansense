import streamlit as st
import joblib
from pathlib import Path


@st.cache_resource
def load_model():
    """
    Load the trained RomanSense sentiment analysis model.
    """
    model_path = (
        Path(__file__).resolve().parent.parent
        / "romansense_model.joblib"
    )

    return joblib.load(model_path)