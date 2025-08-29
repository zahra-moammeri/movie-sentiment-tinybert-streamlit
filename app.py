import streamlit as st
import torch

from transformers import pipeline

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
 
classifier = pipeline("text-classification",
                      model="tinybert-sentiment-analysis",
                      device=device)

st.title("Machine Learning Model Deployment on Streamlit")

text = st.text_area("Enter Your Review")
predict = st.button("predict")

if predict:
    with st.spinner("Predicting..."):
        output = classifier(text)
        st.write(output[0].get("label"))