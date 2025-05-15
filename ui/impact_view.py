import pandas as pd
import streamlit as st
from ml.predict import predict, tenure_bucketize

def render(tokenizer, model, df):
    st.header("🎛 Tenure Impact Explorer")

    idx = st.slider("Pick a row", 0, len(df)-1, 0)
    text = df.iloc[idx]["review_text"]

    # get counterfactual predictions
    buckets = [0,1,2]
    probs   = predict(tokenizer, model, [text]*3, buckets)
    st.write("**Review:**", text)
    st.write("**Model probabilities:**")
    st.bar_chart(pd.DataFrame({"bucket": ["<90","90-365",">1y"], "positive_prob": probs}).set_index("bucket"))
