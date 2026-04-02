import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Smart Data Analyzer", page_icon="📊")

st.title("📊 Smart Data Analyzer")

# Upload dataset
file = st.file_uploader("Upload your dataset (CSV)", type=["csv"])

if file:
    df = pd.read_csv(file)

    st.subheader("📌 Dataset Preview")
    st.dataframe(df)

    # ----------------------------
    # 1. Statistical Summary
    # ----------------------------
    st.subheader("📈 Statistical Summary")
    st.write(df.describe())

    # ----------------------------
    # 2. Probability Insights
    # ----------------------------
    st.subheader("🎯 Probability Insights")

    column = st.selectbox("Select Column", df.select_dtypes(include=np.number).columns)

    if column:
        min_val = float(df[column].min())
        max_val = float(df[column].max())

        range_val = st.slider("Select Range", min_val, max_val, (min_val, max_val))

        prob = ((df[column] >= range_val[0]) & (df[column] <= range_val[1])).mean()

        st.write(f"Probability of values in range: {prob:.2f}")

    # ----------------------------
    # 3. Dot Product Similarity
    # ----------------------------
    st.subheader("🔗 Row Similarity (Dot Product)")

    row1 = st.number_input("Select Row 1", 0, len(df)-1, 0)
    row2 = st.number_input("Select Row 2", 0, len(df)-1, 1)

    numeric_df = df.select_dtypes(include=np.number)

    if len(numeric_df.columns) > 0:
        vec1 = numeric_df.iloc[row1]
        vec2 = numeric_df.iloc[row2]

        dot_product = np.dot(vec1, vec2)

        st.write(f"Dot Product: {dot_product}")

    # ----------------------------
    # 4. Visualization
    # ----------------------------
    st.subheader("📊 Visualization")

    col = st.selectbox("Choose column for histogram", df.select_dtypes(include=np.number).columns)

    fig, ax = plt.subplots()
    sns.histplot(df[col], kde=True, ax=ax)
    st.pyplot(fig)

    # ----------------------------
    # 5. Insight Generation
    # ----------------------------
    st.subheader("💡 Insights")

    st.write(f"""
    - Dataset has {df.shape[0]} rows and {df.shape[1]} columns  
    - Mean of {col}: {df[col].mean():.2f}  
    - Maximum value: {df[col].max()}  
    - Minimum value: {df[col].min()}  
    """)

else:
    st.info("Please upload a CSV file to continue.")