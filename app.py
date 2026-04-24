import streamlit as st
import pandas as pd
import joblib
import os

# Load the model
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
model_path = os.path.join(PROJECT_ROOT, "models", "shopee_model.pkl")
reports_dir = os.path.join(PROJECT_ROOT, "reports")

st.set_page_config(page_title="Shopee Product Potential Predictor", page_icon="🛍️", layout="wide")

st.title("🛍️ Shopee Product Potential Classification")
st.markdown("""
This application predicts whether a Shopee product has **High Potential** or **Low Potential** based on its listing data.
Inspired by the research paper: *"Evaluating Classification Models for Predicting Product Success in Indonesian E-Commerce"*.
""")

if not os.path.exists(model_path):
    st.error("Model file not found. Please run 'train_model.py' first.")
else:
    pipeline = joblib.load(model_path)

    # Sidebar for inputs
    st.sidebar.header("Product Input Details")
    
    title = st.sidebar.text_input("Product Name (Title)", "Áo thun nam phong cách Hàn Quốc")
    price = st.sidebar.number_input("Price (Min Price in TWD/Raw)", value=500.0, step=10.0)
    rating = st.sidebar.slider("Average Rating", 0.0, 5.0, 4.5)
    rating_count = st.sidebar.number_input("Rating Count", value=100, step=1)
    comment_count = st.sidebar.number_input("Comment Count", value=80, step=1)
    shop_followers = st.sidebar.number_input("Shop Followers", value=5000, step=100)

    # Calculate derived features
    sold = rating_count + comment_count
    rating_score = rating * comment_count
    sales_velocity = sold / 30

    # Prepare data for prediction
    input_data = pd.DataFrame({
        'title': [title],
        'priceMin': [price],
        'ratingAvg': [rating],
        'ratingCount': [rating_count],
        'commentCount': [comment_count],
        'shopFollowerCount': [shop_followers],
        'rating_score': [rating_score],
        'sales_velocity': [sales_velocity]
    })

    # Main area
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Current Input Summary")
        st.write(input_data.iloc[0])
        
        if st.button("Predict Potential"):
            prediction = pipeline.predict(input_data)[0]
            proba = pipeline.predict_proba(input_data)[0][1]
            
            st.write("---")
            if prediction == 1:
                st.success("🎯 **High Potential Product**")
                st.write(f"Confidence Score: {proba:.2%}")
            else:
                st.warning("📉 **Low Potential Product**")
                st.write(f"Confidence Score: {(1-proba):.2%}")

    with col2:
        st.subheader("Model Insights")
        feature_importance_path = os.path.join(reports_dir, "feature_importance.png")
        if os.path.exists(feature_importance_path):
            st.image(feature_importance_path, caption="Top Important Features according to the model")
        else:
            st.info("Feature importance visualization not found.")
            
        confusion_matrix_path = os.path.join(reports_dir, "confusion_matrix.png")
        if os.path.exists(confusion_matrix_path):
            st.image(confusion_matrix_path, caption="Model Performance Matrix")

    st.write("---")
    st.markdown("""
    ### 📝 Business Insights
    - **Sales Velocity & Rating Count**: These are major drivers. Products with existing traction are highly likely to remain successful.
    - **Shop Followers**: A strong shop presence significantly boosts the potential of individual listings.
    - **Title Optimization**: Keywords in the title play a role in searchability and initial engagement.
    """)
