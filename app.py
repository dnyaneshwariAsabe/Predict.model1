import streamlit as st
import pandas as pd
import joblib
import time

# --- Page Configuration ---
st.set_page_config(
    page_title="Purchase Predictor",
    page_icon="🛍️",
    layout="centered"
)

# --- Custom Styling ---
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stButton>button {
        width: 100%;
        border-radius: 20px;
        height: 3em;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #45a049;
        transform: scale(1.02);
    }
    </style>
    """, unsafe_allow_html=True)

# --- Load Model ---
@st.cache_resource
def load_model():
    try:
        # Loading the KNeighborsClassifier 
        model = joblib.load("model (1).pkl")
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

model = load_model()

# --- Header Section ---
st.title("🎯 Customer Purchase Predictor")
st.write("Determine if a customer is likely to purchase your product based on their profile.")
st.divider()

# --- Input Section ---
with st.sidebar:
    st.header("👤 Customer Profile")
    st.info("Adjust the sliders to match the customer's data.")
    
    # Mapping inputs to the model's feature names 
    gender = st.selectbox("Gender", options=["Male", "Female"])
    age = st.slider("Age", min_value=18, max_value=100, value=30)
    salary = st.number_input("Estimated Annual Salary ($)", min_value=10000, max_value=200000, value=50000, step=1000)

# Convert Gender to numeric if your model expects it (usually Male=1, Female=0 or vice versa)
# Note: Check if your training data used Label Encoding or One-Hot Encoding. 
gender_numeric = 1 if gender == "Male" else 0

# Prepare data for prediction
input_data = pd.DataFrame([[gender_numeric, age, salary]], 
                          columns=['Gender', 'Age', 'EstimatedSalary'])

# --- Prediction Logic ---
if st.button("Analyze Purchase Probability"):
    if model:
        with st.spinner("🧠 AI is analyzing the data..."):
            time.sleep(1.5)  # Added for animated effect
            
            prediction = model.predict(input_data)
            probability = model.predict_proba(input_data)

            st.balloons()
            
            # Display Results
            st.subheader("Results")
            col1, col2 = st.columns(2)
            
            with col1:
                if prediction[0] == 1:
                    st.success("### Likely to Buy!")
                    st.write("This customer shows high intent.")
                else:
                    st.warning("### Unlikely to Buy")
                    st.write("This customer is currently browsing.")
            
            with col2:
                # Assuming class 1 is "Purchased"
                prob_percent = probability[0][1] * 100
                st.metric(label="Purchase Confidence", value=f"{prob_percent:.1f}%")
                st.progress(prob_percent / 100)
    else:
        st.error("Model file not found. Please ensure 'model (1).pkl' is in the directory.")

# --- Footer ---
st.markdown("---")
st.caption("Powered by Scikit-Learn KNeighborsClassifier (v1.6.1)")
