import sys
from pathlib import Path
import streamlit as st
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"src"))
from predict import predict_customer

st.set_page_config(page_title="Customer Churn Predictor",page_icon="📉",layout="centered")
st.title("📉 Customer Churn Prediction")
st.write("Demo machine-learning app: estimate churn probability from a sample customer profile.")
st.warning("Educational demo trained on synthetic data. Not validated for real customer decisions.")

with st.form("customer_form"):
    st.subheader("Customer profile")
    tenure=st.slider("Tenure (months)",0,72,8)
    monthly=st.number_input("Monthly charges",min_value=0.0,max_value=300.0,value=75.0,step=1.0)
    total=st.number_input("Total charges",min_value=0.0,max_value=25000.0,value=float(tenure*monthly),step=50.0)
    contract=st.selectbox("Contract",["Month-to-month","One year","Two year"])
    internet=st.selectbox("Internet service",["DSL","Fiber optic","No"])
    payment=st.selectbox("Payment method",["Electronic check","Credit card","Bank transfer","Mailed check"])
    support=st.slider("Recent support calls",0,8,2)
    streaming=st.selectbox("Streaming service",["Yes","No"])
    paperless=st.selectbox("Paperless billing",["Yes","No"])
    submit=st.form_submit_button("Predict churn risk",type="primary")
if submit:
    try:
        result=predict_customer(tenure,monthly,total,contract,internet,payment,support,streaming,paperless)
        st.metric("Estimated churn probability",f"{result['churn_probability']:.1%}")
        if result["prediction"]=="Likely to churn":
            st.warning("Model prediction: Likely to churn")
        else:
            st.success("Model prediction: Likely to stay")
        st.caption(f"Model used: {result['model']}")
        st.progress(result["churn_probability"])
    except Exception as e:
        st.error(str(e))
st.divider()
st.subheader("Project workflow")
st.markdown("**Synthetic dataset → preprocessing → model comparison → evaluation → prediction interface**")
