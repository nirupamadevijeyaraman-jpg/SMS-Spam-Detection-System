from pathlib import Path
import pickle
import subprocess
import sys
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "spam_model.pkl"

st.set_page_config(page_title="SMS Spam Detector", page_icon="📩", layout="centered")

@st.cache_resource
def load_model():
    if not MODEL_FILE.exists():
        subprocess.run([sys.executable, str(BASE_DIR / "train_model.py")], check=True)
    with open(MODEL_FILE, "rb") as f:
        return pickle.load(f)

model = load_model()

st.title("📩 SMS Spam Detection System")
st.write("Check whether a text message looks like spam or a normal message using a machine-learning text classifier.")
st.info("Educational demo: the model is trained on a small sample dataset. It can make mistakes; do not use it as a security or fraud-detection guarantee.")

message = st.text_area(
    "Enter a message",
    placeholder="Example: Congratulations! You have won a prize. Click here...",
    height=150
)

if st.button("Check message", type="primary", use_container_width=True):
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        prediction = model.predict([message])[0]
        probabilities = model.predict_proba([message])[0]
        classes = list(model.classes_)
        spam_probability = float(probabilities[classes.index("spam")])
        if prediction == "spam":
            st.error("🚨 Prediction: This message looks like SPAM.")
        else:
            st.success("✅ Prediction: This message looks like a NORMAL message (HAM).")
        st.metric("Estimated spam probability", f"{spam_probability:.1%}")
        st.caption("Probability is the model's estimate based on its sample training data, not a verified risk score.")

with st.expander("Try sample messages"):
    st.write("**Normal:** Please bring your notebook to class tomorrow.")
    st.write("**Possible spam:** Congratulations! You have won a free prize. Click this link now.")

st.divider()
st.subheader("How it works")
st.markdown("""
1. The message is converted into numerical text features using **TF-IDF**.
2. A **Multinomial Naive Bayes** classifier predicts the message category.
3. The app displays the predicted label and estimated spam probability.
""")
st.caption("Built with Python, Streamlit, Pandas and scikit-learn.")
