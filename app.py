import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords

# ----------------- Page Config -----------------
st.set_page_config(page_title="Fake Job Detector", page_icon="💼", layout="centered")

# ----------------- NLTK Setup -----------------
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# ----------------- Text Cleaning -----------------
def clean_text(text):
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = ' '.join([word for word in text.split() if word not in stop_words])
    return text

# ----------------- Load Model & Vectorizer -----------------
@st.cache_resource
def load_model():
    with open("fake_job_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("tfidf_vectorizer.pkl", "rb") as f:
        tfidf = pickle.load(f)
    return model, tfidf

model, tfidf = load_model()

# ----------------- Prediction Function -----------------
def predict_fake_job(text):
    text_clean = clean_text(text)
    X_new = tfidf.transform([text_clean])
    pred = model.predict(X_new)[0]
    pred_prob = model.predict_proba(X_new)[0][pred]
    return ("❌ Fake Job" if pred==1 else "✅ Real Job", pred_prob)

# ----------------- Streamlit UI -----------------
st.title("💼 Fake Job Detector")
st.write("""
Paste any job description below, and this tool will predict whether the job is likely **real** or **fake/scam**.
""")

job_description = st.text_area("Job Description", height=200)

if st.button("Analyze Job"):
    if job_description.strip() == "":
        st.warning("Please enter a job description!")
    else:
        result, confidence = predict_fake_job(job_description)
        st.markdown(f"### Prediction: {result}")
        st.markdown(f"**Confidence:** {confidence*100:.2f}%")

        # Optional: Highlight some red-flag words
        red_flags = ["work from home", "no experience", "bank details", "registration fee", "high income", "easy money"]
        found_flags = [word for word in red_flags if word in job_description.lower()]
        if found_flags:
            st.markdown(f"⚠️ **Red Flags Detected:** {', '.join(found_flags)}")
        else:
            st.markdown("✅ No obvious red-flag words detected.")
