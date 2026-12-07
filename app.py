import re
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "resume_classifier.pkl"

st.set_page_config(page_title="AI Resume Screening & Job Matching", page_icon="📄", layout="wide")

LANGUAGE_SKILLS = {
    "Python Developer": ["python", "django", "flask", "fastapi", "rest api", "restful api", "numpy", "pandas", "matplotlib", "tensorflow", "keras", "scikit-learn", "opencv", "streamlit", "git", "github", "sql", "mysql", "postgresql", "docker", "aws", "machine learning", "nlp", "langchain", "faiss"],
    "Java Developer": ["java", "spring", "spring boot", "hibernate", "jdbc", "maven", "servlet", "jsp", "sql", "mysql", "git", "rest api"],
    "C Developer": ["c programming", "pointers", "structures", "arrays", "file handling", "data structures", "algorithms"],
    "C++ Developer": ["c++", "oop", "stl", "templates", "inheritance", "pointers", "data structures", "algorithms"],
    "JavaScript / Web Developer": ["javascript", "typescript", "react", "node.js", "node", "express", "mongodb", "html", "css", "bootstrap", "rest api", "git", "github"],
    "Machine Learning / AI": ["machine learning", "python", "numpy", "pandas", "scikit-learn", "tensorflow", "keras", "matplotlib", "seaborn", "nlp", "deep learning", "classification", "regression", "jupyter", "pytorch"],
    "Data Science": ["python", "numpy", "pandas", "matplotlib", "seaborn", "sql", "statistics", "machine learning", "scikit-learn", "jupyter", "power bi", "tableau"]
}

@st.cache_resource(show_spinner=False)
def load_model():
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH), None
        except Exception as exc:
            return None, f"Saved model could not be loaded: {exc}"
    return None, "Trained ML model not found. Run `python train_model.py` to train it. Skill matching will still work."

def extract_pdf_text(uploaded_file):
    try:
        reader = PdfReader(uploaded_file)
        text = " ".join((page.extract_text() or "") for page in reader.pages)
        return re.sub(r"\s+", " ", text).strip()
    except Exception as exc:
        st.error(f"Could not read this PDF: {exc}")
        return ""

def contains_skill(text, skill):
    # Phrase boundaries prevent short skills such as C from matching inside unrelated words.
    escaped = re.escape(skill.lower()).replace(r"\ ", r"\s+")
    return re.search(r"(?<![a-z0-9+#.])" + escaped + r"(?![a-z0-9+#.])", text.lower()) is not None

def find_skills(text, skills):
    return sorted({skill for skill in skills if contains_skill(text, skill)}, key=str.lower)

def extract_experience(text):
    patterns = [
        r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:relevant\s+)?experience",
        r"experience\s*(?:of|:)\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)",
        r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s+(?:in|as)\s+[a-z #.+-]+"
    ]
    found = []
    for pattern in patterns:
        for value in re.findall(pattern, text.lower()):
            try:
                found.append(float(value))
            except ValueError:
                pass
    return max(found) if found else None

def required_experience(text):
    patterns = [
        r"(?:minimum|min\.?|at least)\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)",
        r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?experience"
    ]
    for pattern in patterns:
        match = re.search(pattern, text.lower())
        if match:
            return float(match.group(1))
    return None

def experience_message(candidate, required):
    if required is None:
        return "The job description does not clearly specify a years-of-experience requirement."
    if candidate is None:
        return f"The job asks for {required:g} year(s), but experience duration could not be verified automatically from this resume. Please review manually."
    if candidate < required:
        return f"Detected experience: {candidate:g} year(s); required: {required:g}. The detected duration is below the stated requirement."
    return f"Detected experience: {candidate:g} year(s); required: {required:g}. The detected duration meets the stated requirement; verify the relevant role manually."

def predict_category(model, text):
    if model is None:
        return None, None
    try:
        category = model.predict([text])[0]
        confidence = None
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba([text])[0]
            confidence = float(max(probs)) * 100
        return str(category), confidence
    except Exception:
        return None, None

st.title("📄 AI Resume Screening & Job Matching System")
st.caption("Machine-learning resume category prediction plus explainable skill and job-description comparison.")
with st.sidebar:
    st.header("About this project")
    st.write("Upload a text-based PDF resume, paste a job description, and review the predicted category, matched skills, missing skills, and text similarity.")
    st.info("This tool supports initial review only. It does not make hiring decisions. Review every result manually.")

model, model_warning = load_model()
if model_warning:
    st.warning(model_warning)

left, right = st.columns(2)
with left:
    uploaded_file = st.file_uploader("Upload resume (PDF)", type=["pdf"])
with right:
    selected_category = st.selectbox("Choose the skill vocabulary", list(LANGUAGE_SKILLS.keys()))
job_description = st.text_area("Paste job description", height=220, placeholder="Paste the job responsibilities, required skills, and experience requirements here...")

if st.button("Analyze Resume", type="primary", use_container_width=True):
    if uploaded_file is None:
        st.error("Please upload a resume PDF.")
        st.stop()
    if not job_description.strip():
        st.error("Please paste the job description.")
        st.stop()

    with st.spinner("Extracting text and analyzing the resume..."):
        resume_text = extract_pdf_text(uploaded_file)
        if not resume_text:
            st.error("No readable text was extracted. If this is a scanned PDF, OCR is required.")
            st.stop()

        predicted, confidence = predict_category(model, resume_text)
        resume_skills = find_skills(resume_text, LANGUAGE_SKILLS[selected_category])
        job_skills = find_skills(job_description, LANGUAGE_SKILLS[selected_category])
        matched = sorted(set(resume_skills) & set(job_skills), key=str.lower)
        missing = sorted(set(job_skills) - set(resume_skills), key=str.lower)
        additional = sorted(set(resume_skills) - set(job_skills), key=str.lower)
        coverage = round(100 * len(matched) / len(job_skills), 2) if job_skills else 0.0
        similarity = None
        if resume_text.strip() and job_description.strip():
            vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=30000)
            vectors = vectorizer.fit_transform([resume_text, job_description])
            similarity = round(float(cosine_similarity(vectors[0:1], vectors[1:2])[0][0]) * 100, 2)
        candidate_exp = extract_experience(resume_text)
        required_exp = required_experience(job_description)

    st.subheader("Screening summary")
    metrics = st.columns(3)
    metrics[0].metric("Required-skill coverage", f"{coverage:.1f}%")
    metrics[1].metric("TF-IDF text similarity", f"{similarity:.1f}%" if similarity is not None else "N/A")
    metrics[2].metric("Required skills detected", len(job_skills))

    if predicted:
        st.success(f"ML-predicted resume category: **{predicted}**")
        if confidence is not None:
            st.caption(f"Classifier confidence: {confidence:.1f}% (model score, not probability of job success).")
    else:
        st.info("ML category prediction is unavailable until the classifier is trained. Skill matching and similarity are still available.")

    st.caption("Skill coverage = matched recognized JD skills / all recognized JD skills. TF-IDF similarity measures text overlap. Neither score is a hiring probability.")
    a, b, c = st.columns(3)
    with a:
        st.markdown("#### ✅ Matched skills")
        st.write(", ".join(matched) if matched else "No recognized required skills matched.")
    with b:
        st.markdown("#### ❌ Missing skills")
        st.write(", ".join(missing) if missing else ("No missing skills among recognized JD skills." if job_skills else "No recognized technical skills found in the job description."))
    with c:
        st.markdown("#### ⭐ Additional skills")
        st.write(", ".join(additional) if additional else "No additional recognized skills detected.")

    st.subheader("Experience check")
    st.info(experience_message(candidate_exp, required_exp))
    st.caption("Experience detection uses simple patterns and may miss date ranges or confuse unrelated experience. Verify the resume manually.")

    if missing:
        st.subheader("Suggestions")
        st.write("Review the missing skills below. Add them to your resume only if you genuinely have the skill and can support it with project or work evidence.")
        for skill in missing:
            st.write(f"- {skill}")

    chart = pd.DataFrame({"Metric": ["Matched skills", "Missing skills", "Additional skills", "Skill coverage (%)", "Text similarity (%)"], "Value": [len(matched), len(missing), len(additional), coverage, similarity or 0]})
    st.subheader("Visual summary")
    st.bar_chart(chart, x="Metric", y="Value")

    report = pd.DataFrame([{
        "predicted_category": predicted or "Model not trained",
        "classifier_score_percent": round(confidence, 2) if confidence is not None else "",
        "skill_vocabulary": selected_category,
        "skill_coverage_percent": coverage,
        "tfidf_text_similarity_percent": similarity,
        "recognized_job_skills": ", ".join(job_skills),
        "matched_skills": ", ".join(matched),
        "missing_skills": ", ".join(missing),
        "additional_skills": ", ".join(additional),
        "detected_experience_years": candidate_exp if candidate_exp is not None else "Not detected",
        "required_experience_years": required_exp if required_exp is not None else "Not specified",
    }])
    st.download_button("Download screening report (CSV)", report.to_csv(index=False).encode("utf-8-sig"), file_name="resume_screening_report.csv", mime="text/csv")
