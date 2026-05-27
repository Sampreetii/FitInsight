import streamlit as st
import torch
from transformers import DistilBertTokenizer, DistilBertModel
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.corpus import stopwords
import PyPDF2
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
import io
import re

nltk.download('stopwords')

# ---------------- MODEL ----------------
@st.cache_resource
def load_model():
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    model = DistilBertModel.from_pretrained('distilbert-base-uncased')
    return tokenizer, model

tokenizer, model = load_model()

# ---------------- PREPROCESS ----------------
def preprocess(text):
    words = text.lower().split()
    words = [w for w in words if w not in stopwords.words('english')]
    return " ".join(words)

# ---------------- EMBEDDING ----------------
def get_embedding(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    outputs = model(**inputs)
    return outputs.last_hidden_state.mean(dim=1).detach().numpy()

# ---------------- PDF READER ----------------
def read_pdf(file):
    reader = PyPDF2.PdfReader(file)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text() + " "
    text = text.replace("\n", " ")
    text = " ".join(text.split())
    return text

# ---------------- SKILL MAP ----------------
skill_map = {
    # languages
    "python":"python","java":"java","c++":"c++","javascript":"javascript",

    # frontend
    "html":"html","css":"css","react":"react","frontend":"frontend",

    # backend
    "flask":"flask","django":"django","api":"backend",

    # ml
    "ml":"machine learning","machine learning":"machine learning",
    "ai":"machine learning","deep learning":"deep learning","dl":"deep learning",
    "nlp":"nlp","natural language processing":"nlp","bert":"nlp",

    # database
    "sql":"sql","mysql":"sql","postgresql":"sql",

    # tools
    "docker":"docker","kubernetes":"kubernetes",
    "aws":"aws","amazon web services":"aws"
}

def extract_skills(text):
    text = text.lower()
    found = set()
    for key in skill_map:
        if re.search(rf"\b{re.escape(key)}\b", text):
            found.add(skill_map[key])
    return found

# ---------------- ROLE DETECTION ----------------
def detect_role(jd_text):
    jd = jd_text.lower()

    if any(x in jd for x in ["react", "frontend", "html", "css", "javascript"]):
        return "Frontend Developer"
    elif any(x in jd for x in ["flask", "django", "api", "backend"]):
        return "Backend Developer"
    elif any(x in jd for x in ["machine learning", "nlp", "deep learning", "ai"]):
        return "ML Engineer"
    elif any(x in jd for x in ["sql", "data analysis", "pandas", "analytics"]):
        return "Data Analyst"
    else:
        return "General / Unknown Role"

# ---------------- ATS SCORES ----------------
def compute_scores(resume_text, resume_skills, jd_skills, sim):
    skills_score = (len(resume_skills & jd_skills)/len(jd_skills)*100) if jd_skills else 50
    exp_score = 70 if "experience" in resume_text.lower() else 40
    proj_score = 80 if "project" in resume_text.lower() else 40
    semantic = sim * 100

    final = 0.4*semantic + 0.3*skills_score + 0.15*exp_score + 0.15*proj_score
    return round(final,2), round(skills_score,2), exp_score, proj_score, round(semantic,2)

# ---------------- MISSING SECTIONS ----------------
def check_missing_sections(resume):
    resume = resume.lower()
    missing = []

    if "experience" not in resume:
        missing.append("Experience (YOE)")
    if "project" not in resume:
        missing.append("Projects")
    if "skill" not in resume:
        missing.append("Skills Section")
    if "education" not in resume:
        missing.append("Education")

    return missing

# ---------------- HIGHLIGHT (FIXED) ----------------
def highlight_resume(text, present, missing):

    def highlight_word(word, color):
        return rf"<span style='color:{color}; font-weight:bold'>{word}</span>"

    # ONLY highlight present skills
    for skill in present:
        pattern = rf"(?i)\b{re.escape(skill)}\b"
        text = re.sub(pattern, highlight_word(skill, "#00FF7F"), text)

    return text

# ---------------- FINAL INSIGHT ----------------
def generate_final_insight(score, missing_skills):
    if score > 85:
        return "Excellent fit. Minor improvements can boost your chances."
    elif score > 70:
        return f"Good match. Improve: {', '.join(list(missing_skills)[:2])}"
    else:
        return "Low alignment. Focus on key skills and experience."

# ---------------- PDF REPORT ----------------
def generate_pdf(score, skills, missing_skills, insight, missing_sections, role):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer)
    styles = getSampleStyleSheet()

    content = []
    content.append(Paragraph(f"<b>Detected Role:</b> {role}", styles["Title"]))
    content.append(Spacer(1,10))

    content.append(Paragraph(f"<b>ATS Score:</b> {score}%", styles["Normal"]))
    content.append(Spacer(1,10))

    content.append(Paragraph(f"<b>Skills:</b> {', '.join(skills)}", styles["Normal"]))
    content.append(Spacer(1,8))

    content.append(Paragraph(f"<b>Missing Skills:</b> {', '.join(missing_skills)}", styles["Normal"]))
    content.append(Spacer(1,8))

    content.append(Paragraph(f"<b>Missing Sections:</b> {', '.join(missing_sections)}", styles["Normal"]))
    content.append(Spacer(1,8))

    content.append(Paragraph(f"<b>Final Insight:</b> {insight}", styles["Normal"]))

    doc.build(content)
    buffer.seek(0)
    return buffer

# ---------------- UI ----------------
st.set_page_config(page_title="FitInsight AI", layout="wide")

st.title("🚀 FitInsight AI")
st.write("ATS Score + Smart Resume Feedback")

resume_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"])
jd_text = st.text_area("Paste Job Description")

if st.button("Analyze"):

    if resume_file and jd_text:

        resume_text = read_pdf(resume_file)

        # ROLE DETECTION
        role = detect_role(jd_text)
        st.subheader("🎯 Detected Role")
        st.info(role)

        res_emb = get_embedding(preprocess(resume_text))
        jd_emb = get_embedding(preprocess(jd_text))

        sim = cosine_similarity(res_emb, jd_emb)[0][0]

        resume_skills = extract_skills(resume_text)
        jd_skills = extract_skills(jd_text)

        missing_skills = jd_skills - resume_skills

        if sim*100 > 80:
            missing_skills = list(missing_skills)[:2]

        final, skill_s, exp_s, proj_s, sem_s = compute_scores(
            resume_text, resume_skills, jd_skills, sim
        )

        missing_sections = check_missing_sections(resume_text)
        insight = generate_final_insight(final, missing_skills)

        # -------- OUTPUT --------
        st.subheader(f"📊 ATS Score: {final:.2f}%")
        st.progress(int(final))

        st.subheader("📈 Breakdown")
        st.write(f"Semantic: {sem_s}%"); st.progress(int(sem_s))
        st.write(f"Skills: {skill_s}%"); st.progress(int(skill_s))
        st.write(f"Experience: {exp_s}%"); st.progress(int(exp_s))
        st.write(f"Projects: {proj_s}%"); st.progress(int(proj_s))

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("✅ Skills")
            st.write(", ".join(sorted(resume_skills)))

        with col2:
            st.subheader("❌ Missing Skills (Critical Gap)")
            st.write(", ".join(missing_skills) if missing_skills else "None")

        st.subheader("⚠️ Missing Sections")
        st.write(", ".join(missing_sections) if missing_sections else "None 🎉")

        st.subheader("🧠 Final Insight")
        st.success(insight)

        # -------- ATS SCAN --------
        st.subheader("✨ ATS Resume Scan")
        highlighted = highlight_resume(resume_text, resume_skills, missing_skills)

        st.markdown(
            f"<div style='padding:15px; border:1px solid #ccc; border-radius:10px'>{highlighted}</div>",
            unsafe_allow_html=True
        )

        # 🔴 CLEAR missing skills display
        if missing_skills:
            st.error("❌ Missing Skills (Not found in resume): " + ", ".join(missing_skills))

        # -------- PDF DOWNLOAD --------
        pdf = generate_pdf(final, resume_skills, missing_skills, insight, missing_sections, role)

        st.download_button(
            "📄 Download Report",
            pdf,
            "FitInsight_Report.pdf",
            "application/pdf"
        )

    else:
        st.warning("Upload resume + enter JD")