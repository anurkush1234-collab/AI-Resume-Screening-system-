from flask import Flask, render_template, request
import PyPDF2
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)


# ---------------- HOME ----------------
@app.route("/")
def home():
    return render_template("index.html")


# ---------------- PDF TEXT EXTRACTION ----------------
def extract_text(file):
    try:
        reader = PyPDF2.PdfReader(file)
        text = ""

        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text

        return text.lower().strip()

    except Exception as e:
        print("PDF Error:", e)
        return ""


# ---------------- MATCHING ----------------
def match_resumes(job_desc, resumes):
    docs = [job_desc] + resumes

    vectorizer = TfidfVectorizer(stop_words="english")
    vectors = vectorizer.fit_transform(docs)

    scores = cosine_similarity(vectors[0:1], vectors[1:]).flatten()

    return scores


# ---------------- UPLOAD ----------------
@app.route("/upload", methods=["POST"])
def upload():

    job_desc = request.form.get("job_desc", "").lower().strip()
    files = request.files.getlist("resumes")

    if not files:
        return "No resumes uploaded"

    resume_texts = []

    for file in files:
        text = extract_text(file)

        if text:
            resume_texts.append(text)
        else:
            resume_texts.append("empty resume")

    scores = match_resumes(job_desc, resume_texts)

    result = []

    for i, score in enumerate(scores):

        percent = round(float(score) * 100, 2)

        if percent >= 80:
            grade = "A+ (Excellent)"
        elif percent >= 60:
            grade = "B (Good)"
        elif percent >= 40:
            grade = "C (Average)"
        else:
            grade = "D (Low Match)"

        result.append({
            "resume": f"Resume {i+1}",
            "score": percent,
            "grade": grade
        })

    result = sorted(result, key=lambda x: x["score"], reverse=True)

    return render_template("result.html", results=result)


# ---------------- RUN (DEPLOY SAFE) ----------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)