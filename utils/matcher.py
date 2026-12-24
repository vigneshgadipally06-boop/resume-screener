import re
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Common tech skills dictionary (expand anytime)
SKILLS_DB = [
    "python", "java", "c++", "javascript", "typescript", "sql", "mysql",
    "mongodb", "html", "css", "react", "node.js", "express", "fastapi",
    "flask", "django", "streamlit", "machine learning", "deep learning",
    "nlp", "natural language processing", "scikit-learn", "pandas", "numpy",
    "tensorflow", "pytorch", "nltk", "spacy", "tf-idf", "llm", "llms",
    "generative ai", "genai", "langchain", "rag", "rest api", "rest apis",
    "api", "git", "github", "docker", "aws", "azure", "linux", "data analysis",
    "chatbot", "prompt engineering", "vector database", "chromadb", "faiss"
]


def extract_text_from_pdf(uploaded_file) -> str:
    """Extract readable text from a digitally-born PDF file."""
    reader = PdfReader(uploaded_file)
    pages_text = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages_text.append(text)
    return "\n".join(pages_text)


def clean_text(text: str) -> str:
    """Lowercase and strip extra punctuation/whitespace for TF-IDF."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\+\#\.]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_skills(text: str) -> set[str]:
    """Find known skills inside text using word-boundary regex and normalize duplicates."""
    text_lower = text.lower()
    found = set()
    for skill in SKILLS_DB:
        pattern = r"(?<!\w)" + re.escape(skill) + r"(?!\w)"
        if re.search(pattern, text_lower):
            canonical = SKILL_SYNONYMS.get(skill, skill)
            found.add(canonical)
    return found


def calculate_match_score(jd_text: str, resume_text: str) -> dict:
    """Compute TF-IDF cosine similarity and skill overlap between JD and resume."""
    cleaned_jd = clean_text(jd_text)
    cleaned_resume = clean_text(resume_text)

    if not cleaned_jd or not cleaned_resume:
        return {
            "tfidf_score": 0.0,
            "skill_score": 0.0,
            "final_score": 0.0,
            "matched_skills": [],
            "missing_skills": [],
        }

    # 1. TF-IDF Cosine Similarity
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform([cleaned_jd, cleaned_resume])
    similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    tfidf_score = round(float(similarity) * 100, 1)

    # 2. Skill Overlap
    jd_skills = extract_skills(jd_text)
    resume_skills = extract_skills(resume_text)
    matched = sorted(jd_skills & resume_skills)
    missing = sorted(jd_skills - resume_skills)

    if jd_skills:
        skill_score = round((len(matched) / len(jd_skills)) * 100, 1)
    else:
        skill_score = tfidf_score

    # Weighted combined score (60% skill match, 40% overall text similarity)
    final_score = round((0.6 * skill_score) + (0.4 * tfidf_score), 1)

    return {
        "tfidf_score": tfidf_score,
        "skill_score": skill_score,
        "final_score": final_score,
        "matched_skills": matched,
        "missing_skills": missing,
    }

def generate_feedback(resume_text: str, jd_text: str, scores: dict) -> list[str]:
    """Generate actionable resume improvement tips based on scan results."""
    tips = []
    text_lower = resume_text.lower()
    word_count = len(resume_text.split())

    # 1. Missing high-priority skills
    if scores["missing_skills"]:
        top_missing = ", ".join(scores["missing_skills"][:5])
        tips.append(
            f"**Add missing JD keywords:** If you have experience with them, naturally include: `{top_missing}`."
        )

    # 2. Quantifiable impact check (numbers / percentages)
    import re
    if not re.search(r"\b\d+[%+]|\b\d+\s*(users|projects|requests|ms|seconds|hours|accuracy)\b", text_lower):
        tips.append(
            "**Add measurable impact:** Your resume lacks numbers. Add metrics like *'improved accuracy by 12%'*, *'reduced latency by 30%'*, or *'built 5+ REST API endpoints'*."
        )

    # 3. Standard section checks
    for section in ["education", "projects", "skills"]:
        if section not in text_lower:
            tips.append(f"**Missing section:** Consider adding a clear **{section.title()}** section header.")

    # 4. Length check
    if word_count < 150:
        tips.append(
            "**Too short:** Your resume seems brief (under 150 words). Expand your project bullet points with tools used and outcomes achieved."
        )
    elif word_count > 900:
        tips.append(
            "**A bit long:** Try tightening bullet points to keep your resume concise and focused on one page."
        )

    # 5. Contact & portfolio links check
    if "github.com" not in text_lower:
        tips.append("**Add GitHub link:** Include your GitHub profile URL so recruiters can inspect your code.")
    if "linkedin.com" not in text_lower:
        tips.append("**Add LinkedIn link:** Add a LinkedIn profile link in your header.")

    # 6. Action verb check
    weak_phrases = ["worked on", "helped with", "responsible for", "did a project"]
    found_weak = [p for p in weak_phrases if p in text_lower]
    if found_weak:
        tips.append(
            f"**Use stronger action verbs:** Replace weak phrases like *'{found_weak[0]}'* with verbs like *Built, Developed, Implemented, Optimized,* or *Deployed*."
        )

    if not tips:
        tips.append("**Great shape!** Your resume covers the core JD skills, sections, and formatting checks.")

    return tips
SKILL_SYNONYMS = {
    "llms": "llm",
    "rest apis": "rest api",
    "genai": "generative ai",
    "natural language processing": "nlp",
}


import os
from dotenv import load_dotenv
from google import genai

load_dotenv()


import time
from google.genai import errors


def generate_ai_suggestions(
    resume_text: str, jd_text: str, missing_skills: list[str]
) -> str:
    """Call Gemini with automatic fallback models to handle 503 traffic spikes."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return "⚠️ `GEMINI_API_KEY` not found. Add it to your `.env` file to use AI suggestions."

    client = genai.Client(api_key=api_key)
    missing_str = ", ".join(missing_skills) if missing_skills else "None"

    prompt = f"""
You are a technical recruiter and resume coach.
Review the candidate's resume against the target Job Description.

Target Job Description:
{jd_text}

Candidate Resume:
{resume_text}

Missing Skills Detected: {missing_str}

Provide:
1. **3 Ready-to-Use Resume Bullet Points** that incorporate relevant missing skills naturally (without fabricating fake experience) and include measurable impact placeholders like `[X%]` or `[N]`.
2. **1 Quick Summary Fix** (2 sentences max) to make the resume stand out for this specific role.

Keep the response concise and formatted in Markdown.
"""

    # Try primary model first, then lighter/older fallback models if overloaded
    models_to_try = [
        "gemini-3.8-flash",
        "gemini-3.8-flash-lite",
        "gemini-3.5-flash",
    ]

    for model_name in models_to_try:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            return response.text
        except errors.ServerError:
            # 503 / temporary overload — pause briefly and try the next model
            time.sleep(1)
            continue
        except Exception as e:
            return f"⚠️ Error calling `{model_name}`: {e}"

    return (
        "⏳ All Gemini models are temporarily experiencing high demand (503). "
        "Please wait a few seconds and click the button again."
    )