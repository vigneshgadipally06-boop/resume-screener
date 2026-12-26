# 📄 Intelligent Resume Screening System

An AI-powered web application that screens and ranks PDF resumes against any Job Description using **NLP (TF-IDF + Cosine Similarity)**, **normalized skill extraction**, **rule-based resume diagnostics**, and **Google Gemini AI** for tailored bullet-point generation.

## ✨ Features
- **Multi-Resume PDF Parsing:** Upload one or multiple PDF resumes at once using `pypdf`.
- **Hybrid Match Scoring:** Weighted scoring combining **Skill Match (60%)** and **TF-IDF Cosine Similarity (40%)**.
- **Synonym Normalization:** Handles duplicate variants automatically (e.g., `llm` / `llms`, `rest api` / `rest apis`, `genai` / `generative ai`) for accurate scoring.
- **Interactive Leaderboard:** Ranks candidates side-by-side in a clean Streamlit table with matched and missing skill breakdowns.
- **Rule-Based Resume Feedback:** Automatically flags missing keywords, lack of measurable metrics, missing standard sections, weak action verbs, and missing GitHub/LinkedIn links.
- **Gemini AI Coach (with Fallback Handling):** Generates 3 tailored, ready-to-use resume bullet points and a 2-sentence summary fix using `google-genai`, with automatic model fallback (`gemini-3.8-flash` → `gemini-3.8-flash-lite` → `gemini-3.5-flash`) to handle `503` traffic spikes gracefully.

## 🛠️ Tech Stack
- **Language:** Python 3.11+
- **Frontend / UI:** Streamlit
- **NLP & ML:** scikit-learn (`TfidfVectorizer`, `cosine_similarity`), regex
- **PDF Extraction:** `pypdf`
- **LLM Integration:** Google GenAI SDK (`google-genai`), `python-dotenv`
- **Data Handling:** Pandas

## 📂 Project Structure
```text
resume-screener/
├── .gitignore
├── README.md
├── requirements.txt
├── app.py
└── utils/
    ├── __init__.py
    └── matcher.py
```

## 🚀 Run Locally

# Clone the repository
# Bash

-> git clone [https://github.com/](https://github.com/)<your-username>/resume-screener.git
-> cd resume-screener

## Create and activate a virtual environment
# PowerShell

python -m venv venv
-> .\venv\Scripts\Activate.ps1

# Install dependencies
# PowerShell
-> pip install -r requirements.txt

Set up your Gemini API key
Create a .env file in the root folder:

Code snippet
-> GEMINI_API_KEY=your_gemini_api_key_here

Launch the app

PowerShell
-> streamlit run app.py

Live website :
https://resume-screener-uikemqbnddsghnlknytebw.streamlit.app/

# 👤 Author
# Gadipally Vignesh

# B.Tech Computer Science & Engineering, SR University
