import pandas as pd
import streamlit as st
from utils.matcher import (
    extract_text_from_pdf,
    calculate_match_score,
    generate_feedback,
    generate_ai_suggestions,
)

st.set_page_config(
    page_title="Intelligent Resume Screener",
    page_icon="📄",
    layout="wide",
)

st.title("📄 Intelligent Resume Screening System")
st.markdown(
    "Upload candidate resumes (PDF) and paste a Job Description to rank candidates "
    "using **TF-IDF + Cosine Similarity**, **Skill Extraction**, and **Gemini AI**."
)

col1, col2 = st.columns([1, 1])

with col1:
    jd_text = st.text_area(
        "Job Description",
        height=260,
        placeholder="Paste the full job description here (e.g., Codeatrix AI Internship JD)...",
    )

with col2:
    uploaded_files = st.file_uploader(
        "Upload Resumes (PDF)",
        type=["pdf"],
        accept_multiple_files=True,
    )
    st.caption("Tip: You can upload multiple PDFs at once to compare candidates.")

if "results" not in st.session_state:
    st.session_state.results = []
    st.session_state.jd_text = ""

if st.button("🔍 Screen & Rank Resumes", type="primary"):
    if not jd_text.strip():
        st.warning("Please paste a Job Description first.")
    elif not uploaded_files:
        st.warning("Please upload at least one PDF resume.")
    else:
        results = []
        with st.spinner("Analyzing resumes..."):
            for pdf in uploaded_files:
                resume_text = extract_text_from_pdf(pdf)
                scores = calculate_match_score(jd_text, resume_text)
                feedback = generate_feedback(resume_text, jd_text, scores)
                results.append(
                    {
                        "Candidate File": pdf.name,
                        "Final Score (%)": scores["final_score"],
                        "Skill Match (%)": scores["skill_score"],
                        "Text Similarity (%)": scores["tfidf_score"],
                        "Matched Skills": scores["matched_skills"],
                        "Missing Skills": scores["missing_skills"],
                        "Feedback": feedback,
                        "Resume Text": resume_text,
                    }
                )

        results.sort(key=lambda x: x["Final Score (%)"], reverse=True)
        st.session_state.results = results
        st.session_state.jd_text = jd_text

if st.session_state.results:
    results = st.session_state.results
    st.divider()
    st.subheader("🏆 Candidate Leaderboard")

    summary_df = pd.DataFrame(
        [
            {
                "Rank": i + 1,
                "Candidate File": r["Candidate File"],
                "Final Score (%)": r["Final Score (%)"],
                "Skill Match (%)": r["Skill Match (%)"],
                "Text Similarity (%)": r["Text Similarity (%)"],
                "Matched Count": len(r["Matched Skills"]),
                "Missing Count": len(r["Missing Skills"]),
            }
            for i, r in enumerate(results)
        ]
    )
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    st.subheader("Detailed Breakdown")
    for idx, r in enumerate(results):
        with st.expander(
            f"{r['Candidate File']} — **{r['Final Score (%)']}% Match**"
        ):
            m1, m2, m3 = st.columns(3)
            m1.metric("Final Score", f"{r['Final Score (%)']}%")
            m2.metric("Skill Match", f"{r['Skill Match (%)']}%")
            m3.metric("Text Similarity", f"{r['Text Similarity (%)']}%")

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**✅ Matched Skills**")
                if r["Matched Skills"]:
                    st.write(", ".join(f"`{s}`" for s in r["Matched Skills"]))
                else:
                    st.write("None detected")
            with c2:
                st.markdown("**❌ Missing Skills**")
                if r["Missing Skills"]:
                    st.write(", ".join(f"`{s}`" for s in r["Missing Skills"]))
                else:
                    st.write("No missing skills from the JD list!")

            st.divider()
            st.markdown("**💡 Suggested Improvements**")
            for tip in r.get("Feedback", []):
                st.markdown(f"- {tip}")

            st.divider()
            if st.button(
                f"✨ Generate AI Bullet Points for {r['Candidate File']}",
                key=f"ai_btn_{idx}",
            ):
                with st.spinner("Asking Gemini for tailored bullet points..."):
                    ai_output = generate_ai_suggestions(
                        r["Resume Text"],
                        st.session_state.jd_text,
                        r["Missing Skills"],
                    )
                st.markdown(ai_output)