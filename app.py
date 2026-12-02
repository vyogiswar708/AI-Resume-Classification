import uuid
import json
import pandas as pd
import streamlit as st

from database import (
    init_db,
    save_session,
    save_message,
    get_all_sessions,
    get_session_messages,
    delete_session_data,
    save_created_resume,
    get_all_created_resumes,
    save_uploaded_resume_metadata,
    save_analysis_and_matches,
    get_analysis_history,
)
from resume_parser import extract_text_from_upload, analyze_resume_text
from resume_classifier import ResumeClassifier
from job_matcher import JobMatcher
from resume_builder import get_empty_resume_draft, build_resume_pdf_reportlab
from career_guidance import generate_structured_roadmap
from dataset_generator import validate_datasets, generate_job_descriptions
from train_model import train_and_save_model
from chatbot import (
    RESUME_BUILDER_QUESTIONS,
    check_ollama_health,
    polish_resume_with_ollama,
    generate_chat_response,
    call_ollama_llm,
)

# 1. Native Streamlit Page Config
st.set_page_config(
    page_title="CareerMatch AI — NLP Resume & Job Matching Chatbot",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_db()


@st.cache_resource
def load_engines():
    clf = ResumeClassifier()
    matcher = JobMatcher()
    return clf, matcher


def create_new_session() -> str:
    sid = str(uuid.uuid4())
    welcome_msg = (
        "Hello! Welcome to **CareerMatch AI**. I can help you create a professional resume "
        "step-by-step or analyze your existing resume and find suitable job opportunities.\n\n"
        "- Say **\"Help me create my resume\"** to start building a resume through conversation.\n"
        "- Or upload your resume in **Upload Resume** and ask **\"Based on my resume, which jobs have the highest matching score?\"**"
    )
    save_session(sid, "New Career Chat")
    save_message(sid, "assistant", welcome_msg)
    return sid


def init_session_state():
    if "current_session_id" not in st.session_state:
        existing = get_all_sessions()
        if existing:
            st.session_state.current_session_id = existing[0]["session_id"]
        else:
            st.session_state.current_session_id = create_new_session()

    if "nav_page" not in st.session_state:
        st.session_state.nav_page = "AI Chatbot"

    if "builder_active" not in st.session_state:
        st.session_state.builder_active = False
    if "builder_step" not in st.session_state:
        st.session_state.builder_step = 0
    if "resume_draft" not in st.session_state:
        st.session_state.resume_draft = get_empty_resume_draft()

    if "resume_text" not in st.session_state:
        st.session_state.resume_text = None
    if "resume_filename" not in st.session_state:
        st.session_state.resume_filename = None
    if "resume_analysis" not in st.session_state:
        st.session_state.resume_analysis = None
    if "classification" not in st.session_state:
        st.session_state.classification = None
    if "job_matches" not in st.session_state:
        st.session_state.job_matches = None
    if "ml_model_choice" not in st.session_state:
        st.session_state.ml_model_choice = "Logistic Regression"


init_session_state()

# Validate dataset & load ML engines safely
val_report = validate_datasets()
if not val_report["resume_dataset_valid"]:
    st.error("Required Kaggle dataset 'datasets/UpdatedResumeDataSet.csv' is missing or invalid.")
    for err in val_report["errors"]:
        st.warning(err)
    st.stop()

classifier_engine, job_matcher_engine = load_engines()


def evaluate_full_resume(raw_text: str, filename: str = "Generated_Resume"):
    """Runs parser, ML classifier, and Job Matcher, then saves results to SQLite."""
    analysis = analyze_resume_text(raw_text)
    classification = classifier_engine.predict(raw_text, model_type=st.session_state.ml_model_choice)
    matches = job_matcher_engine.match(raw_text, analysis["identified_skills"], top_k=10)

    st.session_state.resume_text = raw_text
    st.session_state.resume_filename = filename
    st.session_state.resume_analysis = analysis
    st.session_state.classification = classification
    st.session_state.job_matches = matches

    save_analysis_and_matches(
        st.session_state.current_session_id,
        classification["predicted_category"],
        classification["confidence"],
        analysis,
        matches,
    )


# ==============================================================================
# SIDEBAR NAVIGATION (10 Required Modules)
# ==============================================================================
with st.sidebar:
    st.title("🎯 CareerMatch AI")
    st.caption("NLP Classification • Resume Builder • Job Matcher")

    c1, c2 = st.columns(2)
    if c1.button("➕ New Chat", use_container_width=True):
        st.session_state.current_session_id = create_new_session()
        st.session_state.builder_active = False
        st.session_state.builder_step = 0
        st.session_state.nav_page = "AI Chatbot"
        st.rerun()

    if c2.button("🗑️ Clear Chat", use_container_width=True):
        sid = st.session_state.current_session_id
        delete_session_data(sid)
        st.session_state.current_session_id = create_new_session()
        st.session_state.builder_active = False
        st.session_state.builder_step = 0
        st.rerun()

    st.divider()
    NAV_OPTIONS = [
        "Dashboard",
        "AI Chatbot",
        "Create Resume",
        "Upload Resume",
        "Resume Analysis",
        "Resume Classification",
        "Job Matching",
        "Career Guidance",
        "Chat History",
        "Settings",
    ]
    selected_nav = st.radio(
        "Navigation",
        NAV_OPTIONS,
        index=NAV_OPTIONS.index(st.session_state.nav_page),
    )
    st.session_state.nav_page = selected_nav

    st.divider()
    ollama_ok, ollama_msg = check_ollama_health()
    if ollama_ok:
        st.success("Ollama Llama 3.2: Online")
    else:
        st.warning("Ollama Llama 3.2: Offline")

    if st.session_state.resume_filename:
        st.info(f"Active Resume: {st.session_state.resume_filename}")


# ==============================================================================
# PAGE 1: DASHBOARD
# ==============================================================================
if st.session_state.nav_page == "Dashboard":
    st.header("📊 CareerMatch AI — Executive Dashboard")
    st.write("Welcome to your integrated NLP Resume Classification, Conversational Resume Builder, and Job Matching platform.")

    metrics = classifier_engine.get_training_metrics()
    sessions = get_all_sessions()
    created_resumes = get_all_created_resumes()
    analyses = get_analysis_history()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Training Resumes", metrics.get("dataset_size", 0))
    m2.metric("ML Model Accuracy", f"{metrics.get('logistic_regression', {}).get('accuracy', 0)}%")
    m3.metric("Sample Job Roles", val_report.get("job_rows", 55))
    m4.metric("Saved Chat Sessions", len(sessions))

    st.divider()
    col_a, col_b = st.columns(2)
    with col_a:
        with st.container(border=True):
            st.subheader("✍️ Service A: Conversational Resume Builder")
            st.write(
                "Create an ATS-friendly resume simply by chatting with CareerMatch AI. "
                "The assistant asks 16 structured questions one by one, polishes grammar without fabricating details, "
                "and exports a formatted PDF."
            )
            if st.button("Start Building Resume in Chat", type="primary", use_container_width=True):
                st.session_state.builder_active = True
                st.session_state.builder_step = 0
                st.session_state.nav_page = "AI Chatbot"
                st.rerun()

    with col_b:
        with st.container(border=True):
            st.subheader("🔍 Service B: Resume Analysis & Job Matching")
            st.write(
                "Upload your PDF, DOCX, or TXT resume to extract skills, classify your domain via ML, "
                "and compute transparent Cosine Similarity + Skill Overlap scores across 55+ roles."
            )
            if st.button("Upload & Analyze Resume", type="primary", use_container_width=True):
                st.session_state.nav_page = "Upload Resume"
                st.rerun()

    if st.session_state.classification and st.session_state.job_matches:
        st.divider()
        st.subheader("Current Active Resume Snapshot")
        s1, s2, s3 = st.columns(3)
        s1.metric("Predicted Category", st.session_state.classification["predicted_category"])
        s2.metric("ML Confidence", f"{st.session_state.classification['confidence']}%")
        top_j = st.session_state.job_matches[0]
        s3.metric(f"Top Match: {top_j['Job_Title']}", f"{top_j['Match_Percentage']}%")

    st.divider()
    st.subheader("Recent SQLite Activity")
    hist_col1, hist_col2 = st.columns(2)
    with hist_col1:
        st.write("**Saved Resume Analyses**")
        if analyses:
            st.dataframe(pd.DataFrame(analyses), use_container_width=True, hide_index=True)
        else:
            st.caption("No resume analyses recorded yet.")
    with hist_col2:
        st.write("**Created Resumes**")
        if created_resumes:
            df_cr = pd.DataFrame(created_resumes)[["id", "full_name", "email", "location", "created_at"]]
            st.dataframe(df_cr, use_container_width=True, hide_index=True)
        else:
            st.caption("No resumes created yet.")


# ==============================================================================
# PAGE 2: AI CHATBOT (Main Highlight)
# ==============================================================================
elif st.session_state.nav_page == "AI Chatbot":
    st.header("💬 CareerMatch AI — Conversational Assistant")
    st.caption("Powered by Local Ollama (Llama 3.2), Scikit-Learn TF-IDF ML & Transparent Cosine Similarity Engine")

    # Quick Prompt Action Bar
    qp1, qp2, qp3, qp4 = st.columns(4)
    quick_trigger = None
    if qp1.button("✍️ Help me create my resume", use_container_width=True):
        quick_trigger = "Help me create my resume."
    if qp2.button("🏆 Highest matching jobs?", use_container_width=True):
        quick_trigger = "Based on my resume, which jobs have the highest matching score?"
    if qp3.button("🔍 Why is my top job #1?", use_container_width=True):
        quick_trigger = "Why is my top job recommendation my highest match? Explain matching and missing skills."
    if qp4.button("🗺️ What skills should I learn?", use_container_width=True):
        quick_trigger = "What skills should I learn to improve my job matching score? Give me a learning roadmap."

    # Display Chat History from SQLite
    messages = get_session_messages(st.session_state.current_session_id)
    for m in messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    chat_box_input = st.chat_input("Ask anything about your resume, job scores, career roadmap, or say 'Help me create my resume'...")
    user_prompt = quick_trigger or chat_box_input

    if user_prompt:
        sid = st.session_state.current_session_id
        save_message(sid, "user", user_prompt)

        # Update session title on first user prompt
        if len(messages) <= 1:
            save_session(sid, user_prompt[:30] + ("..." if len(user_prompt) > 30 else ""))

        with st.chat_message("user"):
            st.markdown(user_prompt)

        lower_msg = user_prompt.lower().strip()
        trigger_builder = any(
            phrase in lower_msg
            for phrase in ["create my resume", "build my resume", "make a resume", "create a resume", "new resume"]
        )

        with st.chat_message("assistant"):
            if trigger_builder and not st.session_state.builder_active:
                st.session_state.builder_active = True
                st.session_state.builder_step = 0
                st.session_state.resume_draft = get_empty_resume_draft()
                q_text = RESUME_BUILDER_QUESTIONS[0][1]
                reply = (
                    "Let's build your professional resume step-by-step! I will ask 16 questions one by one and strictly use only the real details you provide.\n\n"
                    f"**Question 1 of {len(RESUME_BUILDER_QUESTIONS)}:** {q_text}"
                )
                st.markdown(reply)
                save_message(sid, "assistant", reply)

            elif st.session_state.builder_active:
                if lower_msg in ["cancel", "stop", "exit"]:
                    st.session_state.builder_active = False
                    reply = "Exited the guided resume builder. Your entered details remain available in the **Create Resume** tab."
                    st.markdown(reply)
                    save_message(sid, "assistant", reply)
                else:
                    step = st.session_state.builder_step
                    field_key, _ = RESUME_BUILDER_QUESTIONS[step]
                    st.session_state.resume_draft[field_key] = "" if lower_msg == "none" else user_prompt

                    if step + 1 < len(RESUME_BUILDER_QUESTIONS):
                        st.session_state.builder_step = step + 1
                        next_q = RESUME_BUILDER_QUESTIONS[step + 1][1]
                        reply = f"Saved! **Question {step + 2} of {len(RESUME_BUILDER_QUESTIONS)}:** {next_q}"
                        st.markdown(reply)
                        save_message(sid, "assistant", reply)
                    else:
                        st.session_state.builder_active = False
                        with st.spinner("Polishing grammar, creating career objective, saving to SQLite & calculating job matches..."):
                            polished = polish_resume_with_ollama(st.session_state.resume_draft)
                            st.session_state.resume_draft = polished
                            save_created_resume(sid, polished)

                            combined_text = " ".join([v for v in polished.values() if v])
                            evaluate_full_resume(combined_text, filename=f"{polished.get('full_name', 'Resume')}_Built")

                            top_job = st.session_state.job_matches[0]
                            reply = (
                                "### 🎉 Your Professional Resume is Complete!\n\n"
                                "I have organized your sections, polished your grammar without inventing any details, saved your resume to SQLite, and evaluated it against our job dataset:\n"
                                f"- **Predicted ML Domain:** `{st.session_state.classification['predicted_category']}` "
                                f"(**{st.session_state.classification['confidence']}%** classification confidence)\n"
                                f"- **Highest Sample Job Match:** **{top_job['Job_Title']}** (**{top_job['Match_Percentage']}%** match score)\n\n"
                                "Go to **Create Resume** in the sidebar to preview your resume, switch templates, edit fields, or download your **PDF**!"
                            )
                            st.markdown(reply)
                            save_message(sid, "assistant", reply)

            else:
                with st.spinner("CareerMatch AI is analyzing and generating response..."):
                    updated_history = get_session_messages(sid)
                    reply = generate_chat_response(
                        user_message=user_prompt,
                        chat_history=updated_history,
                        resume_text=st.session_state.resume_text,
                        resume_analysis=st.session_state.resume_analysis,
                        classification=st.session_state.classification,
                        job_matches=st.session_state.job_matches,
                    )
                    st.markdown(reply)
                    save_message(sid, "assistant", reply)

        st.rerun()


# ==============================================================================
# PAGE 3: CREATE RESUME (Preview, Edit, Regenerate Sections & ReportLab PDF)
# ==============================================================================
elif st.session_state.nav_page == "Create Resume":
    st.header("📝 AI Resume Builder & PDF Studio")
    draft = st.session_state.resume_draft

    top_bar1, top_bar2, top_bar3 = st.columns([2, 1, 1])
    template_choice = top_bar1.selectbox("Select Resume PDF Template", ["Classic Navy", "Modern Sky", "Executive Slate"])

    if top_bar2.button("💾 Save & Evaluate Resume", use_container_width=True):
        save_created_resume(st.session_state.current_session_id, draft)
        combined = " ".join([v for v in draft.values() if v])
        if len(combined.strip()) > 15:
            evaluate_full_resume(combined, filename=f"{draft.get('full_name', 'Resume')}_Edited")
        st.success("Resume saved to SQLite and evaluated!")

    pdf_bytes = build_resume_pdf_reportlab(draft, template=template_choice)
    pdf_filename = (draft.get("full_name") or "CareerMatch_Resume").replace(" ", "_") + ".pdf"
    top_bar3.download_button(
        label="⬇️ Download PDF",
        data=pdf_bytes,
        file_name=pdf_filename,
        mime="application/pdf",
        type="primary",
        use_container_width=True,
    )

    st.divider()
    edit_col, prev_col = st.columns([1.15, 1])

    with edit_col:
        st.subheader("Edit Resume Sections")
        draft["full_name"] = st.text_input("Full Name", draft["full_name"])
        r1, r2, r3 = st.columns(3)
        draft["email"] = r1.text_input("Email", draft["email"])
        draft["phone"] = r2.text_input("Phone Number", draft["phone"])
        draft["location"] = r3.text_input("Location", draft["location"])

        obj_c1, obj_c2 = st.columns([3, 1])
        obj_c1.write("**Career Objective**")
        if obj_c2.button("✨ Regenerate Objective"):
            with st.spinner("Refining objective..."):
                prompt = (
                    "Rewrite a concise 2-sentence professional career objective strictly using ONLY these real details "
                    f"(do not invent anything): Education={draft['education']}, Skills={draft['technical_skills']}, Current={draft['career_objective']}"
                )
                draft["career_objective"] = call_ollama_llm([{"role": "user", "content": prompt}], "Output only the rewritten objective.")
                st.rerun()
        draft["career_objective"] = st.text_area("Career Objective", draft["career_objective"], label_visibility="collapsed", height=80)

        e1, e2, e3 = st.columns(3)
        draft["education"] = e1.text_input("Education", draft["education"])
        draft["college_name"] = e2.text_input("College Name", draft["college_name"])
        draft["graduation_year"] = e3.text_input("Graduation Year", draft["graduation_year"])

        draft["technical_skills"] = st.text_input("Technical Skills", draft["technical_skills"])
        draft["soft_skills"] = st.text_input("Soft Skills", draft["soft_skills"])

        pr_c1, pr_c2 = st.columns([3, 1])
        pr_c1.write("**Projects**")
        if pr_c2.button("✨ Regenerate Projects"):
            with st.spinner("Polishing projects..."):
                prompt = f"Improve the grammar and clarity of these projects without adding any fake details: {draft['projects']}"
                draft["projects"] = call_ollama_llm([{"role": "user", "content": prompt}], "Output only the polished project descriptions.")
                st.rerun()
        draft["projects"] = st.text_area("Projects", draft["projects"], label_visibility="collapsed", height=90)

        draft["internship"] = st.text_area("Internship", draft["internship"], height=70)
        draft["work_experience"] = st.text_area("Work Experience", draft["work_experience"], height=70)
        draft["certifications"] = st.text_input("Certifications", draft["certifications"])
        draft["achievements"] = st.text_input("Achievements", draft["achievements"])
        draft["languages_known"] = st.text_input("Languages Known", draft["languages_known"])

    with prev_col:
        st.subheader(f"Live Preview ({template_choice})")
        with st.container(border=True):
            st.title(draft["full_name"] or "Your Full Name")
            contact_str = " | ".join([x for x in [draft["email"], draft["phone"], draft["location"]] if x])
            st.caption(contact_str if contact_str else "email@example.com | Phone | Location")
            st.divider()

            preview_map = [
                ("Career Objective", draft["career_objective"]),
                ("Education", " — ".join([x for x in [draft["education"], draft["college_name"], draft["graduation_year"]] if x])),
                ("Technical Skills", draft["technical_skills"]),
                ("Soft Skills", draft["soft_skills"]),
                ("Projects", draft["projects"]),
                ("Internship", draft["internship"]),
                ("Work Experience", draft["work_experience"]),
                ("Certifications", draft["certifications"]),
                ("Achievements", draft["achievements"]),
                ("Languages Known", draft["languages_known"]),
            ]
            for sec_name, sec_text in preview_map:
                if sec_text and sec_text.strip():
                    st.subheader(sec_name)
                    st.write(sec_text)


# ==============================================================================
# PAGE 4: UPLOAD RESUME
# ==============================================================================
elif st.session_state.nav_page == "Upload Resume":
    st.header("📤 Upload & Process Existing Resume")
    st.write("Supported formats: **PDF**, **DOCX**, and **TXT**. Extracted text is stored in SQLite and analyzed by our NLP & ML pipeline.")

    uploaded = st.file_uploader("Choose your resume file", type=["pdf", "docx", "txt"])
    if uploaded is not None:
        if st.button("🚀 Extract & Analyze Resume", type="primary"):
            with st.spinner("Extracting text via PyPDF / python-docx and running ML classification & job matching..."):
                try:
                    raw_text, ext = extract_text_from_upload(uploaded)
                    if len(raw_text) < 25:
                        st.error("The uploaded file contains too little extractable text.")
                    else:
                        sid = st.session_state.current_session_id
                        save_uploaded_resume_metadata(sid, uploaded.name, ext, raw_text)
                        evaluate_full_resume(raw_text, filename=uploaded.name)

                        # Add automatic assistant summary into chat history
                        cls = st.session_state.classification
                        ana = st.session_state.resume_analysis
                        top_m = st.session_state.job_matches[:4]
                        top_lines = "\n".join(
                            [f"{i+1}. **{j['Job_Title']}** — **{j['Match_Percentage']}%**" for i, j in enumerate(top_m)]
                        )
                        summary = (
                            f"I have analyzed your uploaded resume **{uploaded.name}** ({ext}):\n\n"
                            f"- **Predicted ML Category:** `{cls['predicted_category']}` (**{cls['confidence']}%** confidence)\n"
                            f"- **Identified Skills:** {', '.join(ana['identified_skills']) or 'None explicitly matched'}\n\n"
                            f"**Top Sample Job Matches:**\n{top_lines}\n\n"
                            "Ask me follow-up questions in **AI Chatbot** or inspect detailed breakdowns in **Job Matching**!"
                        )
                        save_message(sid, "assistant", summary)
                        st.success(f"Successfully analyzed '{uploaded.name}'! Navigate to 'Resume Analysis', 'Job Matching', or 'AI Chatbot'.")
                except Exception as e:
                    st.error(f"Error processing resume: {e}")

    if st.session_state.resume_text:
        with st.expander("View Extracted Raw Resume Text"):
            st.text(st.session_state.resume_text)


# ==============================================================================
# PAGE 5: RESUME ANALYSIS
# ==============================================================================
elif st.session_state.nav_page == "Resume Analysis":
    st.header("🔬 Detailed NLP Resume Analysis")
    ana = st.session_state.resume_analysis
    if not ana:
        st.info("No resume analyzed yet. Upload a resume in 'Upload Resume' or build one in 'AI Chatbot'.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Identified Skills", len(ana["identified_skills"]))
        c2.metric("Word Count", ana["word_count"])
        c3.metric("Email Detected", ana["email"])
        c4.metric("Phone Detected", ana["phone"])

        st.divider()
        col_left, col_right = st.columns(2)
        with col_left:
            with st.container(border=True):
                st.subheader("✅ Identified Technical & Core Skills")
                st.write(", ".join(ana["identified_skills"]) if ana["identified_skills"] else "No standard skills detected.")

            with st.container(border=True):
                st.subheader("💪 Resume Strengths")
                for s in ana["strengths"]:
                    st.write(f"- {s}")

        with col_right:
            with st.container(border=True):
                st.subheader("⚠️ Missing Sections & Contact Fields")
                if ana["missing_sections"]:
                    for m in ana["missing_sections"]:
                        st.write(f"- {m}")
                else:
                    st.write("All essential sections are present!")

            with st.container(border=True):
                st.subheader("💡 Resume Improvement Suggestions")
                for tip in ana["improvement_suggestions"]:
                    st.write(f"- {tip}")

        st.divider()
        st.subheader("Extracted Section Summaries")
        sec_df = pd.DataFrame([
            {"Section": "Career Objective", "Extracted Summary": ana["objective_summary"]},
            {"Section": "Education", "Extracted Summary": ana["education_summary"]},
            {"Section": "Experience / Internships", "Extracted Summary": ana["experience_summary"]},
            {"Section": "Projects", "Extracted Summary": ana["projects_summary"]},
            {"Section": "Certifications", "Extracted Summary": ana["certifications_summary"]},
            {"Section": "Achievements", "Extracted Summary": ana["achievements_summary"]},
        ])
        st.dataframe(sec_df, use_container_width=True, hide_index=True)


# ==============================================================================
# PAGE 6: RESUME CLASSIFICATION (ML Models & Evaluation Metrics)
# ==============================================================================
elif st.session_state.nav_page == "Resume Classification":
    st.header("🧠 NLP & Machine Learning Resume Classification")
    st.caption("Note: ML Classification Confidence measures category probability on UpdatedResumeDataSet.csv, which is distinct from Job Matching Scores.")

    model_choice = st.radio(
        "Select Classification Algorithm",
        ["Logistic Regression", "Support Vector Machine (SVM)"],
        horizontal=True,
    )
    st.session_state.ml_model_choice = model_choice

    if st.session_state.resume_text:
        pred = classifier_engine.predict(st.session_state.resume_text, model_type=model_choice)
        st.session_state.classification = pred

        p1, p2 = st.columns(2)
        p1.metric("Predicted Resume Category", pred["predicted_category"])
        p2.metric(f"{model_choice} Confidence", f"{pred['confidence']}%")

        st.subheader("Top Alternative Category Predictions & Probabilities")
        alt_df = pd.DataFrame(pred["alternatives"])
        st.dataframe(alt_df, use_container_width=True, hide_index=True)
        st.bar_chart(alt_df.set_index("Category")["Probability (%)"])
    else:
        st.info("Upload or build a resume first to classify it into career categories.")

    st.divider()
    st.subheader("Academic Model Evaluation Report (UpdatedResumeDataSet.csv)")
    metrics = classifier_engine.get_training_metrics()
    if metrics:
        m_col1, m_col2 = st.columns(2)
        with m_col1:
            with st.container(border=True):
                st.markdown("### Logistic Regression (Primary Model)")
                lr_m = metrics["logistic_regression"]
                st.write(f"- **Accuracy:** {lr_m['accuracy']}%")
                st.write(f"- **Precision:** {lr_m['precision']}%")
                st.write(f"- **Recall:** {lr_m['recall']}%")
                st.write(f"- **F1-Score:** {lr_m['f1_score']}%")
        with m_col2:
            with st.container(border=True):
                st.markdown("### Support Vector Machine (Comparison Model)")
                svm_m = metrics["svm_comparison"]
                st.write(f"- **Accuracy:** {svm_m['accuracy']}%")
                st.write(f"- **Precision:** {svm_m['precision']}%")
                st.write(f"- **Recall:** {svm_m['recall']}%")
                st.write(f"- **F1-Score:** {svm_m['f1_score']}%")

        with st.expander("View Confusion Matrix"):
            cm_data = metrics["confusion_matrix"]
            cm_df = pd.DataFrame(cm_data["matrix"], index=cm_data["labels"], columns=cm_data["labels"])
            st.dataframe(cm_df, use_container_width=True)


# ==============================================================================
# PAGE 7: JOB MATCHING (Most Important Feature)
# ==============================================================================
elif st.session_state.nav_page == "Job Matching":
    st.header("🎯 Intelligent Job Matching & Skill Gap Engine")
    st.warning(
        "Important Notice: These recommendations are calculated dynamically against sample job descriptions in "
        "'datasets/job_descriptions.csv' (55 roles). They are NOT live job vacancies and do not guarantee employment eligibility."
    )

    matches = st.session_state.job_matches
    if not matches:
        st.info("Upload or create a resume first to compute dynamic job matching scores.")
    else:
        # Summary Table
        summary_rows = [
            {
                "Rank": i + 1,
                "Job Title": m["Job_Title"],
                "Category": m["Job_Category"],
                "Match Score (%)": m["Match_Percentage"],
                "Matched Skills Count": len(m["Matching_Skills"]),
                "Missing Skills Count": len(m["Missing_Skills"]),
            }
            for i, m in enumerate(matches)
        ]
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Detailed Role-by-Role Comparison")
        for idx, job in enumerate(matches, start=1):
            with st.container(border=True):
                h1, h2 = st.columns([3, 1])
                h1.markdown(f"### #{idx} {job['Job_Title']} ({job['Job_Category']})")
                h2.metric("Match Score", f"{job['Match_Percentage']}%")
                st.progress(min(int(job["Match_Percentage"]), 100))

                st.write(f"**Job Description:** {job['Job_Description']}")
                st.write(f"**Education Requirement:** {job['Education']} | **Experience:** {job['Experience']}")

                b = job["Breakdown"]
                st.caption(
                    f"Transparent Score Breakdown -> Required Skills: {b['Required_Skills_Pct']}% | "
                    f"Preferred Skills: {b['Preferred_Skills_Pct']}% | TF-IDF Cosine Similarity: {b['Cosine_Similarity_Pct']}% | "
                    f"Education: {b['Education_Pct']}% | Experience: {b['Experience_Pct']}%"
                )

                c_m1, c_m2 = st.columns(2)
                with c_m1:
                    st.write(f"**Required Skills:** {', '.join(job['Required_Skills'])}")
                    st.write(f"**Preferred Skills:** {', '.join(job['Preferred_Skills'])}")
                    st.write(f"✅ **Matching Skills:** {', '.join(job['Matching_Skills']) or 'General profile keywords'}")
                with c_m2:
                    st.write(f"❌ **Missing Skills:** {', '.join(job['Missing_Skills']) or 'None — All core skills matched!'}")
                    st.write(f"💡 **Why This Job Matches:** {job['Why_Matches']}")
                    st.write(f"📚 **What You Should Learn:** {job['What_To_Learn']}")
                    st.write(f"🚀 **Career Suggestion:** {job['Improvement_Suggestions']}")


# ==============================================================================
# PAGE 8: CAREER GUIDANCE
# ==============================================================================
elif st.session_state.nav_page == "Career Guidance":
    st.header("🧭 Personalized Career Guidance & 4-Week Learning Roadmap")
    matches = st.session_state.job_matches
    if not matches:
        st.info("Upload or create a resume first to generate a personalized learning roadmap and interview guide.")
    else:
        role_names = [m["Job_Title"] for m in matches]
        chosen_role = st.selectbox("Select Target Job Role from Your Matches", role_names)
        selected_job = next(m for m in matches if m["Job_Title"] == chosen_role)

        roadmap = generate_structured_roadmap(selected_job)

        g1, g2 = st.columns(2)
        g1.metric("Target Role", roadmap["target_role"])
        g2.metric("Current Match Score", f"{roadmap['current_match_score']}%")

        st.subheader("4-Week Skill Gap Learning Plan")
        st.dataframe(pd.DataFrame(roadmap["weekly_plan"]), use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("AI Interview Preparation Coach (Ollama Llama 3.2)")
        if st.button("🎤 Generate Custom Interview Questions & Answers", type="primary"):
            with st.spinner("Generating tailored technical & behavioral interview questions..."):
                prompt = (
                    f"Generate 5 tailored interview questions (with concise sample answer tips) for the role '{chosen_role}'. "
                    f"Base them on the candidate's actual matched skills ({selected_job['Matching_Skills']}) "
                    f"and missing skills ({selected_job['Missing_Skills']})."
                )
                qa_text = call_ollama_llm([{"role": "user", "content": prompt}], "You are an expert technical interviewer.")
                st.markdown(qa_text)


# ==============================================================================
# PAGE 9: CHAT HISTORY
# ==============================================================================
elif st.session_state.nav_page == "Chat History":
    st.header("🗂️ Saved Conversation Sessions (SQLite)")
    sessions = get_all_sessions()
    if not sessions:
        st.info("No saved chat sessions found.")
    else:
        for s in sessions:
            with st.container(border=True):
                sc1, sc2, sc3 = st.columns([3, 1, 1])
                sc1.write(f"**{s['title']}**  \nCreated: `{s['created_at']}`")
                if sc2.button("Open Chat", key=f"open_{s['session_id']}", use_container_width=True):
                    st.session_state.current_session_id = s["session_id"]
                    st.session_state.nav_page = "AI Chatbot"
                    st.rerun()
                if sc3.button("Delete", key=f"del_{s['session_id']}", use_container_width=True):
                    delete_session_data(s["session_id"])
                    if s["session_id"] == st.session_state.current_session_id:
                        st.session_state.current_session_id = create_new_session()
                    st.rerun()


# ==============================================================================
# PAGE 10: SETTINGS
# ==============================================================================
elif st.session_state.nav_page == "Settings":
    st.header("⚙️ System Configuration & Dataset Diagnostics")

    with st.container(border=True):
        st.subheader("1. Ollama Local LLM Status")
        ok, status_text = check_ollama_health()
        if ok:
            st.success(status_text)
        else:
            st.error(status_text)

    with st.container(border=True):
        st.subheader("2. Dataset Validation & Maintenance")
        rep = validate_datasets()
        st.json(rep)
        col_s1, col_s2 = st.columns(2)
        if col_s1.button("Regenerate job_descriptions.csv (55 Roles)", use_container_width=True):
            generate_job_descriptions()
            st.success("Regenerated datasets/job_descriptions.csv!")
        if col_s2.button("Retrain NLP & ML Models", use_container_width=True):
            with st.spinner("Retraining Logistic Regression & SVM on UpdatedResumeDataSet.csv..."):
                train_and_save_model()
                st.cache_resource.clear()
                st.success("Models retrained and saved to models/resume_model.pkl!")