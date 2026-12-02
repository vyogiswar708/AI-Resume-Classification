import json
import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llama3.2"

RESUME_BUILDER_QUESTIONS = [
    ("full_name", "What is your **Full Name**?"),
    ("email", "What is your **Email Address**?"),
    ("phone", "What is your **Phone Number**?"),
    ("location", "Where are you located (**City, State/Country**)?"),
    ("career_objective", "Share your **Career Objective** (or type `Auto` so I can craft a professional objective strictly from your real education & skills):"),
    ("education", "What is your highest **Education / Degree** (e.g., B.Tech in Computer Science)?"),
    ("college_name", "What is your **College / University Name**?"),
    ("graduation_year", "What is your **Graduation Year**?"),
    ("technical_skills", "List your **Technical Skills** (comma-separated, e.g., Python, SQL, Machine Learning, Streamlit):"),
    ("soft_skills", "List your **Soft Skills** (e.g., Communication, Teamwork, Problem Solving):"),
    ("projects", "Describe your **Projects** (Title, tools used, and what you built):"),
    ("internship", "Share your **Internship** details (or type `None` if you do not have one):"),
    ("work_experience", "Share your **Work Experience** (Role, Company, Duration — or type `None`):"),
    ("certifications", "List any **Certifications** you have earned (or type `None`):"),
    ("achievements", "List any **Achievements or Awards** (or type `None`):"),
    ("languages_known", "Which **Languages** do you know (e.g., English, Hindi, Gujarati)?"),
]

def check_ollama_health() -> tuple[bool, str]:
    try:
        resp = requests.get("http://localhost:11434/api/tags", timeout=3)
        if resp.status_code == 200:
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            if any("llama3.2" in m for m in models):
                return True, "Connected to Ollama (llama3.2 ready)"
            return False, f"Ollama is running, but 'llama3.2' is not pulled yet. Installed models: {models}. Run: ollama pull llama3.2"
        return False, f"Ollama returned HTTP {resp.status_code}."
    except Exception as e:
        return False, f"Ollama is not reachable at http://localhost:11434 ({e}). Start Ollama and run 'ollama pull llama3.2'."

def call_ollama_llm(messages: list, system_prompt: str) -> str:
    payload = {"model": OLLAMA_MODEL, "messages": [{"role": "system", "content": system_prompt}] + messages, "stream": False, "options": {"temperature": 0.35}}
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=90)
        resp.raise_for_status()
        return resp.json()["message"]["content"]
    except Exception as e:
        return f"⚠️ **Ollama (Llama 3.2) Configuration Error**\n\nUnable to connect to local Ollama (`http://localhost:11434`). Run `ollama pull llama3.2` and ensure Ollama is running.\n\n*(Error: {e})*"

def polish_resume_with_ollama(draft: dict) -> dict:
    prompt = (
        "Improve the grammar and clarity of the candidate's factual resume details below without inventing any new skills, degrees, or companies. "
        "If career_objective is 'Auto' or empty, write a concise 2-sentence objective grounded strictly in their provided education and skills. "
        f"Return ONLY valid JSON with keys: career_objective, projects, internship, work_experience.\n\nData: {json.dumps(draft)}"
    )
    raw = call_ollama_llm([{"role": "user", "content": prompt}], "Output strict valid JSON only.")
    updated = dict(draft)
    try:
        start, end = raw.find("{"), raw.rfind("}") + 1
        if start != -1 and end > start:
            parsed = json.loads(raw[start:end])
            for k in ["career_objective", "projects", "internship", "work_experience"]:
                if parsed.get(k) and str(parsed[k]).strip():
                    updated[k] = str(parsed[k]).strip()
    except Exception:
        if updated["career_objective"].lower() == "auto" or not updated["career_objective"]:
            updated["career_objective"] = f"Motivated {updated['education']} graduate skilled in {updated['technical_skills']}, seeking an opportunity to contribute analytical and technical skills."
    return updated

def generate_chat_response(user_message: str, chat_history: list, resume_text: str = None, resume_analysis: dict = None, classification: dict = None, job_matches: list = None) -> str:
    system_instructions = [
        "You are CareerMatch AI, an expert AI Career Assistant, NLP Resume Analyst, and Interview Coach.",
        "Respond clearly using headings and bullet points in the exact same language the user writes in.",
        "NEVER invent or alter job matching percentages or ML confidence scores. Only cite the exact numbers provided below.",
        "Distinguish ML Category Classification Confidence from Dataset-Based Job Matching Scores, and clarify recommendations are from sample job descriptions, not live vacancies.",
    ]
    if resume_analysis and classification and job_matches:
        system_instructions.append(
            f"\n=== COMPUTED RESULTS ===\nML Category: {classification.get('predicted_category')} ({classification.get('confidence')}%)\n"
            f"Resume Audit: {json.dumps(resume_analysis)}\nJob Matches: {json.dumps(job_matches)}\nResume Snippet: {resume_text[:2000] if resume_text else ''}"
        )
    else:
        system_instructions.append("\nNo resume is loaded yet. Invite the user to upload a resume or say 'Help me create my resume'.")
    recent = [{"role": m["role"], "content": m["content"]} for m in chat_history[-10:]]
    return call_ollama_llm(recent, "\n".join(system_instructions))
