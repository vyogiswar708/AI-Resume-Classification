import io
import re
from pypdf import PdfReader
from docx import Document

SKILL_TAXONOMY = {
    "python", "java", "c++", "c#", "javascript", "typescript", "sql", "html", "css",
    "react", "angular", "vue", "node.js", "express", "django", "flask", "fastapi",
    "spring boot", "hibernate", "mongodb", "postgresql", "mysql", "oracle", "redis",
    "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch", "keras", "opencv",
    "nlp", "nltk", "spacy", "transformers", "huggingface", "langchain", "llms", "rag",
    "ollama", "machine learning", "deep learning", "data visualization", "power bi",
    "tableau", "excel", "statistics", "a/b testing", "etl", "data warehousing",
    "snowflake", "spark", "airflow", "docker", "kubernetes", "aws", "azure", "gcp",
    "terraform", "ansible", "jenkins", "ci/cd", "linux", "bash", "git", "github",
    "rest api", "graphql", "microservices", "selenium", "pytest", "postman", "jira",
    "cybersecurity", "network security", "siem", "kali linux", "owasp", "burp suite",
    "wireshark", "firewalls", "vpn", "tcp/ip", "iso 27001", "penetration testing",
    "figma", "tailwind css", "next.js", "kotlin", "swift", "android", "ios",
    "accounting", "tally", "gst", "taxation", "financial modeling", "valuation",
    "budgeting", "forecasting", "seo", "sem", "google ads", "google analytics",
    "content marketing", "social media", "b2b sales", "crm", "salesforce",
    "negotiation", "lead generation", "talent acquisition", "recruiting", "hris",
    "payroll", "onboarding", "communication", "leadership", "problem solving", "agile",
    "streamlit", "data structures", "algorithms", "oop", "jdbc", "maven", "cosine similarity"
}

def extract_text_from_upload(uploaded_file) -> tuple[str, str]:
    filename = uploaded_file.name.lower()
    file_bytes = uploaded_file.read()
    if filename.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(file_bytes))
        return "\n".join([page.extract_text() or "" for page in reader.pages]).strip(), "PDF"
    elif filename.endswith(".docx"):
        doc = Document(io.BytesIO(file_bytes))
        return "\n".join([p.text for p in doc.paragraphs if p.text.strip()]).strip(), "DOCX"
    elif filename.endswith(".txt"):
        return file_bytes.decode("utf-8", errors="ignore").strip(), "TXT"
    else:
        raise ValueError("Unsupported file format. Please upload a PDF, DOCX, or TXT file.")

def _extract_section_snippet(raw_text: str, keywords: list) -> str:
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    for idx, line in enumerate(lines):
        if any(k in line.lower() for k in keywords) and len(line) < 60:
            snippet = " | ".join(lines[idx + 1 : idx + 4])
            return snippet if snippet else "Section header present"
    return "Not explicitly listed"

def analyze_resume_text(raw_text: str) -> dict:
    lower = raw_text.lower()
    email_match = re.search(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", raw_text)
    phone_match = re.search(r"(\+?\d{1,3}[\s-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}", raw_text)

    identified_skills = []
    for skill in sorted(SKILL_TAXONOMY):
        pattern = r"(?<![a-zA-Z0-9])" + re.escape(skill) + r"(?![a-zA-Z0-9])"
        if re.search(pattern, lower):
            identified_skills.append(skill.title() if len(skill) > 3 else skill.upper())

    sections_status = {
        "Career Objective": bool(re.search(r"\b(objective|summary|profile|about me)\b", lower)),
        "Education": bool(re.search(r"\b(education|university|college|b\.tech|b\.e|b\.sc|m\.sc|bachelor|master|cgpa|gpa)\b", lower)),
        "Skills": bool(re.search(r"\b(skills|technologies|technical skills|competencies)\b", lower)),
        "Projects": bool(re.search(r"\b(projects|github|built|developed|implemented)\b", lower)),
        "Experience": bool(re.search(r"\b(experience|employment|work history|engineer|developer|analyst)\b", lower)),
        "Internships": bool(re.search(r"\b(internship|intern|trainee)\b", lower)),
        "Certifications": bool(re.search(r"\b(certification|certified|certificate|coursera|udemy|aws)\b", lower)),
        "Achievements": bool(re.search(r"\b(achievement|award|hackathon|winner|honors|publication)\b", lower)),
    }

    missing_sections = [sec for sec, found in sections_status.items() if not found]
    if not email_match:
        missing_sections.append("Email Address")
    if not phone_match:
        missing_sections.append("Phone Number")

    strengths = []
    if len(identified_skills) >= 7:
        strengths.append(f"Strong technical & domain skill coverage ({len(identified_skills)} recognized keywords).")
    if sections_status["Projects"]:
        strengths.append("Demonstrates hands-on implementation through listed projects.")
    if sections_status["Experience"] or sections_status["Internships"]:
        strengths.append("Includes practical industry or internship experience.")
    if sections_status["Certifications"]:
        strengths.append("Validated by professional or online certifications.")
    if not strengths:
        strengths.append("Clean readable text structure ready for keyword optimization.")

    suggestions = []
    if len(identified_skills) < 6:
        suggestions.append("Add a dedicated 'Technical Skills' section with specific programming languages, tools, and frameworks.")
    if not sections_status["Projects"]:
        suggestions.append("Include 2-3 academic or personal projects with measurable results.")
    if not sections_status["Certifications"]:
        suggestions.append("Add relevant industry certifications to stand out.")
    if not sections_status["Career Objective"]:
        suggestions.append("Add a concise 2-line Career Objective tailored to your target job role.")

    return {
        "email": email_match.group(0) if email_match else "Not detected",
        "phone": phone_match.group(0) if phone_match else "Not detected",
        "identified_skills": identified_skills,
        "sections_status": sections_status,
        "missing_sections": missing_sections,
        "education_summary": _extract_section_snippet(raw_text, ["education", "academic", "qualification"]),
        "experience_summary": _extract_section_snippet(raw_text, ["experience", "employment", "work history", "internship"]),
        "projects_summary": _extract_section_snippet(raw_text, ["projects", "academic projects", "personal projects"]),
        "certifications_summary": _extract_section_snippet(raw_text, ["certification", "certificates", "courses"]),
        "achievements_summary": _extract_section_snippet(raw_text, ["achievement", "awards", "honors"]),
        "objective_summary": _extract_section_snippet(raw_text, ["objective", "summary", "profile"]),
        "strengths": strengths,
        "improvement_suggestions": suggestions,
        "word_count": len(raw_text.split()),
    }
