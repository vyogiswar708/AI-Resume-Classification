import io
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable

def get_empty_resume_draft() -> dict:
    return {
        "full_name": "", "email": "", "phone": "", "location": "",
        "career_objective": "", "education": "", "college_name": "",
        "graduation_year": "", "technical_skills": "", "soft_skills": "",
        "projects": "", "internship": "", "work_experience": "",
        "certifications": "", "achievements": "", "languages_known": "",
    }

def _safe_xml(text: str) -> str:
    if not text:
        return ""
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br/>")

def build_resume_pdf_reportlab(draft: dict, template: str = "Classic Navy") -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=36, leftMargin=36, topMargin=32, bottomMargin=32)

    if template == "Modern Sky":
        primary_hex, accent_hex = "#0284C7", "#0369A1"
    elif template == "Executive Slate":
        primary_hex, accent_hex = "#1E293B", "#2563EB"
    else:
        primary_hex, accent_hex = "#0B192C", "#2563EB"

    primary_color = colors.HexColor(primary_hex)
    accent_color = colors.HexColor(accent_hex)
    styles = getSampleStyleSheet()
    name_style = ParagraphStyle("NameStyle", parent=styles["Heading1"], fontSize=20, textColor=colors.white, spaceAfter=4)
    contact_style = ParagraphStyle("ContactStyle", parent=styles["Normal"], fontSize=10, textColor=colors.HexColor("#DBEAFE"))
    section_heading = ParagraphStyle("SectionHeading", parent=styles["Heading2"], fontSize=11, textColor=accent_color, spaceBefore=10, spaceAfter=3)
    body_style = ParagraphStyle("BodyStyle", parent=styles["Normal"], fontSize=10, leading=14, textColor=colors.HexColor("#0F172A"))

    story = []
    full_name = _safe_xml(draft.get("full_name") or "Candidate Name")
    contact_line = _safe_xml(" | ".join([c for c in [draft.get("email", "").strip(), draft.get("phone", "").strip(), draft.get("location", "").strip()] if c]))

    header_table = Table([[Paragraph(full_name, name_style)], [Paragraph(contact_line, contact_style)]], colWidths=[523])
    header_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), primary_color),
        ("LEFTPADDING", (0, 0), (-1, -1), 14),
        ("RIGHTPADDING", (0, 0), (-1, -1), 14),
        ("TOPPADDING", (0, 0), (0, 0), 12),
        ("BOTTOMPADDING", (0, 1), (0, 1), 12),
    ]))
    story.append(header_table)
    story.append(Spacer(1, 10))

    def add_block(title: str, content: str):
        if not content or not str(content).strip():
            return
        story.append(Paragraph(title.upper(), section_heading))
        story.append(HRFlowable(width="100%", thickness=1, color=accent_color, spaceAfter=5))
        story.append(Paragraph(_safe_xml(content.strip()), body_style))

    add_block("Career Objective", draft.get("career_objective", ""))
    edu_lines = [x for x in [draft.get("education", ""), " — ".join([x for x in [draft.get("college_name", ""), draft.get("graduation_year", "")] if x])] if x]
    add_block("Education", "\n".join(edu_lines))
    skills_lines = []
    if draft.get("technical_skills"):
        skills_lines.append(f"Technical Skills: {draft['technical_skills']}")
    if draft.get("soft_skills"):
        skills_lines.append(f"Soft Skills: {draft['soft_skills']}")
    add_block("Skills", "\n".join(skills_lines))
    add_block("Work Experience", draft.get("work_experience", ""))
    add_block("Internship", draft.get("internship", ""))
    add_block("Projects", draft.get("projects", ""))
    add_block("Certifications", draft.get("certifications", ""))
    add_block("Achievements", draft.get("achievements", ""))
    add_block("Languages Known", draft.get("languages_known", ""))

    doc.build(story)
    return buffer.getvalue()
