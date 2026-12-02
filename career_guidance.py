def generate_structured_roadmap(top_job: dict, candidate_education: str = "") -> dict:
    missing = top_job.get("Missing_Skills", [])
    matched = top_job.get("Matching_Skills", [])
    role = top_job.get("Job_Title", "Target Role")
    skill_1 = missing[0] if len(missing) > 0 else "System Architecture & Best Practices"
    skill_2 = missing[1] if len(missing) > 1 else "Cloud Deployment & Testing"
    skill_3 = missing[2] if len(missing) > 2 else "End-to-End Capstone Integration"

    return {
        "target_role": role,
        "current_match_score": top_job.get("Match_Percentage", 0),
        "strengths_to_leverage": matched,
        "priority_skill_gaps": missing,
        "weekly_plan": [
            {"Week": "Week 1", "Focus Area": f"Core Foundations in {skill_1}", "Actionable Deliverable": f"Complete tutorials and build 3 mini-exercises using {skill_1}."},
            {"Week": "Week 2", "Focus Area": f"Hands-On Mastery of {skill_2}", "Actionable Deliverable": f"Integrate {skill_2} with your existing skills ({', '.join(matched[:3]) or 'core tools'})."},
            {"Week": "Week 3", "Focus Area": f"Applied Project with {skill_3}", "Actionable Deliverable": f"Build a GitHub portfolio project tailored for a {role}."},
            {"Week": "Week 4", "Focus Area": "Resume Optimization & Mock Interviews", "Actionable Deliverable": f"Update resume keywords and practice {role} technical questions."},
        ],
    }
