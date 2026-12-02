import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from train_model import preprocess_nlp_text
from dataset_generator import generate_job_descriptions

class JobMatcher:
    def __init__(self, jobs_csv: str = "datasets/job_descriptions.csv"):
        if not os.path.exists(jobs_csv):
            generate_job_descriptions(jobs_csv)
        self.jobs_df = pd.read_csv(jobs_csv)

    def match(self, raw_text: str, candidate_skills: list, top_k: int = 10) -> list:
        resume_skills_lower = {s.lower().strip() for s in candidate_skills}
        resume_lower = raw_text.lower()
        cleaned_resume = preprocess_nlp_text(raw_text)

        job_docs = (
            self.jobs_df["Job_Title"] + " " +
            self.jobs_df["Job_Category"] + " " +
            self.jobs_df["Required_Skills"] + " " +
            self.jobs_df["Preferred_Skills"] + " " +
            self.jobs_df["Job_Description"]
        ).apply(preprocess_nlp_text)

        tfidf = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        matrix = tfidf.fit_transform([cleaned_resume] + job_docs.tolist())
        cosine_scores = cosine_similarity(matrix[0:1], matrix[1:]).flatten()

        results = []
        for idx, row in self.jobs_df.iterrows():
            req_skills = [s.strip() for s in str(row["Required_Skills"]).split(",") if s.strip()]
            pref_skills = [s.strip() for s in str(row["Preferred_Skills"]).split(",") if s.strip()]

            matched_req = [s for s in req_skills if s.lower() in resume_skills_lower or s.lower() in resume_lower]
            missing_req = [s for s in req_skills if s not in matched_req]
            matched_pref = [s for s in pref_skills if s.lower() in resume_skills_lower or s.lower() in resume_lower]
            missing_pref = [s for s in pref_skills if s not in matched_pref]

            req_ratio = (len(matched_req) / len(req_skills)) if req_skills else 0.0
            pref_ratio = (len(matched_pref) / len(pref_skills)) if pref_skills else 0.0
            cos_sim = min(float(cosine_scores[idx]) * 2.2, 1.0)

            edu_score = 1.0 if any(deg in resume_lower for deg in ["b.tech", "b.e", "bachelor", "b.sc", "m.sc", "m.tech", "bca", "mca", "bba", "mba", "b.com"]) else 0.5
            exp_text = str(row["Experience"]).lower()
            exp_score = 1.0 if ("0-" in exp_text or "intern" in exp_text) else (0.9 if any(w in resume_lower for w in ["experience", "intern", "developer", "engineer", "analyst", "years"]) else 0.5)

            total_score = ((0.45 * req_ratio) + (0.15 * pref_ratio) + (0.25 * cos_sim) + (0.10 * edu_score) + (0.05 * exp_score)) * 100
            match_pct = round(min(max(total_score, 5.0), 99.0), 1)
            all_matched = list(dict.fromkeys(matched_req + matched_pref))
            all_missing = missing_req + missing_pref[:2]

            results.append({
                "Job_Title": row["Job_Title"],
                "Job_Category": row["Job_Category"],
                "Match_Percentage": match_pct,
                "Matching_Skills": all_matched,
                "Missing_Skills": all_missing,
                "Required_Skills": req_skills,
                "Preferred_Skills": pref_skills,
                "Education": row["Education"],
                "Experience": row["Experience"],
                "Job_Description": row["Job_Description"],
                "Why_Matches": f"Matches {len(matched_req)}/{len(req_skills)} required skills ({', '.join(matched_req) if matched_req else 'foundational profile'}) with {round(cos_sim * 100, 1)}% NLP text similarity.",
                "What_To_Learn": f"Focus on learning: {', '.join(all_missing[:4])}." if all_missing else "All core required skills covered!",
                "Improvement_Suggestions": f"Add projects demonstrating {missing_req[0]}." if missing_req else "Highlight quantified outcomes and certifications.",
                "Breakdown": {
                    "Required_Skills_Pct": round(req_ratio * 100, 1),
                    "Preferred_Skills_Pct": round(pref_ratio * 100, 1),
                    "Cosine_Similarity_Pct": round(cos_sim * 100, 1),
                    "Education_Pct": round(edu_score * 100, 1),
                    "Experience_Pct": round(exp_score * 100, 1),
                },
            })

        results.sort(key=lambda x: x["Match_Percentage"], reverse=True)
        return results[:top_k]
