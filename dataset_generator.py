import os
import pandas as pd

os.makedirs("datasets", exist_ok=True)

SAMPLE_JOBS = [
    ("Junior Python Developer", "Python Developer", "Python, Git, SQL, REST API, OOP", "FastAPI, Flask, Docker, Linux", "B.Tech/B.Sc in CS/IT", "0-2 years", "Develop backend microservices, write clean Python scripts, integrate SQL databases and REST APIs."),
    ("Senior Python Backend Engineer", "Python Developer", "Python, Django, FastAPI, PostgreSQL, Docker, Redis", "AWS, Kubernetes, Celery, Microservices", "Bachelor's in Computer Science", "3-5 years", "Architect scalable backend systems using Python, FastAPI, asynchronous workers, and cloud deployments."),
    ("Python Automation Engineer", "Python Developer", "Python, Selenium, PyTest, API Testing, Linux", "CI/CD, Jenkins, Docker, Bash", "B.E/B.Tech in CS/IT", "1-3 years", "Build automated test suites, web scrapers, and internal Python tooling for continuous integration."),
    ("Full Stack Python & Streamlit Developer", "Python Developer", "Python, Streamlit, SQL, Pandas, Git", "FastAPI, Docker, AWS, REST API", "Bachelor's in CS/IT", "0-3 years", "Build interactive AI data applications and web dashboards using Python and Streamlit."),
    ("Data Scientist", "Data Science", "Python, Pandas, NumPy, Scikit-Learn, Statistics, SQL", "TensorFlow, PyTorch, AWS, Tableau", "B.Tech/M.Sc in Data Science/CS", "1-3 years", "Analyze complex datasets, build predictive statistical models, and communicate insights to stakeholders."),
    ("Junior Data Scientist", "Data Science", "Python, Pandas, NumPy, Scikit-Learn, SQL", "Matplotlib, Seaborn, Jupyter, Git", "B.Tech/B.Sc in CS/Stats", "0-2 years", "Perform exploratory data analysis, feature engineering, and baseline predictive modeling."),
    ("Applied Statistical Modeler", "Data Science", "Python, R, Statistics, SQL, Machine Learning", "A/B Testing, Power BI, BigQuery", "Master's in Statistics/Data Science", "2-4 years", "Design statistical experiments, forecasting models, and customer segmentation pipelines."),
    ("Machine Learning Engineer", "Machine Learning", "Python, Scikit-Learn, PyTorch, TensorFlow, Git", "Docker, Kubernetes, AWS, FastAPI", "Bachelor's/Master's in CS/AI", "2-4 years", "Train, optimize, and deploy production machine learning pipelines and scalable inference APIs."),
    ("MLOps Engineer", "Machine Learning", "Python, Docker, Kubernetes, CI/CD, Scikit-Learn", "AWS, Terraform, FastAPI, Linux", "B.Tech in CS/AI", "2-4 years", "Automate model retraining, drift monitoring, and containerized ML deployments."),
    ("Recommendation Systems Engineer", "Machine Learning", "Python, Scikit-Learn, Cosine Similarity, SQL, Pandas", "PyTorch, Spark, Redis", "B.Tech/M.Tech in CS", "1-3 years", "Build personalized ranking, collaborative filtering, and vector similarity matching engines."),
    ("NLP Engineer", "AI Engineer", "Python, NLP, NLTK, spaCy, Transformers, PyTorch", "HuggingFace, LangChain, Streamlit, FastAPI", "B.Tech/M.Tech in AI/CS", "1-3 years", "Design text classification, named entity recognition, semantic search, and LLM-powered conversational systems."),
    ("Generative AI Engineer", "AI Engineer", "Python, LLMs, RAG, LangChain, Ollama", "Streamlit, PyTorch, FastAPI, Docker", "Bachelor's in Computer Science/AI", "1-3 years", "Build retrieval-augmented generation pipelines, prompt workflows, and local LLM chatbots."),
    ("Computer Vision Engineer", "AI Engineer", "Python, OpenCV, PyTorch, Deep Learning", "TensorFlow, Docker, C++", "B.Tech/M.Tech in CS/ECE", "2-4 years", "Develop real-time object detection, image segmentation, and visual inspection models."),
    ("AI Research Associate", "AI Engineer", "Python, Deep Learning, PyTorch, NLP, Mathematics", "Computer Vision, Git, Linux", "B.Tech/M.Tech in CS/AI", "0-2 years", "Implement NLP and deep learning experiments and benchmark neural network architectures."),
    ("Data Analyst", "Data Analyst", "SQL, Excel, Python, Pandas, Data Visualization", "Power BI, Tableau, Statistics", "Bachelor's in CS/Stats/Economics", "0-2 years", "Query relational databases, clean operational data, build interactive dashboards, and track KPIs."),
    ("Business Intelligence Analyst", "Data Analyst", "SQL, Power BI, Tableau, Excel", "Python, Snowflake, ETL", "Bachelor's in Business/CS", "2-4 years", "Design enterprise BI dashboards, automate reporting pipelines, and support executive decision-making."),
    ("Product Data Analyst", "Data Analyst", "SQL, Python, A/B Testing, Google Analytics, Excel", "Tableau, Statistics", "Bachelor's in Quantitative Field", "1-3 years", "Analyze user funnel metrics, design A/B experiments, and uncover product growth opportunities."),
    ("Operations Data Analyst", "Data Analyst", "Excel, SQL, Data Visualization, Reporting", "Python, Power BI, ETL", "Any Quantitative Bachelor's", "0-2 years", "Monitor supply chain and operational metrics, build automated Excel/SQL reports."),
    ("Frontend Web Developer", "Web Developer", "HTML, CSS, JavaScript, React, Git", "TypeScript, Tailwind CSS, Next.js", "B.Tech/BCA/B.Sc in CS", "0-2 years", "Build responsive, accessible, high-performance user interfaces using React and modern CSS."),
    ("Full Stack MERN Developer", "Web Developer", "JavaScript, React, Node.js, Express, MongoDB", "TypeScript, Docker, AWS, GraphQL", "Bachelor's in Computer Science", "1-3 years", "Develop full-stack web applications using MongoDB, Express, React, and Node.js."),
    ("Backend Node.js Developer", "Web Developer", "Node.js, Express, JavaScript, REST API, MongoDB", "TypeScript, PostgreSQL, Docker", "B.Tech/BCA", "1-3 years", "Build high-concurrency backend APIs and authentication services in Node.js."),
    ("UI/UX Web Designer", "Web Developer", "HTML, CSS, Figma, JavaScript", "React, Tailwind CSS", "Bachelor's in Design/CS", "1-3 years", "Translate wireframes and Figma prototypes into pixel-perfect interactive web experiences."),
    ("Java Backend Developer", "Java Developer", "Java, Spring Boot, SQL, Hibernate, REST API", "Microservices, Docker, Git", "B.Tech/B.E in CS/IT", "1-3 years", "Build enterprise Java microservices using Spring Boot, JPA/Hibernate, and relational databases."),
    ("Enterprise Java Architect", "Java Developer", "Java, Spring Boot, Microservices, Kubernetes", "AWS, Redis, CI/CD", "Bachelor's/Master's in CS", "5+ years", "Lead system architecture for high-throughput distributed Java applications."),
    ("Junior Java Programmer", "Java Developer", "Java, OOP, SQL, Git, JDBC", "Spring Boot, Maven, HTML, CSS", "B.Tech/BCA/B.Sc in CS", "0-1 years", "Develop and maintain core Java modules, write unit tests, and debug backend logic."),
    ("Junior Software Engineer", "Software Developer", "Data Structures, Algorithms, OOP, Git, SQL", "Python, Java, C++, Linux", "B.Tech/B.E in CS/IT", "0-1 years", "Collaborate on software design, write maintainable code, debug issues, and participate in code reviews."),
    ("C++ Systems Software Developer", "Software Developer", "C++, Data Structures, Algorithms, Linux, OOP", "Python, Git, Multithreading", "B.Tech in CS/ECE", "1-3 years", "Develop high-performance system software, optimize memory usage, and maintain Linux builds."),
    ("Android Mobile Developer", "Software Developer", "Kotlin, Java, Android, REST API, Git", "OOP, Agile, SQLite", "B.Tech/BCA in CS", "1-3 years", "Develop native Android applications with clean architecture and smooth UI transitions."),
    ("iOS Swift Developer", "Software Developer", "Swift, iOS, REST API, Git", "OOP, Agile, SQLite", "Bachelor's in CS", "1-3 years", "Build responsive native iOS mobile applications and integrate cloud APIs."),
    ("DevOps Engineer", "DevOps Engineer", "Linux, Docker, Kubernetes, CI/CD, Git, AWS", "Terraform, Ansible, Jenkins", "B.Tech in CS/IT", "2-4 years", "Automate cloud infrastructure, manage Kubernetes clusters, and maintain CI/CD deployment pipelines."),
    ("Cloud Infrastructure Engineer", "DevOps Engineer", "AWS, Terraform, Linux, Docker", "Azure, GCP, Python, Kubernetes", "Bachelor's in CS/IT", "2-5 years", "Provision secure, highly available multi-region cloud environments using Infrastructure as Code."),
    ("Site Reliability Engineer (SRE)", "DevOps Engineer", "Linux, Python, Kubernetes, CI/CD", "AWS, Docker, Bash", "B.Tech in CS", "3-5 years", "Ensure system reliability, automate incident response, and optimize production latency."),
    ("Linux Systems Administrator", "DevOps Engineer", "Linux, Bash, Network Security, Git", "Docker, Ansible, AWS", "B.Tech/BCA/Diploma", "1-3 years", "Administer Ubuntu/RHEL servers, automate maintenance via Bash, and manage system security."),
    ("Cybersecurity Analyst", "Cybersecurity", "Network Security, SIEM, Firewalls, Linux", "Python, ISO 27001, Wireshark", "B.Tech in Cybersecurity/CS", "1-3 years", "Monitor security alerts, conduct vulnerability scans, and investigate potential security incidents."),
    ("Penetration Tester", "Cybersecurity", "Penetration Testing, Kali Linux, OWASP, Burp Suite", "Python, Network Security", "Bachelor's in CS/Security", "2-4 years", "Perform web application and network penetration tests to identify and remediate security flaws."),
    ("SOC Analyst Tier 1", "Cybersecurity", "SIEM, Network Security, Linux, Firewalls", "Wireshark, Python", "B.Tech in CS/Cybersecurity", "0-2 years", "Monitor real-time security dashboards, triage alerts, and escalate confirmed threats."),
    ("Information Security Auditor", "Cybersecurity", "ISO 27001, Network Security, Communication", "Linux, SIEM", "Bachelor's in IT/Security", "2-4 years", "Audit internal IT controls, assess compliance posture, and document remediation plans."),
    ("QA Automation Engineer", "Testing and QA", "Selenium, Python, Java, PyTest", "Postman, Jenkins, Git", "B.Tech/BCA in CS/IT", "1-3 years", "Design automated UI and API regression frameworks to ensure software release quality."),
    ("Manual QA Tester", "Testing and QA", "JIRA, Agile, SQL, Communication", "Postman, Selenium", "Bachelor's Degree", "0-2 years", "Execute test plans, document defects in JIRA, and verify functional requirements."),
    ("API & Performance QA Engineer", "Testing and QA", "Postman, Python, SQL, Linux", "Selenium, PyTest, Agile", "B.Tech in CS/IT", "2-4 years", "Execute API and performance tests to identify bottlenecks before releases."),
    ("Technical Recruiter", "HR", "Talent Acquisition, Recruiting, Communication", "HRIS, Onboarding", "BBA/MBA in HR", "1-3 years", "Source, screen, and hire software engineering and data science talent across technical roles."),
    ("HR Generalist", "HR", "Onboarding, Payroll, HRIS, Communication", "Talent Acquisition, Leadership", "BBA/MBA in HR", "2-4 years", "Manage employee lifecycle, onboarding programs, compliance, and workplace engagement."),
    ("HR People Analytics Specialist", "HR", "Excel, SQL, Data Visualization, Communication", "Python, Power BI, Tableau", "MBA in HR/Analytics", "1-3 years", "Analyze attrition trends, recruitment funnel efficiency, and employee engagement surveys."),
    ("Financial Analyst", "Finance", "Financial Modeling, Excel, Accounting, Valuation, Budgeting", "SQL, Power BI, Python", "B.Com/MBA in Finance", "1-3 years", "Build financial forecasts, analyze variance reports, and evaluate investment opportunities."),
    ("Corporate Accountant", "Finance", "Accounting, Tally, GST, Taxation, Excel", "Forecasting, Budgeting", "B.Com/CA Inter", "1-3 years", "Maintain general ledger, prepare balance sheets, and ensure tax compliance."),
    ("Quantitative Finance Analyst", "Finance", "Python, Statistics, Financial Modeling, SQL", "Pandas, NumPy, Forecasting", "B.Tech/M.Sc in Math/Finance", "1-3 years", "Develop quantitative pricing models and assess financial market risk."),
    ("Digital Marketing Specialist", "Marketing", "SEO, SEM, Google Ads, Social Media, Content Marketing", "Google Analytics, Excel", "BBA/MBA in Marketing", "1-3 years", "Execute paid acquisition campaigns, optimize organic search rankings, and track conversion ROI."),
    ("Content & Growth Marketer", "Marketing", "Content Marketing, SEO, Social Media, Google Analytics", "A/B Testing, Communication", "Bachelor's in Marketing/Media", "1-2 years", "Create compelling brand content, manage social channels, and drive organic user acquisition."),
    ("Performance Marketing Manager", "Marketing", "Google Ads, Google Analytics, Excel, SEO", "SQL, A/B Testing", "BBA/MBA", "2-4 years", "Scale paid user acquisition budgets while optimizing conversion metrics."),
    ("B2B SaaS Sales Executive", "Sales", "B2B Sales, Lead Generation, CRM, Negotiation, Communication", "Salesforce, Problem Solving", "BBA/MBA/Any Graduate", "1-3 years", "Drive software subscription revenue through outbound prospecting, demos, and deal closing."),
    ("Business Development Manager", "Sales", "Lead Generation, Negotiation, Communication, CRM", "B2B Sales, Leadership", "MBA/Bachelor's Degree", "2-5 years", "Identify new market opportunities, nurture enterprise accounts, and exceed quarterly revenue targets."),
    ("Enterprise Account Executive", "Sales", "B2B Sales, Negotiation, CRM, Salesforce", "Communication, Leadership", "Bachelor's/MBA", "3-6 years", "Manage complex multi-stakeholder enterprise sales cycles from discovery to closing."),
    ("Database Administrator (DBA)", "Software Developer", "SQL, PostgreSQL, MySQL, Oracle, Linux", "ETL, Data Warehousing, Python", "B.Tech/BCA in CS/IT", "2-4 years", "Manage database availability, optimize slow SQL queries, and implement automated backup strategies."),
    ("ETL Data Developer", "Data Analyst", "SQL, ETL, Python, Data Warehousing", "Snowflake, AWS, Airflow", "B.Tech in CS/IT", "2-4 years", "Design extract-transform-load workflows to consolidate enterprise data sources."),
    ("Technical Support Engineer", "Software Developer", "SQL, Linux, REST API, Communication", "Python, Problem Solving", "B.Tech/BCA/B.Sc", "0-2 years", "Diagnose customer software issues, inspect logs, and collaborate with engineering teams."),
]

def generate_job_descriptions(output_path: str = "datasets/job_descriptions.csv") -> pd.DataFrame:
    columns = ["Job_Title", "Job_Category", "Required_Skills", "Preferred_Skills", "Education", "Experience", "Job_Description"]
    df = pd.DataFrame(SAMPLE_JOBS, columns=columns)
    df.to_csv(output_path, index=False)
    print(f"[OK] Generated {len(df)} sample job descriptions in '{output_path}'.")
    return df

def validate_datasets(resume_csv: str = "datasets/UpdatedResumeDataSet.csv", jobs_csv: str = "datasets/job_descriptions.csv") -> dict:
    report = {"resume_dataset_valid": False, "jobs_dataset_valid": False, "errors": []}
    if not os.path.exists(resume_csv):
        report["errors"].append(f"Missing '{resume_csv}'. Please place UpdatedResumeDataSet.csv in 'datasets/'.")
    else:
        try:
            rdf = pd.read_csv(resume_csv)
            if not {"Resume", "Category"}.issubset(set(rdf.columns)):
                report["errors"].append(f"'{resume_csv}' must contain Resume and Category columns.")
            else:
                report["resume_dataset_valid"] = True
                report["resume_rows"] = len(rdf)
                report["resume_categories"] = sorted(rdf["Category"].dropna().unique().tolist())
        except Exception as e:
            report["errors"].append(f"Error reading '{resume_csv}': {e}")

    if not os.path.exists(jobs_csv):
        report["errors"].append(f"Missing '{jobs_csv}'. Run 'python dataset_generator.py'.")
    else:
        try:
            jdf = pd.read_csv(jobs_csv)
            req_jcols = {"Job_Title", "Job_Category", "Required_Skills", "Preferred_Skills", "Education", "Experience", "Job_Description"}
            if not req_jcols.issubset(set(jdf.columns)):
                report["errors"].append(f"'{jobs_csv}' missing columns: {req_jcols - set(jdf.columns)}")
            elif len(jdf) < 50:
                report["errors"].append(f"'{jobs_csv}' has only {len(jdf)} rows.")
            else:
                report["jobs_dataset_valid"] = True
                report["job_rows"] = len(jdf)
        except Exception as e:
            report["errors"].append(f"Error reading '{jobs_csv}': {e}")
    return report

if __name__ == "__main__":
    generate_job_descriptions()
    print("Validation Report:", validate_datasets())
