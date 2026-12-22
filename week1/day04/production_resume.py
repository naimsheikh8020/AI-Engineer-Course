import os
import json
import pymupdf

from groq import Groq
from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError
from typing import List


# =========================================================
# 1. LOAD ENVIRONMENT
# =========================================================

load_dotenv()

my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("GROQ_API_KEY not found")

print("API KEY LOADED")


# =========================================================
# 2. MATCH RESULT SCHEMA
# =========================================================

class MatchResult(BaseModel):
    match_percentage: float
    role: str

    matched_skills: List[str]
    missing_skills: List[str]

    strengths: List[str]
    gaps: List[str]

    reason: str


# =========================================================
# 3. READ RESUME PDF
# =========================================================

pdf_path = "Naim_Sheikh_Resume.pdf"

doc = pymupdf.open(pdf_path)

resume_text = ""

for page in doc:
    resume_text += page.get_text()
    resume_text += "\n"

doc.close()


if not resume_text.strip():
    raise ValueError("Could not extract any text from the PDF")


# =========================================================
# 4. JOB DESCRIPTION
# =========================================================

job_description = """
Frontend Developer

We are looking for a Frontend Developer with:

- 2+ years of experience
- React.js
- TypeScript
- Next.js
- Tailwind CSS
- Redux or Zustand
- REST APIs
- Git
- Responsive web development
- Good communication skills

Responsibilities:

- Build responsive web applications using React and Next.js.
- Develop reusable and maintainable components.
- Integrate REST APIs.
- Manage application state.
- Convert Figma designs into production-ready interfaces.
- Optimize frontend application performance.
"""


# =========================================================
# 5. GROQ CLIENT
# =========================================================

client = Groq(api_key=my_api_key)

model = "openai/gpt-oss-20b"


# =========================================================
# 6. PROMPT
# =========================================================

prompt = f"""
You are a professional resume-to-job matching system.

Read the candidate's resume and compare it with the job description.

Your task is to determine how closely the candidate matches the job.

Return ONLY ONE valid JSON object.

Use exactly this structure:

{{
    "match_percentage": 0,
    "role": "Frontend Developer",
    "matched_skills": [],
    "missing_skills": [],
    "strengths": [],
    "gaps": [],
    "reason": ""
}}

Rules:

1. match_percentage must be a number between 0 and 100.

2. role must contain the job title from the job description.

3. matched_skills must contain important skills or technologies
   that are required by the job and are clearly present in the resume.

4. missing_skills must contain important requirements from the job
   that are not clearly present in the resume.

5. strengths should contain the candidate's strongest matching areas.

6. gaps should contain important weaknesses or missing requirements.

7. reason should briefly explain why the candidate received the
   match percentage.

8. Do not invent information.

9. Do not assume the candidate has a skill that is not supported
   by the resume.

10. Compare the candidate's actual experience with the required
    experience.

11. Consider semantic similarity.
    For example, Redux Toolkit satisfies a requirement for Redux.

12. Return exactly ONE JSON object.

13. Do NOT return the JSON schema.

14. Do NOT return markdown.

15. Do NOT use ```json.

CANDIDATE RESUME:
-----------------

{resume_text}


JOB DESCRIPTION:
----------------

{job_description}
"""


# =========================================================
# 7. ONE GROQ API CALL
# =========================================================

response = client.chat.completions.create(
    model=model,
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ],
    temperature=0,
    response_format={
        "type": "json_object"
    }
)


# =========================================================
# 8. GET LLM RESPONSE
# =========================================================

raw_result = response.choices[0].message.content


if not raw_result:
    raise ValueError("LLM returned an empty response")


print("\nRAW LLM RESULT:")
print(raw_result)


# =========================================================
# 9. VALIDATE WITH PYDANTIC
# =========================================================

try:

    match_result = MatchResult.model_validate_json(
        raw_result
    )

except ValidationError as error:

    print("\nPydantic validation failed:")
    print(error)

    print("\nRaw response:")
    print(repr(raw_result))

    raise


# =========================================================
# 10. DISPLAY RESULT
# =========================================================

print("\n")

print("┌─────────────────────────────────────┐")

match_text = f"{match_result.match_percentage:g}% Match"

print(
    f"│ {match_text:^35} │"
)

print(
    f"│ {match_result.role:^35} │"
)

print("├─────────────────────────────────────┤")


# Matched skills

for skill in match_result.matched_skills:

    print(
        f"│ ✓ {skill:<35} │"
    )


print("├─────────────────────────────────────┤")


# Missing skills

print(
    f"│ {'Missing':<35} │"
)

for skill in match_result.missing_skills:

    print(
        f"│ • {skill:<35} │"
    )


print("├─────────────────────────────────────┤")


# Strengths

print(
    f"│ {'Strengths':<35} │"
)

for strength in match_result.strengths:

    print(
        f"│ • {strength:<35} │"
    )


print("├─────────────────────────────────────┤")


# Gaps

print(
    f"│ {'Gaps':<35} │"
)

for gap in match_result.gaps:

    print(
        f"│ • {gap:<35} │"
    )


print("└─────────────────────────────────────┘")


# =========================================================
# 11. REASON
# =========================================================

print("\nReason:")
print(match_result.reason)


# =========================================================
# 12. FINAL STRUCTURED DATA
# =========================================================

print("\nFinal JSON:")

print(
    match_result.model_dump_json(
        indent=2
    )
)