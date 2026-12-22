import os
import json
import pymupdf

from groq import Groq
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import List


load_dotenv()

my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("GROQ_API_KEY not found")

print("API KEY LOADED")


# -------------------------
# Resume Schema
# -------------------------

class Resume(BaseModel):
    years_of_experience: float
    skills: List[str]

    programming_languages: List[str]
    frameworks: List[str]
    databases: List[str]
    tools: List[str]

    job_titles: List[str]
    industries: List[str]

    education: str
    certifications: List[str]
    languages: List[str]

    responsibilities: List[str]
    achievements: List[str]
    projects: List[str]


# -------------------------
# Read Resume PDF
# -------------------------

doc = pymupdf.open("Naim_Sheikh_Resume.pdf")

resume_text = ""

for page in doc:
    resume_text += page.get_text()

doc.close()


# -------------------------
# Create LLM
# -------------------------

client = Groq(api_key=my_api_key)

resume_schema = Resume.model_json_schema()


# -------------------------
# Extract Resume
# -------------------------

system_prompt = f"""
You are a resume information extraction system.

Extract information from the resume and return ONLY valid JSON.

The JSON must follow this schema:

{json.dumps(resume_schema, indent=2)}

If information is not available:
- use [] for list fields
- use 0 for years_of_experience
- use "" for education

Calculate total professional experience using the current date.
Return experience in decimal years.

Do not add any fields outside the schema.
"""


messages = [
    {
        "role": "system",
        "content": system_prompt
    },
    {
        "role": "user",
        "content": resume_text
    }
]


response = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=messages,
    temperature=0,
    response_format={"type": "json_object"}
)


raw_output = response.choices[0].message.content

print("\nRESUME DATA:")
print(raw_output)


# -------------------------
# Convert JSON → Pydantic
# -------------------------

resume_data = Resume.model_validate_json(raw_output)


# -------------------------
# JOB DESCRIPTION
# -------------------------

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

"""


# -------------------------
# MATCH RESUME WITH JOB
# -------------------------

match_prompt = f"""
Compare this resume with the following job description.

Give a match percentage from 0 to 100.

Consider:
- Experience
- Skills
- Technologies
- Responsibilities
- Job role

Return ONLY valid JSON in this format:

{{
    "match_percentage": 0,
    "matched_skills": [],
    "missing_skills": [],
    "reason": ""
}}

RESUME:

{resume_data.model_dump_json(indent=2)}


JOB DESCRIPTION:

{job_description}
"""


match_response = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[
        {
            "role": "user",
            "content": match_prompt
        }
    ],
    temperature=0,
    response_format={"type": "json_object"}
)


match_result = match_response.choices[0].message.content


print("\nMATCH RESULT:")
# -------------------------
# Display Match Result
# -------------------------

result = json.loads(match_result)

print("\n")
print("┌─────────────────────────────────────┐")
print(f"│          {result['match_percentage']}% Match{' ' * (25 - len(str(result['match_percentage'])))}│")
print(f"│      {result.get('role', 'Job Match'):<31}│")
print("├─────────────────────────────────────┤")

# Matched skills
for skill in result.get("matched_skills", []):
    print(f"│ ✓ {skill:<33}│")

print("├─────────────────────────────────────┤")

# Missing skills
print("│ Missing                              │")

for skill in result.get("missing_skills", []):
    print(f"│ • {skill:<33}│")

print("├─────────────────────────────────────┤")

# Strengths
print("│ Strengths                           │")

for strength in result.get("strengths", []):
    print(f"│ • {strength:<33}│")

print("└─────────────────────────────────────┘")