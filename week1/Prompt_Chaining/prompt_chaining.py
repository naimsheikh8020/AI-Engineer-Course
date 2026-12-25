
import os
import json
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, ValidationError


# ==========================================
# 1. CONFIGURATION
# ==========================================

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env")

client = Groq(api_key=api_key)

model = "openai/gpt-oss-20b"

REPORTS_FOLDER = Path(__file__).parent / "reports"


# ==========================================
# 2. PYDANTIC MODEL
# ==========================================

class BugReport(BaseModel):
    filename: str
    title: str
    problem: str
    category: str
    severity: str
    reason: str


# ==========================================
# 3. READ TEXT FILES
# ==========================================

def read_reports():

    reports = []

    files = sorted(REPORTS_FOLDER.glob("*.txt"))

    for file in files:

        content = file.read_text(encoding="utf-8")

        reports.append({
            "filename": file.name,
            "content": content
        })

    return reports


# ==========================================
# 4. PROMPT 1: BUG ANALYSIS
# ==========================================

def analyze_bug(report):

    system_prompt = """
    You are an experienced software bug analyst.

    Analyze the provided bug report and extract the information.

    Return a JSON object with EXACTLY these fields:

    {
        "title": "Short bug title",
        "problem": "Main problem description",
        "category": "Bug category",
        "severity": "Bug severity",
        "reason": "Reason for the severity"
    }

    Allowed categories:
    - Security
    - Performance
    - Payment
    - Authentication
    - UI
    - Other

    Allowed severity:
    - Critical
    - High
    - Medium
    - Low

    Rules:
    - Never invent information.
    - Use only the provided bug report.
    - Do not omit any required JSON fields.
    - Use the exact field names provided above.
    - Return valid JSON only.
    """

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": f"""
                Filename: {report["filename"]}

                Bug Report:
                {report["content"]}
                """
            }
        ],
        response_format={"type": "json_object"},
        temperature=0
    )

    result = response.choices[0].message.content

    if not result:
        raise ValueError("LLM returned an empty response")

    data = json.loads(result)

    # Debug: inspect the actual LLM output
    print("\nLLM RESPONSE:")
    print(json.dumps(data, indent=2))

    # Validate using Pydantic
    bug = BugReport(
        filename=report["filename"],
        **data
    )

    return bug


# ==========================================
# 5. PROMPT 2: FINAL BUG RANKING
# ==========================================

def generate_final_report(bugs):

    bug_data = [
        bug.model_dump()
        for bug in bugs
    ]

    system_prompt = """
    You are a senior software engineering manager.

    Your job is to analyze software bug reports
    and identify the 3 most important bugs to fix.

    Consider:
    1. Security risks
    2. Financial damage
    3. Number of affected users
    4. Application availability
    5. Business impact

    Return a valid JSON object with this structure:

    {
        "total_bugs": 10,
        "top_3_bugs": [
            {
                "filename": "report_01.txt",
                "title": "Bug title",
                "severity": "Critical",
                "reason": "Why developers should fix it first"
            }
        ],
        "overall_summary": "Summary of all bug reports"
    }

    Rules:
    - Select exactly 3 bugs when at least 3 are provided.
    - Never invent information.
    - Use only the supplied bug analysis.
    - Rank bugs based on their actual impact.
    - Return valid JSON only.
    """

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": json.dumps(bug_data, indent=2)
            }
        ],
        response_format={"type": "json_object"},
        temperature=0
    )

    result = response.choices[0].message.content

    if not result:
        raise ValueError("LLM returned an empty final report")

    return json.loads(result)


# ==========================================
# 6. MAIN APPLICATION
# ==========================================

def main():

    reports = read_reports()

    if not reports:
        print("No TXT files found in reports folder.")
        return

    print(f"Found {len(reports)} bug reports.")

    analyzed_bugs = []

    # Analyze each report
    for report in reports:

        print("\n" + "=" * 50)
        print(f"Analyzing: {report['filename']}")
        print("=" * 50)

        try:
            bug = analyze_bug(report)

            analyzed_bugs.append(bug)

            print("\nVALIDATED BUG REPORT:")
            print(bug.model_dump_json(indent=2))

        except (json.JSONDecodeError, ValidationError, ValueError) as error:

            print(f"\nFailed to analyze {report['filename']}: {error}")

        except Exception as error:

            print(f"\nUnexpected error: {error}")

    if not analyzed_bugs:
        print("No bug reports were successfully analyzed.")
        return

    print("\n" + "=" * 50)
    print("GENERATING FINAL REPORT")
    print("=" * 50)

    try:

        final_report = generate_final_report(analyzed_bugs)

        output_path = Path(__file__).parent / "final_report.json"

        output_path.write_text(
            json.dumps(final_report, indent=2),
            encoding="utf-8"
        )

        print("\nFINAL REPORT:")
        print(json.dumps(final_report, indent=2))

        print(f"\nReport saved successfully: {output_path}")

    except Exception as error:

        print(f"Failed to generate final report: {error}")


# ==========================================
# 7. APPLICATION ENTRY POINT
# ==========================================

if __name__ == "__main__":
    main()
