
import os
import json

from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel
from typing import Optional


# 1. Load API key
load_dotenv()

my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("API key not found")

print("API key loaded")


# 2. Initialize Groq
client = Groq(api_key=my_api_key)

model = "openai/gpt-oss-20b"


# 3. Create Pydantic model
class PatientInfo(BaseModel):
    name: str
    age: int
    weight_kg: float
    married: bool
    allergies: list[str]
    phone: Optional[str] = None
    symptoms: list[str]


# 4. Generate JSON schema
schema = PatientInfo.model_json_schema()


# 5. System prompt
systemPrompt = f"""
You are a Patient Information Extractor.

Extract the following information:
- Name
- Age
- Weight in kg
- Married status
- Allergies
- Phone number
- Symptoms

Rules:
- Never invent information.
- Return valid JSON.
- Use null for missing optional information.
- Use empty lists if no allergies or symptoms are mentioned.

Follow this JSON schema:
{schema}
"""


# 6. User input
prompt = """
My name is John Smith. I am 32 years old.
My weight is 75 kg. I am married.
I have allergies to peanuts and dust.
My phone number is 01712345678.
I sometimes experience headaches.
"""


# 7. Create messages
messages = [
    {
        "role": "system",
        "content": systemPrompt
    },
    {
        "role": "user",
        "content": prompt
    }
]


# 8. Call Groq API
response = client.chat.completions.create(
    model=model,
    messages=messages,
    response_format={"type": "json_object"}
)


# 9. Get LLM response
result = response.choices[0].message.content

print("\nRaw LLM Response:")
print(result)


# 10. Convert JSON string to Python dictionary
data = json.loads(result)


# 11. Validate using Pydantic
patient = PatientInfo.model_validate(data)


# 12. Print validated output
print("\nValidated Patient Information:")
print(patient.model_dump_json(indent=2))
