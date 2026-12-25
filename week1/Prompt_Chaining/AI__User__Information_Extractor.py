
import os
import json

from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, Field, ConfigDict


# 1. Setup
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")

client = Groq(api_key=api_key)
model = "openai/gpt-oss-20b"


# 2. Pydantic Model
class UserInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    age: int | None
    profession: str | None
    hobbies: list[str]
    interests: list[str]
    personality: list[str]
    goals: list[str]


# 3. Generate JSON Schema
schema = UserInfo.model_json_schema()

response_format = {
    "type": "json_schema",
    "json_schema": {
        "name": "user_info",
        "strict": True,
        "schema": schema
    }
}


# 4. User Input
user_prompt = """
My name is David. I am 26 years old.
I am a full-stack developer.

I love programming, AI, and technology.
My hobbies are traveling, music, and reading.

I am ambitious, curious, and hardworking.
My goal is to build a successful technology company.
"""


# 5. First LLM Call: Extract Structured Information
response = client.chat.completions.create(
    model=model,
    messages=[
        {
            "role": "system",
            "content": """
            Extract personal information from the user's message.

            Never invent information.
            Use null for missing age or profession.
            Use empty lists for missing hobbies, interests,
            personality, or goals.

            Return information matching the JSON schema.
            """
        },
        {
            "role": "user",
            "content": user_prompt
        }
    ],
    response_format=response_format,
    temperature=0
)


# 6. Pydantic Validation
data = json.loads(response.choices[0].message.content)

user = UserInfo.model_validate(data)

print("\nExtracted User Information:")
print(user.model_dump_json(indent=2))


# 7. Second LLM Call: Prompt Chaining with Streaming
poem_response = client.chat.completions.create(
    model=model,
    messages=[
        {
            "role": "system",
            "content": """
            You are a creative and talented poet.

            Generate a beautiful personalized poem
            based on the user's information.

            Include their hobbies, interests, personality,
            and goals.

            Give the poem a suitable title.
            Make it meaningful, emotional, and inspiring.
            """
        },
        {
            "role": "user",
            "content": user.model_dump_json()
        }
    ],
    temperature=0.8,
    stream=True
)


# 8. Final Output: Streaming Response
print("\n" + "=" * 50)
print("PERSONALIZED POEM")
print("=" * 50 + "\n")

for chunk in poem_response:
    content = chunk.choices[0].delta.content

    if content:
        print(content, end="", flush=True)

print("\n")
