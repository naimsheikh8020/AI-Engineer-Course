import os 
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel
from typing import Optional
import json

load_dotenv()

my_api_key= os.getenv("GROQ_API_KEY")

if not my_api_key:
  raise ValueError("Api key not found")

print("Api key loaded")


client = Groq(api_key=my_api_key)

model = "openai/gpt-oss-20b"

class PatientInfo(BaseModel):
  name: str
  age: int
  weight_kg: float
  married: bool
  allergies: list[str]
  phone: Optional[str] = None
  symptoms: list[str]

schema = PatientInfo.model_json_schema()
response = {"type": "json-object"}


systemPrompt = f"""
You are a Patient Information Extractor your job is find the name, age weight, married or not, allergies, phone number and sysmptoms extract from a paragrph and return like {schema}.
"""

system_message = {
  "role": "system", 
  "content": systemPrompt
}


prompt = "My name is John Smith. I am 32 years old.My weight is 75 kg. I am married.I have allergies to peanuts and dust.My phone number is 01712345678.I sometimes experience headaches."

message = {
  "role": "user",
  "content" : prompt
}

messages = [system_message, message]

response = client.chat.completions.create( model=model,
    messages=messages)

print(response.choices[0].message.content)
