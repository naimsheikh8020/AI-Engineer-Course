import os 
from dotenv import load_dotenv
from groq import Groq

load_dotenv();

myapikey =os.getenv("GROQ_API_KEY")


if not myapikey:
  raise ValueError("Api not found")

print("API Loaded")


client = Groq(api_key = myapikey);
model = "openai/gpt-oss-120b"

message = {
  "role": "user",
  "content" : "Germany Captial Name?"
}

messages = [message]

response = client.chat.completions.create(
    model=model,
    messages=messages
)

print(response.choices[0].message.content)
