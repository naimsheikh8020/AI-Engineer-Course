import os 
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

# Load environment variables from .env file
load_dotenv()

my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
  raise ValueError('Api key is not working')

client = Groq(api_key=my_api_key)

model = "openai/gpt-oss-20b"
# model = "qwen/qwen3.8-27b"

role = "user"

# prompt = "I Love you Baby!"
prompt = "Suggest a brand name for my resturent which is in bangladesh"


# message_system = {
#     "role": "system",
#     "content": "You are my strict manager. Keep all conversations professional."
# }

message_system = {
    "role": "system",
    "content": "You are a brand manage who suggest a name for brand and the name should be one word."
}


message = {
  "role": role,
  "content": prompt
}

messages = [message_system, message]

response = client.chat.completions.create(
    model=model,
    messages=messages,
    temperature=2
)

print(response.choices[0].message.content)