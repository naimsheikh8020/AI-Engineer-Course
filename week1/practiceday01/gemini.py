
import os
from google import genai
from dotenv import load_dotenv

load_dotenv()

my_api_key = os.getenv("GEMINI_API_KEY")

if not my_api_key:
    raise ValueError("Gemini API key not found")

print("API key loaded")

client = genai.Client(api_key=my_api_key)

model = "gemini-3.5-flash-lite"

prompt = "Do you know Dhaka?"

response = client.models.generate_content(
    model=model,
    contents=prompt
)

print(response.text)

client.close()
