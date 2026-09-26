import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

my_api_key = os.getenv("GROQ_API_KEY")

if my_api_key:
    print("API key is loaded")
    print(f"API key length is {len(my_api_key)}")
else:
    raise ValueError("API key is not working")

client = Groq(api_key=my_api_key)

model = "openai/gpt-oss-20b"

role = "user"

prompt1 = "Hi"
prompt2 = "Write me a 100-word paragraph about machine learning."
prompt3 = "Write me a German sentence containing 10 words."

prompts = [prompt1, prompt2, prompt3]

for prompt in prompts:
    message = {
        "role": role,
        "content": prompt
    }

    messages = [message]

    response = client.chat.completions.create(
        model=model,
        messages=messages
    )

    usage = response.usage

    print(f"""
Prompt: {prompt}
Prompt Tokens -> {usage.prompt_tokens}
Completion Tokens -> {usage.completion_tokens}
Total Tokens -> {usage.total_tokens}
""")