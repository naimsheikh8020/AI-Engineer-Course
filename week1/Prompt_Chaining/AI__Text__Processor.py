
import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

model = "openai/gpt-oss-20b"


# Prompt 1: Summarize text
def summarize_text(text):

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "You are a text summarizer. Summarize the given text in 2 sentences."
            },
            {
                "role": "user",
                "content": text
            }
        ]
    )

    return response.choices[0].message.content


# Prompt 2: Translate summary
def translate_text(summary):

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "Translate the given text into German. Keep it simple."
            },
            {
                "role": "user",
                "content": summary
            }
        ]
    )

    return response.choices[0].message.content


# Main program
text = """
Artificial Intelligence is changing the world.
It helps businesses automate tasks, analyze data,
improve customer service, and make better decisions.
Many companies are investing in AI technology.
"""

# First prompt
summary = summarize_text(text)

print("\nSummary:")
print(summary)

# Second prompt receives the first prompt's output
german_translation = translate_text(summary)

print("\nGerman Translation:")
print(german_translation)
