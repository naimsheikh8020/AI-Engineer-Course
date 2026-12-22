
import os
from dotenv import load_dotenv
from groq import Groq
from google import genai

load_dotenv()

# API keys
groq_key = os.getenv("GROQ_API_KEY")
gemini_key = os.getenv("GEMINI_API_KEY")

if not groq_key or not gemini_key:
    raise ValueError("API keys are missing")

# Initialize clients
groq_client = Groq(api_key=groq_key)
gemini_client = genai.Client(api_key=gemini_key)

# Models
GROQ_MODEL = "openai/gpt-oss-120b"
GEMINI_MODEL = "gemini-3.5-flash-lite"


# Groq function
def ask_groq(prompt):

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.choices[0].message.content


# Gemini function
def ask_gemini(prompt):

    response = gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )

    return response.text


# Main debate system
def ai_debate(question):

    print("\n🤖 GROQ IS THINKING...\n")

    # Round 1: Groq gives initial answer
    groq_answer = ask_groq(question)

    print("GROQ INITIAL ANSWER:")
    print(groq_answer)


    print("\n🔵 GEMINI IS REVIEWING GROQ...\n")

    # Round 2: Gemini critiques Groq
    gemini_review = ask_gemini(f"""
    You are an independent AI reviewer.

    User question:
    {question}

    Groq's answer:
    {groq_answer}

    Review the answer critically.

    Identify:
    1. Incorrect information
    2. Missing information
    3. Weak arguments
    4. How to improve the answer

    Do not agree just to be polite.
    """)

    print("GEMINI REVIEW:")
    print(gemini_review)


    print("\n🟢 GROQ IS RESPONDING TO GEMINI...\n")

    # Round 3: Groq improves its answer
    groq_revision = ask_groq(f"""
    You previously answered this question:

    {question}

    Your original answer:
    {groq_answer}

    Gemini reviewed your answer:
    {gemini_review}

    Consider Gemini's criticism carefully.
    Correct mistakes where necessary.
    Disagree where Gemini is incorrect.

    Give your improved answer.
    """)

    print("GROQ REVISED ANSWER:")
    print(groq_revision)


    print("\n🔵 GEMINI IS PREPARING FINAL ANSWER...\n")

    # Round 4: Gemini synthesizes
    final_answer = ask_gemini(f"""
    You are the final AI response generator.

    User question:
    {question}

    Groq's original answer:
    {groq_answer}

    Your review:
    {gemini_review}

    Groq's revised answer:
    {groq_revision}

    Produce the best possible final answer.

    Rules:
    - Prioritize factual accuracy.
    - Correct mistakes from both models.
    - Do not blindly agree with either model.
    - Explain uncertainty when necessary.
    - Avoid unnecessary repetition.
    """)

    print("\n" + "=" * 60)
    print("FINAL COMBINED AI ANSWER")
    print("=" * 60)

    print(final_answer)

    return final_answer


# Run the application
try:

    user_question = input("\nAsk your AI: ")

    ai_debate(user_question)

finally:

    groq_client.close()
    gemini_client.close()
