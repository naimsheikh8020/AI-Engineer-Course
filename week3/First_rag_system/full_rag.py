
import os
from dotenv import load_dotenv
from groq import Groq
import numpy as np
from sentence_transformers import SentenceTransformer


# 1. Load environment variables
load_dotenv()

my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError(
        "GROQ_API_KEY environment variable is not set. "
        "Please set it in your .env file."
    )

client = Groq(api_key=my_api_key)


# 2. Load embedding model
# BGE-base produces 768-dimensional embeddings
model = SentenceTransformer("BAAI/bge-base-en-v1.5")

groqModel = "openai/gpt-oss-20b"


# 3. Documents
documents = [
    "Employees receive 24 days of paid leave per year.",

    "Employees work from the office on Tuesday, Wednesday and Thursday. "
    "Monday and Friday are optional work-from-home days.",

    "Employees receive Rs 3000 per month for gym reimbursement.",

    "Employees can claim Rs 2000 per month for home internet.",

    "Employees have a 90 day notice period."
]


# 4. Generate document embeddings
documents_embeddings = model.encode(
    documents,
    normalize_embeddings=True
)


# 5. Cosine similarity
def cosine_similarity(a, b):
    return np.dot(a, b)


# 6. Retrieve relevant document
def retrieve(qembedding):

    scores = []

    for i, document_embedding in enumerate(documents_embeddings):

        score = cosine_similarity(
            qembedding,
            document_embedding
        )

        scores.append((float(score), documents[i]))

    scores.sort(key=lambda x: x[0], reverse=True)

    for score, document in scores:
        print(f"Similarity: {score:.4f} | {document}")

    return scores[0]


# 7. Ask LLM
def ask_llm(question, context):

    sys_prompt = f"""
    Answer in one line only.

    Answer only based on this context:

    {context}

    Do not hallucinate.
    If the answer is not available in the context,
    say "I don't have that information."
    """

    messages = [
        {
            "role": "system",
            "content": sys_prompt
        },
        {
            "role": "user",
            "content": question
        }
    ]

    response = client.chat.completions.create(
        model=groqModel,
        messages=messages,
        temperature=0
    )

    answer = response.choices[0].message.content

    return answer


# 8. User query
query = "How many days can I take off?"


# 9. Generate query embedding
qembedding = model.encode(
    query,
    normalize_embeddings=True
)


# 10. Retrieve document
score, context = retrieve(qembedding)


# 11. Generate answer
answer = ask_llm(query, context)


# 12. Print result
print("\nSimilarity:", round(score, 4))
print("Retrieved Context:", context)
print("AI Answer:", answer)
