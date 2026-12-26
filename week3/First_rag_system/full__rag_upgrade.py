
import os
import numpy as np

from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer


# 1. Load API key
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env")

client = Groq(api_key=api_key)


# 2. Load models
embedding_model = SentenceTransformer("BAAI/bge-base-en-v1.5")

groq_model = "openai/gpt-oss-20b"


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
document_embeddings = embedding_model.encode(
    documents,
    normalize_embeddings=True
)


# 5. Retrieve relevant documents
def retrieve(query, top_k=3):

    query_embedding = embedding_model.encode(
        query,
        normalize_embeddings=True
    )

    scores = np.dot(
        document_embeddings,
        query_embedding
    )

    results = []

    for i, score in enumerate(scores):
        results.append((float(score), documents[i]))

    results.sort(
        key=lambda x: x[0],
        reverse=True
    )

    for score, document in results:
        print(f"Similarity: {score:.4f} | {document}")

    return results[:top_k]


# 6. Ask LLM
def ask_llm(question, context):

    system_prompt = f"""
    You are a helpful HR assistant.

    Answer the question using only the context below.

    Context:
    {context}

    Rules:
    - Do not hallucinate.
    - Do not use outside information.
    - If the answer is unavailable, say:
      I don't have that information.
    - Keep your answer short.
    """

    response = client.chat.completions.create(
        model=groq_model,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": question
            }
        ],
        temperature=0
    )

    return response.choices[0].message.content


# 7. Main RAG function
def run_rag(query):

    print("\nUser Question:", query)

    # Retrieve top 3 documents
    results = retrieve(query, top_k=3)

    # Filter relevant documents
    threshold = 0.45

    relevant_documents = [
        document
        for score, document in results
        if score >= threshold
    ]

    if not relevant_documents:
        print("\nAnswer: I don't have that information.")
        return

    # Prepare context
    context = "\n".join(relevant_documents)

    # Generate answer using one API call
    answer = ask_llm(query, context)

    print("\nRetrieved Context:")
    print(context)

    print("\nAI Answer:")
    print(answer)


# 8. Run
query = "How many vation days do I get?"

run_rag(query)
