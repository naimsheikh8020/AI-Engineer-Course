import os
from dotenv import load_dotenv
from groq import Groq
import numpy as np
from sentence_transformers import SentenceTransformer


def consine_similarity(a,b):
  return np.dot(a,b)/ (
    np.linalg.norm(a) * np.linalg.norm(b)
  )


model = SentenceTransformer("all-MiniLM-L6-v2") #384

text = "Machine Learning is fun."

embedding = model.encode(text)

# print(embedding.shape)
# print(embedding[:10])


t1 = "There are 24 paid leaves"
t2 = "there are 24 paid vactions"

v1 = model.encode(t1, normalize_embeddings=True)
v2 = model.encode(t2, normalize_embeddings=True)

similarity = np.dot(v1, v2)

print(similarity)














# load_dotenv()

# my_api_key = os.getenv("GROQ_API_KEY")

# if not my_api_key:
#     raise ValueError(
#         "GROQ_API_KEY environment variable is not set. "
#         "Please set it in your .env file."
#     )
# print("API Key loaded successfully.")
# client = Groq(api_key=my_api_key)

# model = "openai/gpt-oss-20b"