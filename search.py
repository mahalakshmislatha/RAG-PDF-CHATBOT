
import faiss
import numpy as np
import pickle
from sentence_transformers import SentenceTransformer

# Step 1: Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Step 2: Load FAISS database
index = faiss.read_index("faiss_index.bin")

# Step 3: Load PDF chunks
with open("chunks.pkl", "rb") as file:
    chunks = pickle.load(file)

# Step 4: Get user question
question = input("Ask your question: ")

# Step 5: Convert question into vector
question_vector = model.encode([question])

question_vector = np.array(question_vector).astype("float32")

# Step 6: Search relevant chunks
distances, indices = index.search(question_vector, k=3)

# Step 7: Display results
print("\nRelevant PDF Content:\n")

for i in indices[0]:
    if i != -1:
        print(chunks[i])
        print("-------------------")
