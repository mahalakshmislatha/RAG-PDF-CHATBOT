
import faiss
import numpy as np
import pickle

from embeddings import chunks, embeddings

# Convert embeddings into NumPy array
vectors = np.array(embeddings).astype("float32")

# Get vector dimensions
dimension = vectors.shape[1]

# Create FAISS database
index = faiss.IndexFlatL2(dimension)

# Add vectors
index.add(vectors)

# Save database
faiss.write_index(index, "faiss_index.bin")

# Save text chunks
with open("chunks.pkl", "wb") as file:
    pickle.dump(chunks, file)

print("Total vectors:", index.ntotal)
print("FAISS database created successfully!")
