
from pdf_reader import extract_text
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Step 1: Extract PDF text
text = extract_text("sample.pdf")

# Step 2: Create text splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=50
)

# Step 3: Split text
chunks = splitter.split_text(text)

# Step 4: Display chunks
print("Total chunks:", len(chunks))

for i, chunk in enumerate(chunks):
    print(f"\n--- CHUNK {i+1} ---")
    print(chunk)
