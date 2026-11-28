
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

def generate_answer(context, question):

    prompt = f"""
    You are a helpful PDF assistant.

    Answer the user's question using ONLY the
    information provided in the PDF context.

    If the answer is not available in the context,
    say: "The answer is not available in the PDF."

    PDF Context:
    {context}

    User Question:
    {question}

    Answer:
    """

    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=prompt
    )

    return response.text
