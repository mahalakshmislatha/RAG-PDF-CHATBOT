import ollama

def generate_answer(context, question):

    prompt = f"""
    You are a helpful PDF assistant.

    Answer the question using ONLY the
    information given in the context.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    response = ollama.chat(
        model="llama3.2:1b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"]