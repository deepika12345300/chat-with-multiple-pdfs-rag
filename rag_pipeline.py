
import os
from dotenv import load_dotenv
import streamlit as st

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI


# Load API key from .env file
load_dotenv()

try:
    GOOGLE_API_KEY = st.secrets["GOOGLE_API_KEY"]
except (KeyError, FileNotFoundError):
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")


# Check API key
if not GOOGLE_API_KEY:
    raise ValueError(
        "GOOGLE_API_KEY not found. Please check your .env file."
    )


# Embedding model
# Use the same model that was used to create the vector database
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# Load existing ChromaDB vector database
def load_vectorstore():

    vectorstore = Chroma(
        persist_directory="vectorstore",
        embedding_function=embeddings
    )

    return vectorstore


# Ask question from PDF
def ask_question(question):

    # 1. Load vector database
    vectorstore = load_vectorstore()

    # 2. Search relevant PDF content
    results = vectorstore.similarity_search(
        question,
        k=3
    )

    if not results:
        return "I could not find relevant information in the PDF."

    # 3. Combine retrieved text chunks
    context = "\n\n".join(
        doc.page_content for doc in results
    )

    # 4. Initialize Gemini LLM
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=GOOGLE_API_KEY,
        temperature=0.2
    )

    # 5. Create prompt
    prompt = f"""
You are a helpful assistant that answers questions
using the provided PDF context.

Rules:
- Answer only using the provided context.
- If the answer is not present in the context,
  say "I could not find this information in the PDF."
- Explain in simple language.

PDF Context:
{context}

User Question:
{question}

Answer:
"""

    # 6. Get answer from Gemini
    response = llm.invoke(prompt)

    content = response.content

    # 7. Extract clean text from response
    if isinstance(content, str):
        return content

    if isinstance(content, list):

        text_parts = []

        for block in content:

            if isinstance(block, dict):
                if block.get("type") == "text":
                    text_parts.append(block.get("text", ""))

            elif isinstance(block, str):
                text_parts.append(block)

        return "\n".join(text_parts)

    return str(content)


# Run chatbot in terminal
if __name__ == "__main__":

    print("PDF Chatbot started!")

    while True:

        question = input(
            "\nAsk a question (type exit to stop): "
        )

        question = question.strip()

        if question.lower() == "exit":
            print("Chatbot stopped.")
            break

        if not question:
            print("Please enter a question.")
            continue

        try:

            answer = ask_question(question)

            print("\nAnswer:\n")
            print(answer)

        except Exception as e:

            print("\nGemini request failed:")
            print(e)

            print(
                "\nPlease check your API key, model name, "
                "internet connection, or try again later."
            )



