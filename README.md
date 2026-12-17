# Chat With Multiple PDFs – RAG-Based AI Chatbot

An AI powered PDF question answering application built using **Retrieval-Augmented Generation (RAG)**. Users can upload multiple PDF documents, ask questions, and receive context aware answers with source page references.

## Features

- **Multiple PDF Upload:** Upload and process multiple PDF documents.
- **RAG Pipeline:** Retrieve relevant document chunks before generating answers.
- **Semantic Search:** Find relevant information using vector embeddings.
- **Conversational Chat:** Ask follow-up questions with conversation history.
- **Query Transformation:** Convert follow-up questions into standalone queries for better retrieval.
- **Source References:** Display document names and page numbers used to generate answers.
- **Persistent PDF Library:** Maintain a reusable collection of uploaded documents.
- **Duplicate Detection:** Use SHA-256 hashing to identify duplicate PDF uploads.
- **Chat Management:** Create, rename, delete and switch between chat sessions.
- **Persistent Chat History:** Store conversations using SQLite.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | User interface |
| LangChain | RAG pipeline and LLM integration |
| Gemini API | Answer generation and query transformation |
| Hugging Face | Text embeddings |
| all-MiniLM-L6-v2 | Sentence embedding model |
| ChromaDB | Vector database |
| PyPDF | PDF text extraction |
| SQLite | Persistent chat history |
| JSON | PDF metadata management |

## RAG Architecture

1. **Document Loading:** Extract text from uploaded PDFs using PyPDFLoader.
2. **Text Chunking:** Split documents into smaller chunks using RecursiveCharacterTextSplitter.
3. **Embedding Generation:** Convert text chunks into numerical vectors using Hugging Face embeddings.
4. **Vector Storage:** Store embeddings and metadata in ChromaDB.
5. **Query Transformation:** Rewrite follow-up questions into standalone queries using Gemini.
6. **Similarity Search:** Retrieve the top 4 relevant chunks from ChromaDB.
7. **Context Preparation:** Combine retrieved chunks with document and page metadata.
8. **Answer Generation:** Pass the question and retrieved context to Gemini.
9. **Source References:** Display the document sources and page references alongside the answer.

## Project Structure

```text
Chat-With-Multiple-PDFs/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env
│
├── data/
│   └── chat_history.db
│
├── vectorstore/
│
└── uploads/
```

*Note: `.env`, `data/`, `vectorstore/` and `uploads/` are local runtime files and should not be committed to GitHub.*

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Chat-With-Multiple-PDFs
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Gemini API Key

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_gemini_api_key
```

Never commit your API key to GitHub.

### 5. Run the application

```bash
streamlit run app.py
```

## Environment Variables

| Variable | Description |
|---|---|
| GOOGLE_API_KEY | API key used to access Gemini |

## Future Improvements

- Hybrid search using BM25 and vector search.
- Reranking for improved retrieval accuracy.
- RAG evaluation using RAGAS.
- Support for scanned PDFs using OCR.
- Improved error handling and deployment optimization.

## Learning Outcomes

Through this project, I explored:

- Retrieval-Augmented Generation (RAG).
- Embeddings and semantic search.
- Vector databases and similarity search.
- Prompt engineering and query transformation.
- Conversational memory and context management.
- Database integration using SQLite.
- Document processing and duplicate detection.

## Author

**Deepika Shakya**

B.Tech – Information Technology

[GitHub](https://github.com/deepika12345300)