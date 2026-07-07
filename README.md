# PDF Chatbot - RAG Application

## Description

This project is a local PDF chatbot application that allows users to upload PDF documents and ask questions about their content.

The application uses a **Retrieval-Augmented Generation (RAG)** approach:
- extracts text from PDF files,
- splits documents into smaller chunks,
- generates embeddings,
- stores vectors in ChromaDB,
- retrieves relevant information,
- generates answers using a local LLM.

The system runs locally and does not require external AI services.

---

## Technologies Used

- Python
- Streamlit
- pdfplumber / PyPDF2
- Sentence Transformers
- ChromaDB
- NumPy
- psutil

---

## Project Structure

```
-> app.py              # Streamlit user interface
-> pdf_processor.py    # PDF extraction and text processing
-> embeddings.py       # Embedding generation
-> vector_store.py     # ChromaDB operations
-> llm_client.py       # Local LLM communication
-> metrics.py          # Performance tracking
-> README.md
```

---

## How It Works

1. User uploads a PDF document.
2. Text is extracted and cleaned.
3. Text is divided into smaller chunks.
4. Chunks are converted into embeddings using Sentence Transformers.
5. Embeddings are stored in ChromaDB.
6. User questions are matched with relevant document sections.
7. The local LLM generates an answer based on retrieved context.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/hajrijaa1/pdf-chatbot.git
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

---