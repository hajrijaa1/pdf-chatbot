# PDF Chatbot – Local RAG Application

A local chatbot for asking questions about PDF documents. It combines
**Retrieval-Augmented Generation (RAG)** with open-source language models served
by [LM Studio](https://lmstudio.ai/). Everything runs on your own computer: documents,
embeddings, the vector index and the language model never leave the machine, and no
external AI service is required once the models are downloaded.

The application was developed as the practical part of the master's thesis
*"Razvoj i optimizacija lokalnog chatbot sistema za interakciju s elektronskim dokumentima
koristeći open source SLM/LLM modele i vektorske baze podataka"*
(University of Zenica, Faculty of Polytechnics).

---

## Features

- Upload one or more PDF documents and ask questions in natural language (tested with Bosnian questions).
- Answers are generated **only from the retrieved document passages**; if the documents do not contain the answer, the model is instructed to reply *"Informacija nije pronađena u dokumentu."* instead of guessing.
- Every answer shows the source documents and pages it was based on.
- Three retrieval modes: **vector** search, **BM25** (keyword) search and **hybrid** search (reciprocal rank fusion of vector and BM25 results).
- Configurable chunk size, overlap and number of retrieved chunks (top-k).
- Two embedding models: `all-MiniLM-L6-v2` and `intfloat/multilingual-e5-small`.
- Any chat model that LM Studio can serve can be used (the thesis evaluates Llama 3 8B, Mistral 7B v0.3, Phi-3 mini, Gemma 7B, Llama 2 7B and TinyLlama 1.1B, all quantized to Q4_K_M).
- Built-in performance tracking for every query: response time, tokens per second, memory (RAM) of the app, of LM Studio and of the whole system, CPU load, disk and network activity.
- Deterministic generation (temperature 0) so experiments can be repeated.

---

## How It Works

1. The user uploads PDF documents.
2. Text is extracted from each page (pdfplumber) and cleaned.
3. The text is split into overlapping chunks; each chunk remembers its source file and pages.
4. Chunks are converted into embeddings (Sentence Transformers) and stored in ChromaDB; a BM25 index is built in memory from the same chunks.
5. A question is searched with the selected mode (vector, BM25 or hybrid) and the top-k most relevant chunks are selected.
6. The chunks and the question are sent, together with a restrictive system prompt, to the local model through LM Studio's API.
7. The answer, the sources and the performance measurements are shown in the interface.

---

## Retrieval Configurations

| Name | Embedding model | Search | Chunk size / overlap | Top-k |
|---|---|---|---|---|
| Baseline | all-MiniLM-L6-v2 | vector | 800 / 200 | 3 |
| Configuration A (recommended) | multilingual-e5-small | hybrid (RRF) | 400 / 100 | 5 |
| Configuration B | multilingual-e5-small | hybrid (RRF) | 800 / 200 | 3 |
| BM25 | – | BM25 only | 400 / 100 | 5 |

On the evaluation corpus (125 questions with an answer in the documents), the correct
passage was found in the top results for about 35% of questions with the baseline,
about 75% with BM25 and configuration B, and about 84–86% with configuration A.
The full evaluation, including answer quality, latency and memory use of each model,
is described in the thesis.

---

## Technologies Used

- Python 3.11
- Streamlit – user interface
- pdfplumber – PDF text extraction
- Sentence Transformers – embeddings
- ChromaDB – vector database
- rank_bm25 – keyword search
- scikit-learn – TF-IDF comparison baseline used in the evaluation
- NumPy, psutil – numerical work and system measurements
- LM Studio – local model server

---

## Project Structure

```
app.py              # Streamlit user interface
pdf_processor.py    # PDF extraction and text processing
embeddings.py       # Embedding generation
vector_store.py     # ChromaDB operations
llm_client.py       # Local LLM communication
metrics.py          # Performance tracking
requirements.txt    # Python dependencies
README.md
```

---

## Requirements

- Python 3.11
- [LM Studio](https://lmstudio.ai/) with at least one chat model downloaded
- About 16 GB of RAM for 7–8B models (Gemma 7B uses almost all of it); 8 GB is enough for TinyLlama and Phi-3 mini
- No GPU is required – the thesis experiments were run on a CPU-only laptop (Intel Core i5-11400H, 16 GB RAM)

---

## Installation

Clone the repository:

```bash
git clone https://github.com/hajrijaa1/pdf-chatbot.git
cd pdf-chatbot
```

Create a virtual environment (recommended) and install dependencies:

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
```

---

## Running the Application

1. Open LM Studio, download a model (for example *Mistral 7B Instruct v0.3* or *Llama 3 8B Instruct*, Q4_K_M) and load it.
2. Start LM Studio's local server (Developer / Local Server tab).
3. Start the application:

```bash
streamlit run app.py
```

4. Open the address that Streamlit prints (usually `http://localhost:8501`), upload your PDFs and start asking questions.

The first run downloads the embedding model from Hugging Face. After that, the
application works completely offline.

---

## Usage Notes

- **Language.** The recommended configuration (multilingual-e5-small, hybrid search) works much better for Bosnian and other non-English text than the baseline `all-MiniLM-L6-v2`.
- **Memory.** Building the index temporarily uses about 3–4 GB of RAM in the app, on top of the model loaded in LM Studio. Close other heavy programs when using 7–8B models on a 16 GB machine.
- **Indexing time.** Indexing is a one-time cost per document set. On the evaluation corpus (about 7,500 chunks with the baseline, about 15,000 with configuration A) it took roughly 6 minutes for the baseline and 9 minutes for configuration A on the test laptop.
- **Answer quality.** Small models (TinyLlama, Phi-3 mini) tend to answer even when the documents contain nothing relevant, and Llama 2 often answers in English. Mistral 7B and Llama 3 8B with configuration A gave the best results in the thesis evaluation.

---

## Security Note

Retrieved document text is passed to the model as context, so instructions hidden
inside a document ("prompt injection") can reach the model. In the thesis tests, none
of the evaluated models followed an injected instruction, but this is not a guarantee.
Only upload documents you trust.

---

## Limitations

- Only text-based PDFs are supported (scanned PDFs need OCR first).
- Tables and images in PDFs are not interpreted.
- Evaluation was done on one corpus and one hardware configuration; results may differ on other documents and machines.

---