# ChatPDF

## Introduction

**ChatPDF** is a **Retrieval Augmented Generation (RAG) chatbot** that runs **completely offline** on your local machine. It uses **Python** for the core logic, **Ollama** to run large language models (LLMs) and embeddings locally, and **Streamlit** to provide an interactive web interface.

With ChatPDF, you can:

* Upload PDF documents to build your own knowledge base
* Ask questions and receive AI-generated answers grounded in the uploaded content
* Run everything locally, ensuring **full data privacy** and **no external dependencies**

---

## Project Overview

ChatPDF improves the reliability of LLMs by grounding responses in your documents, reducing hallucinations and ensuring factual answers.

**Main Features:**

* Local LLM integration via Ollama (embeddings + generative models)
* PDF document processing and text extraction
* Intelligent text chunking with `RecursiveCharacterTextSplitter`
* Vector embeddings generated using `nomic-embed-text`
* Metadata preservation (page numbers, file names)
* Persistent knowledge base stored in JSON format
* Selective document loading for querying
* Semantic search for efficient retrieval
* Generative responses with local LLMs (e.g., LLaMA3, Mistral, TinyLlama)
* Streamlit-based user interface

---

## File Structure

```
chatpdf/
├── EMBEDDINGS/               # Stores JSON embedding files for each PDF
│   ├── document_1.json
│   ├── document_2.json
│   └── ...
├── src/                      # Source code files
│   ├── main.py               # Entry point of the application
│   ├── rag_library.py        # Handles RAG (Retrieval-Augmented Generation) logic
├── Makefile                  # Automates setup, run, and cleanup
└── requirements.txt          # Python dependencies

```

---

## Setup

### 1. Clone the Repository

```
git clone https://github.com/your-username/chatpdf.git
cd chatpdf
```

### 2. Install Ollama Models

```
ollama pull nomic-embed-text
ollama pull llama3.2:1b
# Optional:
# ollama pull mistral
# ollama pull tinyllama
```

### 3. Setup with Makefile (Recommended)

```
make setup
```

This will:

* Create a `.venv` virtual environment
* Install dependencies
* Ensure the `EMBEDDINGS/` directory exists
* Verify/download required Ollama models

### 4. Manual Setup (Alternative)

```
python3 -m venv .venv
source .venv/bin/activate    # Linux/macOS
.venv\Scripts\activate   # Windows

pip install -r requirements.txt
mkdir -p EMBEDDINGS
```

---

## Running the Application

### Run with Makefile (Recommended)

```
make run
```

### Run Manually

```
streamlit run src/main.py
```

---

## Usage

1. Configure settings in the sidebar (embedding model, LLM, chunking and retrieval parameters).
2. Upload new PDFs to process and store embeddings.
3. Manage the knowledge base by selecting which embedding files to load.
4. Ask questions — the chatbot retrieves relevant chunks and generates an answer with citations.

---

## Notes

Running ChatPDF locally requires some system resources, especially if you choose larger models. A machine with a modern CPU and at least a 16GB of RAM is recommended, and having a GPU can significantly improve performance. **Consider swapping to larger or smaller models based on your system’s resources and requirements.**
