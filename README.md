# 🗄️ Privacy-First Local RAG (Document Q&A)

An entirely air-gapped, privacy-first Retrieval-Augmented Generation (RAG) pipeline. This application allows users to chat with sensitive PDF documents entirely locally, ensuring zero data leakage to cloud providers like OpenAI or Google.

<img width="1900" height="873" alt="rag 1" src="https://github.com/user-attachments/assets/c1d1bdb7-d15b-45b6-8c8b-0c3e4c3a74d9" />


## 🎯 Business Value
Enterprise data security is paramount. This project demonstrates how companies can leverage state-of-the-art Large Language Models (LLMs) on highly confidential internal documents (legal contracts, financial reports, HR data) without risking intellectual property exposure to external APIs.

## 🏗️ Architecture & Features

The architecture is explicitly decoupled into an Ingestion Engine and an AI Brain to mimic production-grade RAG systems.

* **Data Ingestion (`ingest.py`):** Utilizes `PyPDFLoader` to read documents, splits them via `RecursiveCharacterTextSplitter`, and generates local embeddings using HuggingFace (`sentence-transformers/all-MiniLM-L6-v2`).
* **Vector Database:** Embeddings are persisted locally using `ChromaDB`.
* **The AI Brain (`rag_chain.py`):** Orchestrates the retrieval process using `langchain-classic`. It pulls the top-$k$ most relevant context chunks and passes them to a locally hosted LLM.
* **Local Inference:** Powered by an open-source model (e.g., `DeepSeek-R1-Distill` or `Mistral`) hosted completely locally via LM Studio, acting as a drop-in replacement for the OpenAI API.
* **Interactive UI (`app.py`):** A responsive, conversational frontend built with `Streamlit`'s native chat elements.

## ⚙️ The Tech Stack
* **Language:** Python 3.10
* **Framework:** `langchain`, `langchain-classic`
* **Vector Store:** `chromadb`
* **Embeddings:** `huggingface`
* **Frontend UI:** `streamlit`
* **Local Server:** `LM Studio` / `Ollama`

## 🚀 Running It Locally

**1. Clone the repository:**
```bash
git clone [https://github.com/your-username/local-rag-document-chat.git](https://github.com/your-username/local-rag-document-chat.git)
cd local-rag-document-chat

```
**2. Install dependencies:**
```bash
python -m pip install langchain langchain-classic langchain-core langchain-community langchain-openai langchain-huggingface chromadb pypdf sentence-transformers streamlit
```

**3. Setup Local LLM Server:**
* Download and install [LM Studio](https://lmstudio.ai/).
* Download an instruct model (e.g., DeepSeek-R1-Distill-Llama-8B).
* Start the Local Server on port `1234`.

**4. Ingest your Documents:**
* Place your target `.pdf` files inside the `data/docs/` folder.
* Run the ingestion script to build the local ChromaDB:
```bash
python ingest.py
```

**5. Launch the Chat Interface:**
```bash
streamlit run app.py
