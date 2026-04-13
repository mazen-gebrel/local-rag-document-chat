import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Define local directories
DOCS_DIR = "data/docs"
DB_DIR = "data/chroma_db"

def ingest_documents():
    """Reads PDFs, chunks text, creates embeddings, and saves to a local vector DB."""
    print("Starting document ingestion process...")

    # Ensure the directories exist
    os.makedirs(DOCS_DIR, exist_ok=True)

    # Get list of PDF files
    pdf_files = [f for f in os.listdir(DOCS_DIR) if f.endswith(".pdf")]
    if not pdf_files:
        print(f"⚠️ No PDFs found in '{DOCS_DIR}'. Please add a PDF and run again.")
        return

    documents = []
    for file in pdf_files:
        print(f"📄 Loading: {file}")
        loader = PyPDFLoader(os.path.join(DOCS_DIR, file))
        documents.extend(loader.load())

    print(f"Loaded {len(documents)} pages. Splitting text...")

    # Chunk the text to fit into the LLM's context window
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)

    print(f"Created {len(chunks)} text chunks. Generating embeddings (this may take a moment)...")

    # Use a fast, local embedding model from HuggingFace
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # Create and persist the Vector Database locally
    print("💾 Saving to local ChromaDB...")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR
    )

    print("✅ Ingestion complete! The vector database is ready.")

if __name__ == "__main__":
    ingest_documents()