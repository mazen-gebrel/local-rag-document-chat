from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
import warnings

# Suppress minor Langchain warnings for a cleaner console
warnings.filterwarnings("ignore")

DB_DIR = "data/chroma_db"

def setup_rag_chain():
    """Initializes the connection to the local DB and the local LM Studio server."""
    
    # 1. Connect to the local vector database
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    
    # We want it to return the top 3 most relevant chunks of text
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    # 2. Connect to LM Studio using DeepSeek R1
    print("Connecting to LM Studio on localhost:1234...")
    llm = ChatOpenAI(
        base_url="http://localhost:1234/v1",
        api_key="lm-studio", 
        temperature=0.3,     
        streaming=True
    )

    # 3. Create the System Prompt
    system_prompt = (
        "You are a highly intelligent and precise AI assistant. "
        "Use the following pieces of retrieved context to answer the user's question. "
        "If you don't know the answer based on the context, just say that you don't know. "
        "Keep your answers concise and professional.\n\n"
        "Context:\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    # 4. Build the final chain
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    
    return rag_chain

def test_chain():
    """A simple CLI test to ensure the chain is working before building the UI."""
    print("Setting up the AI Brain...")
    try:
        chain = setup_rag_chain()
        print("\n✅ AI Brain successfully connected to the Database and LM Studio!")
        
        test_query = "Summarize the main topic of the documents."
        print(f"\nTest Query: '{test_query}'")
        print("Generating response (watch LM Studio's terminal to see it process!)...\n")
        
        response = chain.invoke({"input": test_query})
        print(f"🤖 Answer: {response['answer']}")
        
    except Exception as e:
        print(f"\n❌ Error connecting: {e}")
        print("Make sure your LM Studio Local Server is running!")

if __name__ == "__main__":
    test_chain()