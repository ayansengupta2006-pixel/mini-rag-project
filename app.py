import os
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

# --- Configuration ---
# Get your free API key at console.groq.com
os.environ["GROQ_API_KEY"] = "YOUR_GROQ_API_KEY_HERE" 
DB_DIR = "./db"
DATA_DIR = "./data"

# --- Whitepaper Variables (Experiment with these!) ---
CHUNK_SIZE = 512
CHUNK_OVERLAP = 50
# Examples to test: "all-MiniLM-L6-v2" (fast) vs "BAAI/bge-small-en-v1.5" (accurate)
EMBEDDING_MODEL = "all-MiniLM-L6-v2" 

@st.cache_resource
def load_and_process_pdf(file_path):
    """Loads a PDF, splits it, and embeds it into ChromaDB."""
    # 1. Load Document
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    
    # Check if text was actually extracted
    if not docs or not any(doc.page_content.strip() for doc in docs):
        st.error(f"Error: Could not extract any text from '{os.path.basename(file_path)}'. If this is a scanned document or an image-based PDF, you'll need OCR software to extract the text first.")
        return None
    
    # 2. Split Document 
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, 
        chunk_overlap=CHUNK_OVERLAP
    )
    splits = text_splitter.split_documents(docs)
    
    # 3. Create Embeddings (Runs locally)
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    
    # 4. Store in Chroma Vector Database
    vectorstore = Chroma.from_documents(
        documents=splits, 
        embedding=embeddings, 
        persist_directory=DB_DIR
    )
    return vectorstore

def create_rag_chain(vectorstore):
    """Sets up the retrieval and QA chain."""
    # We use Llama 3 via Groq for fast inference
    llm = ChatGroq(model_name="llama-3.1-8b-instant", temperature=0)
    
    # Define how the LLM should answer
    system_prompt = (
        "You are an assistant for question-answering tasks. "
        "Use the following pieces of retrieved context to answer the question. "
        "If you don't know the answer, say that you don't know. "
        "Use three sentences maximum and keep the answer concise.\n\n"
        "{context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    # Create the chain
    retriever = vectorstore.as_retriever(
        search_type="mmr", 
        search_kwargs={"k": 3, "fetch_k": 10}
    )
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    
    return rag_chain

# --- Streamlit UI ---
st.title("📄 Mini-RAG: Local Document Q&A")
st.write(f"**Current Settings:** Chunk Size: `{CHUNK_SIZE}` | Model: `{EMBEDDING_MODEL}`")

# Upload mechanism
uploaded_file = st.file_uploader("Upload a PDF to chat with", type="pdf")

if uploaded_file:
    # Save uploaded file temporarily
    file_path = os.path.join(DATA_DIR, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
        
    st.success("File uploaded successfully! Processing...")
    
    with st.spinner("Embedding document (this may take a moment on first run)..."):
        vectorstore = load_and_process_pdf(file_path)
        
    if vectorstore is not None:
        rag_chain = create_rag_chain(vectorstore)
        st.success("Document ready!")
        
        # Query interface
        user_query = st.text_input("Ask a question about the document:")
        if user_query:
            with st.spinner("Thinking..."):
                response = rag_chain.invoke({"input": user_query})
                st.write("### Answer:")
                st.write(response["answer"])
                
                with st.expander("View Retrieved Context"):
                    for i, doc in enumerate(response["context"]):
                        st.write(f"**Chunk {i+1}:** {doc.page_content}")