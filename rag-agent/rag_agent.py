from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings


# ---------------- FIXED PATH (IMPORTANT) ----------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "knowledge.txt"


# ---------------- LOAD KNOWLEDGE ----------------
raw_text = DATA_PATH.read_text(encoding="utf-8")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)

documents = splitter.create_documents([raw_text])

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma.from_documents(
    documents,
    embeddings,
    persist_directory=str(BASE_DIR / "chroma_db")
)


# ---------------- RAG FUNCTION ----------------
def rag_search(query: str, k: int = 1) -> str:
    docs = vectorstore.similarity_search(query, k=k)
    if not docs:
        return "No relevant information found."
    return "\n".join(d.page_content for d in docs)
