# ---------------- SAFE LOG SUPPRESSION (MCP-COMPATIBLE) ----------------
import os
import warnings
import logging

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

logging.getLogger().setLevel(logging.ERROR)
logging.getLogger("chromadb").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
logging.getLogger("langchain").setLevel(logging.ERROR)


# ---------------- IMPORTS ----------------
from pathlib import Path
from typing import List

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings


# ---------------- MCP SERVER ----------------
mcp = FastMCP("rag-tools")


# ---------------- LOAD KNOWLEDGE ----------------
DATA_PATH = Path("data/knowledge.txt")

raw_text = DATA_PATH.read_text(encoding="utf-8")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50,
)

documents = splitter.create_documents([raw_text])

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma.from_documents(
    documents,
    embeddings,
    persist_directory="./chroma_db",
)


# ---------------- TOOL INPUT MODEL ----------------
class SearchInput(BaseModel):
    query: str
    top_k: int = 3


# ---------------- MCP TOOL ----------------
@mcp.tool(name="search_knowledge")
def search_knowledge(input: SearchInput) -> List[str]:
    docs = vectorstore.similarity_search(
        input.query,
        k=input.top_k,
    )
    return [d.page_content for d in docs]


# ---------------- RUN SERVER ----------------
if __name__ == "__main__":
    mcp.run()
