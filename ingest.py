# This file is primarily for chunking and storing data to Chroma DB so that we can directly perform RAG in graph.py
import re
from langchain_chroma import Chroma
from pypdf import PdfReader
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectorstore = Chroma(
    collection_name="policy_knowledge_base",
    embedding_function=embeddings,
    persist_directory="./chroma_db",
)

# Step 1: Extract raw text from the PDF
reader = PdfReader("company_policies.pdf")
full_text = ""
for page in reader.pages:
    full_text += page.extract_text() + "\n"

pattern = r"(\d{1,2}\.\d{1,2}\s[A-Z][^\n]*)"
pieces = re.split(pattern, full_text)

chunks = []
for i in range(1, len(pieces), 2):
    header = pieces[i].strip()
    content = pieces[i + 1].strip() if i + 1 < len(pieces) else ""
    chunks.append({"header": header, "text": f"{header}\n{content}"})


CATEGORY_MAP = {
    "1.": "refund",
    "2.": "technical",   
    "3.": "account",
    "4.": "billing",
    "5.": "technical",
    "6.": "other",       
    "7.": "other",       
    "8.": "other",  
    "9.": "other",
    "10.": "other",  
}

def get_category(header: str) -> str:
    section_num = header.split(" ")[0].split(".")[0] + "."
    return CATEGORY_MAP.get(section_num, "other")


texts = [c["text"] for c in chunks]
metadatas = [{"source": c["header"], "category": get_category(c["header"])} for c in chunks]

vectorstore.add_texts(texts=texts, metadatas=metadatas)

print(f"Ingested {len(chunks)} chunks into ChromaDB.")