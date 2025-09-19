
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# ✅ Updated paths relative to src folder
DATA_PATH = "../data/"       # PDFs ka folder (ek level upar)
DB_PATH = "../vectordb/"     # Vector DB save folder (ek level upar)

def ingest():
    # Check if data folder exists
    if not os.path.exists(DATA_PATH):
        print(f"❌ Data folder not found at {DATA_PATH}")
        return

    # Load PDFs
    all_docs = []
    for file in os.listdir(DATA_PATH):
        if file.endswith(".pdf"):
            print(f"📄 Loading {file} ...")
            loader = PyPDFLoader(os.path.join(DATA_PATH, file))
            docs = loader.load()
            all_docs.extend(docs)

    print(f"LOADED {len(all_docs)} DOCS")

    if len(all_docs) == 0:
        print("❌ No PDF documents found in the data folder.")
        return

    # Split text into chunks
    print("✂️ Splitting documents into chunks...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(all_docs)
    print(f"✅ Total Chunks Created: {len(chunks)}")

    # Generate embeddings
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
    vectordb = FAISS.from_documents(chunks, embeddings)
    print("✅ Embeddings generated and FAISS index created")


    # Make sure DB folder exists
    if not os.path.exists(DB_PATH):
        os.makedirs(DB_PATH)
        print(f"📂 Created DB folder at {DB_PATH}")


    # Save vector DB
    vectordb.save_local(DB_PATH)
    print("✅ Vector DB saved at", DB_PATH)

if __name__ == "__main__":
    ingest()
