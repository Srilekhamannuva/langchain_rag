import os
import shutil
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    CSVLoader,
    UnstructuredWordDocumentLoader,
    UnstructuredPowerPointLoader,
    UnstructuredExcelLoader,
)

CHROMA_PATH = "chroma"
DATA_PATH = "data/books"


def load_all_documents(data_path: str):
    """Load all supported file types recursively from a folder."""
    documents = []
    supported_exts = (".pdf", ".txt", ".csv", ".docx", ".pptx", ".xlsx", ".md")

    for root, _, files in os.walk(data_path):
        for file in files:
            ext = os.path.splitext(file)[1].lower()
            file_path = os.path.join(root, file)

            try:
                if ext == ".pdf":
                    loader = PyPDFLoader(file_path)
                elif ext in [".txt", ".md"]:
                    loader = TextLoader(file_path, encoding="utf-8")
                elif ext == ".csv":
                    loader = CSVLoader(file_path)
                elif ext == ".docx":
                    loader = UnstructuredWordDocumentLoader(file_path)
                elif ext == ".pptx":
                    loader = UnstructuredPowerPointLoader(file_path)
                elif ext == ".xlsx":
                    loader = UnstructuredExcelLoader(file_path)
                else:
                    print(f"⚠️ Skipping unsupported file: {file}")
                    continue

                docs = loader.load()
                for d in docs:
                    d.metadata["source"] = file

                documents.extend(docs)
                print(f"✅ Loaded {file} ({len(docs)} chunks)")

            except Exception as e:
                print(f"❌ Error loading {file}: {e}")

    print(f"\n📘 Total documents loaded: {len(documents)}")
    return documents


def split_text(documents: list[Document]):
    """Split long documents into smaller text chunks."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        length_function=len,
        add_start_index=True,
    )

    chunks = text_splitter.split_documents(documents)
    print(f"🧩 Split {len(documents)} docs into {len(chunks)} chunks.")
    return chunks


def save_to_chroma(chunks: list[Document]):
    """Save text chunks into Chroma vector store."""
    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)
        print("🗑️ Old Chroma DB cleared.")

    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5",
        encode_kwargs={'normalize_embeddings': True},
    )

    db = Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory=CHROMA_PATH
    )
    db.persist()
    print(f"💾 Saved {len(chunks)} chunks to {CHROMA_PATH}.")


def main():
    docs = load_all_documents(DATA_PATH)
    chunks = split_text(docs)
    save_to_chroma(chunks)


if __name__ == "__main__":
    main()
