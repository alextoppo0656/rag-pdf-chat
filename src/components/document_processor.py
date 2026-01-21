from typing import List
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

from src.utils.config import get_settings


class DocumentProcessor:
    
    def __init__(self):
        self.settings = get_settings()
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
    
    def load_pdf(self, file_path: str | Path) -> List[Document]:
        loader = PyPDFLoader(str(file_path))
        documents = loader.load()
        return documents
    
    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        chunks = self.text_splitter.split_documents(documents)
        
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = i
            chunk.metadata["chunk_total"] = len(chunks)
        
        return chunks
    
    def process_pdf(self, file_path: str | Path) -> List[Document]:
        documents = self.load_pdf(file_path)
        chunks = self.chunk_documents(documents)
        return chunks
    
    def get_document_stats(self, chunks: List[Document]) -> dict:
        total_chars = sum(len(chunk.page_content) for chunk in chunks)
        pages = set(chunk.metadata.get("page", 0) for chunk in chunks)
        
        return {
            "total_chunks": len(chunks),
            "total_characters": total_chars,
            "total_pages": len(pages),
            "avg_chunk_size": total_chars // len(chunks) if chunks else 0
        }
