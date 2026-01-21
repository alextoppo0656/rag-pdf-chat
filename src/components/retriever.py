from typing import List, Optional
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from src.components.embeddings import EmbeddingsManager
from src.utils.config import get_settings, VECTORSTORE_DIR


class VectorStoreRetriever:
    
    def __init__(self):
        self.settings = get_settings()
        self.embeddings_manager = EmbeddingsManager()
        self.vectorstore: Optional[FAISS] = None
    
    def create_vectorstore(self, documents: List[Document]) -> FAISS:
        embeddings = self.embeddings_manager.get_embeddings_model()
        self.vectorstore = FAISS.from_documents(documents, embeddings)
        return self.vectorstore
    
    def save_vectorstore(self, name: str = "index") -> Path:
        if self.vectorstore is None:
            raise ValueError("No vector store to save. Create one first.")
        
        save_path = VECTORSTORE_DIR / name
        self.vectorstore.save_local(str(save_path))
        return save_path
    
    def load_vectorstore(self, name: str = "index") -> FAISS:
        load_path = VECTORSTORE_DIR / name
        embeddings = self.embeddings_manager.get_embeddings_model()
        self.vectorstore = FAISS.load_local(
            str(load_path), 
            embeddings,
            allow_dangerous_deserialization=True
        )
        return self.vectorstore
    
    def similarity_search(
        self, 
        query: str, 
        k: Optional[int] = None
    ) -> List[Document]:
        if self.vectorstore is None:
            raise ValueError("No vector store available. Create or load one first.")
        
        k = k or self.settings.top_k_results
        results = self.vectorstore.similarity_search(query, k=k)
        return results
    
    def similarity_search_with_scores(
        self, 
        query: str, 
        k: Optional[int] = None
    ) -> List[tuple[Document, float]]:
        if self.vectorstore is None:
            raise ValueError("No vector store available. Create or load one first.")
        
        k = k or self.settings.top_k_results
        results = self.vectorstore.similarity_search_with_score(query, k=k)
        return results
    
    def get_retriever(self, k: Optional[int] = None):
        if self.vectorstore is None:
            raise ValueError("No vector store available. Create or load one first.")
        
        k = k or self.settings.top_k_results
        return self.vectorstore.as_retriever(search_kwargs={"k": k})
