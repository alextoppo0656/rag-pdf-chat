from typing import List

from langchain_community.embeddings import HuggingFaceEmbeddings

from src.utils.config import get_settings


class EmbeddingsManager:
    
    def __init__(self):
        self.settings = get_settings()
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.settings.embedding_model,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
    
    def get_embeddings_model(self) -> HuggingFaceEmbeddings:
        return self.embeddings
    
    def embed_query(self, text: str) -> List[float]:
        return self.embeddings.embed_query(text)
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.embeddings.embed_documents(texts)
