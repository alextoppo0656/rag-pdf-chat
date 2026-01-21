from typing import List

from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser

from src.utils.config import get_settings


RAG_PROMPT_TEMPLATE = """You are a helpful AI assistant that answers questions based on the provided context. 
Your goal is to give accurate, helpful answers while being transparent about what you know.

CONTEXT FROM DOCUMENTS:
{context}

USER QUESTION: {question}

INSTRUCTIONS:
1. Answer the question based ONLY on the provided context
2. If the context doesn't contain enough information, say so clearly
3. Quote relevant parts of the context when helpful
4. Be concise but thorough
5. If you're unsure, express your uncertainty

ANSWER:"""


class LLMChainManager:
    
    def __init__(self):
        self.settings = get_settings()
        self.llm = ChatGroq(
            model_name=self.settings.llm_model,
            groq_api_key=self.settings.groq_api_key,
            temperature=0.1
        )
        self.prompt = PromptTemplate(
            input_variables=["context", "question"],
            template=RAG_PROMPT_TEMPLATE
        )
        self.chain = self.prompt | self.llm | StrOutputParser()
    
    def format_context(self, documents: List[Document]) -> str:
        context_parts = []
        for i, doc in enumerate(documents, 1):
            source = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page", "N/A")
            context_parts.append(
                f"[Source {i}: {source}, Page {page}]\n{doc.page_content}"
            )
        return "\n\n---\n\n".join(context_parts)
    
    def generate_response(
        self, 
        question: str, 
        documents: List[Document]
    ) -> dict:
        context = self.format_context(documents)
        
        response = self.chain.invoke({
            "context": context,
            "question": question
        })
        
        return {
            "answer": response,
            "sources": [
                {
                    "content": doc.page_content[:200] + "...",
                    "page": doc.metadata.get("page", "N/A"),
                    "source": doc.metadata.get("source", "Unknown")
                }
                for doc in documents
            ],
            "num_sources": len(documents)
        }
    
    def generate_response_with_scores(
        self, 
        question: str, 
        documents_with_scores: List[tuple[Document, float]]
    ) -> dict:
        documents = [doc for doc, _ in documents_with_scores]
        scores = [score for _, score in documents_with_scores]
        
        result = self.generate_response(question, documents)
        
        for i, source in enumerate(result["sources"]):
            source["relevance_score"] = round(float(scores[i]), 4)
        
        avg_score = sum(scores) / len(scores) if scores else 0
        result["avg_relevance"] = round(float(avg_score), 4)
        
        return result
