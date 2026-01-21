import streamlit as st
from pathlib import Path
import tempfile
import os
import sys

sys.path.insert(0, str(Path(__file__).parent))

from src.components.document_processor import DocumentProcessor
from src.components.retriever import VectorStoreRetriever
from src.components.llm_chain import LLMChainManager
from src.utils.config import validate_settings, get_settings, UPLOADS_DIR

st.set_page_config(
    page_title="📄 RAG PDF Chat",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1E3A5F;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .source-box {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
        border-left: 4px solid #1E3A5F;
    }
    .relevance-high { color: #28a745; font-weight: bold; }
    .relevance-medium { color: #ffc107; font-weight: bold; }
    .relevance-low { color: #dc3545; font-weight: bold; }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "vectorstore_ready" not in st.session_state:
        st.session_state.vectorstore_ready = False
    if "retriever" not in st.session_state:
        st.session_state.retriever = None
    if "llm_chain" not in st.session_state:
        st.session_state.llm_chain = None
    if "doc_stats" not in st.session_state:
        st.session_state.doc_stats = None


def display_header():
    st.markdown('<p class="main-header">📄 RAG PDF Chat</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Upload a PDF and ask questions about its content. '
        'Powered by RAG (Retrieval-Augmented Generation).</p>',
        unsafe_allow_html=True
    )


def display_sidebar():
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        is_valid, message = validate_settings()
        if is_valid:
            st.success("✅ Groq API Key configured")
        else:
            st.error(message)
            st.info("Get your FREE key at https://console.groq.com")
            return False
        
        st.divider()
        
        st.header("📁 Upload Document")
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type=["pdf"],
            help="Upload a PDF document to start chatting"
        )
        
        if uploaded_file is not None:
            if st.button("🔄 Process Document", type="primary", use_container_width=True):
                process_document(uploaded_file)
        
        if st.session_state.doc_stats:
            st.divider()
            st.header("📊 Document Stats")
            stats = st.session_state.doc_stats
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Chunks", stats["total_chunks"])
                st.metric("Pages", stats["total_pages"])
            with col2:
                st.metric("Characters", f"{stats['total_characters']:,}")
                st.metric("Avg Chunk", stats["avg_chunk_size"])
        
        st.divider()
        
        st.header("🎛️ Settings")
        settings = get_settings()
        st.text(f"Embedding Model: {settings.embedding_model}")
        st.text(f"LLM Model: {settings.llm_model}")
        st.text(f"Chunk Size: {settings.chunk_size}")
        st.text(f"Top K Results: {settings.top_k_results}")
        
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
        
        return True


def process_document(uploaded_file):
    with st.spinner("📝 Processing document..."):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name
        
        try:
            processor = DocumentProcessor()
            retriever = VectorStoreRetriever()
            llm_chain = LLMChainManager()
            
            with st.status("Processing...", expanded=True) as status:
                st.write("📄 Loading PDF...")
                chunks = processor.process_pdf(tmp_path)
                
                st.write(f"✂️ Created {len(chunks)} chunks...")
                
                st.write("🧮 Generating embeddings...")
                retriever.create_vectorstore(chunks)
                
                st.write("✅ Vector store ready!")
                status.update(label="Processing complete!", state="complete")
            
            st.session_state.retriever = retriever
            st.session_state.llm_chain = llm_chain
            st.session_state.vectorstore_ready = True
            st.session_state.doc_stats = processor.get_document_stats(chunks)
            st.session_state.messages = []
            
            st.success(f"✅ Document processed: {len(chunks)} chunks created")
            st.rerun()
            
        except Exception as e:
            st.error(f"❌ Error processing document: {str(e)}")
        finally:
            os.unlink(tmp_path)


def display_relevance_score(score: float) -> str:
    if score < 0.5:
        return f'<span class="relevance-high">High ({score:.3f})</span>'
    elif score < 1.0:
        return f'<span class="relevance-medium">Medium ({score:.3f})</span>'
    else:
        return f'<span class="relevance-low">Low ({score:.3f})</span>'


def display_sources(sources: list):
    with st.expander("📚 View Sources", expanded=False):
        for i, source in enumerate(sources, 1):
            relevance = display_relevance_score(source.get("relevance_score", 0))
            st.markdown(f"""
            <div class="source-box">
                <strong>Source {i}</strong> | Page: {source['page']} | Relevance: {relevance}<br>
                <em>{source['content']}</em>
            </div>
            """, unsafe_allow_html=True)


def chat_interface():
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "sources" in message:
                display_sources(message["sources"])
    
    if not st.session_state.vectorstore_ready:
        st.info("👆 Upload a PDF document to start chatting!")
        return
    
    if prompt := st.chat_input("Ask a question about your document..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        with st.chat_message("assistant"):
            with st.spinner("🤔 Thinking..."):
                try:
                    docs_with_scores = st.session_state.retriever.similarity_search_with_scores(prompt)
                    
                    result = st.session_state.llm_chain.generate_response_with_scores(
                        prompt, docs_with_scores
                    )
                    
                    st.markdown(result["answer"])
                    
                    display_sources(result["sources"])
                    
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result["sources"]
                    })
                    
                except Exception as e:
                    st.error(f"❌ Error generating response: {str(e)}")


def main():
    init_session_state()
    display_header()
    
    sidebar_ready = display_sidebar()
    
    if sidebar_ready:
        chat_interface()
    
    st.divider()
    st.markdown(
        "<center>Built with ❤️ using LangChain, FAISS, Groq, and Streamlit | 100% FREE</center>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
