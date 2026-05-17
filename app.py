"""Streamlit UI for the RAG pipeline - Attention Is All You Need Q&A."""

import os
import streamlit as st
from PIL import Image

from src.vector_store import ingest_paper
from src.rag_pipeline import RAGPipeline
from src.pdf_extractor import get_all_figure_info

FIGURES_DIR = os.path.join(os.path.dirname(__file__), "data", "figures")
DIAGRAMS_DIR = os.path.join(os.path.dirname(__file__), "diagrams")

st.set_page_config(
    page_title="RAG - Attention Is All You Need",
    page_icon="🤖",
    layout="wide",
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
    }
    .source-box {
        background-color: #1e1e2e;
        border-left: 3px solid #3498db;
        padding: 10px 15px;
        margin: 5px 0;
        border-radius: 5px;
        font-size: 0.85em;
    }
    .figure-caption {
        text-align: center;
        font-style: italic;
        color: #888;
        padding: 5px 0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading vector database...")
def init_vector_store():
    """Initialize the vector store (cached)."""
    return ingest_paper()


@st.cache_resource(show_spinner="Loading language model...")
def init_rag_pipeline(use_openai=False, openai_key=None):
    """Initialize the RAG pipeline (cached)."""
    return RAGPipeline(use_openai=use_openai, openai_api_key=openai_key)


def display_figures(figures):
    """Display relevant figures from the paper."""
    if not figures:
        return

    st.markdown("### 📊 Relevant Figures from the Paper")
    for fig in figures:
        fig_path = fig["path"]
        if os.path.exists(fig_path):
            img = Image.open(fig_path)
            st.image(img, caption=fig["info"]["title"], use_container_width=True)
            st.markdown(f"*{fig['info']['description']}*")
            st.markdown("---")


def display_sources(sources):
    """Display source citations."""
    if not sources:
        return

    with st.expander("📚 View Sources", expanded=False):
        for i, src in enumerate(sources):
            relevance = max(0, (1 - src["distance"]) * 100)
            st.markdown(
                f"**Source {i+1}** | Page {src['page']} | "
                f"Type: {src['type']} | Relevance: {relevance:.1f}%"
            )
            st.markdown(
                f'<div class="source-box">{src["preview"]}</div>',
                unsafe_allow_html=True,
            )


def main():
    """Main Streamlit application."""
    # Header
    st.markdown('<div class="main-header">', unsafe_allow_html=True)
    st.title("🔍 RAG: Attention Is All You Need")
    st.markdown(
        "Ask questions about the landmark Transformer paper by Vaswani et al. (2017)"
    )
    st.markdown("</div>", unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")

        st.subheader("LLM Configuration")
        use_openai = st.checkbox("Use OpenAI API", value=False)
        openai_key = None
        if use_openai:
            openai_key = st.text_input("OpenAI API Key", type="password")
            if not openai_key:
                st.warning("Enter your OpenAI API key to use GPT models.")

        n_results = st.slider("Number of context chunks", 3, 10, 5)

        st.markdown("---")
        st.subheader("📄 Paper Figures")
        figure_info = get_all_figure_info()

        if st.button("Show All Paper Figures"):
            st.session_state["show_all_figures"] = True

        if st.session_state.get("show_all_figures"):
            for filename, info in figure_info.items():
                fig_path = os.path.join(FIGURES_DIR, filename)
                if os.path.exists(fig_path):
                    img = Image.open(fig_path)
                    st.image(img, caption=info["title"], use_container_width=True)

        st.markdown("---")
        st.subheader("🏗️ Pipeline Architecture")
        arch_path = os.path.join(DIAGRAMS_DIR, "rag_pipeline_architecture.png")
        if os.path.exists(arch_path):
            img = Image.open(arch_path)
            st.image(img, caption="RAG Pipeline Architecture", use_container_width=True)
        else:
            if st.button("Generate Architecture Diagram"):
                from src.generate_diagram import generate_rag_pipeline_diagram
                generate_rag_pipeline_diagram()
                st.rerun()

        st.markdown("---")
        st.markdown(
            "**Tech Stack:**\n"
            "- 🗄️ ChromaDB (Vector DB)\n"
            "- 🤗 all-MiniLM-L6-v2 (Embeddings)\n"
            "- 🧠 Flan-T5 / OpenAI (LLM)\n"
            "- 📄 PyMuPDF (PDF Processing)\n"
            "- 🔗 LangChain (Text Splitting)\n"
            "- 🖥️ Streamlit (UI)"
        )

    # Initialize the pipeline
    init_vector_store()

    rag = init_rag_pipeline(
        use_openai=use_openai and bool(openai_key),
        openai_key=openai_key,
    )

    # Chat interface
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Example questions
    st.markdown("#### 💡 Example Questions")
    example_cols = st.columns(3)
    examples = [
        "What is the Transformer architecture?",
        "How does multi-head attention work?",
        "What is scaled dot-product attention?",
        "What are positional encodings?",
        "What BLEU scores did the Transformer achieve?",
        "Show me the Transformer architecture diagram",
    ]
    for i, example in enumerate(examples):
        col = example_cols[i % 3]
        if col.button(example, key=f"example_{i}"):
            st.session_state.messages.append({"role": "user", "content": example})
            st.rerun()

    st.markdown("---")

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "sources" in message:
                display_sources(message["sources"])
            if "figures" in message:
                display_figures(message["figures"])

    # Chat input
    if prompt := st.chat_input("Ask a question about 'Attention Is All You Need'..."):
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching paper and generating answer..."):
                result = rag.query(prompt, n_results=n_results)

            st.markdown(result["answer"])
            display_sources(result["sources"])
            display_figures(result["figures"])

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                    "figures": result["figures"],
                }
            )


if __name__ == "__main__":
    main()
