# RAG Pipeline: Attention Is All You Need

A Retrieval-Augmented Generation (RAG) pipeline that answers questions about the landmark paper ["Attention Is All You Need"](https://arxiv.org/abs/1706.03762) by Vaswani et al. (2017).

## Architecture

![RAG Pipeline Architecture](diagrams/rag_pipeline_architecture.png)

### Pipeline Overview

The system consists of two main pipelines:

#### Ingestion Pipeline (Offline)
1. **PDF Extraction** - PyMuPDF extracts text content and figures from the paper
2. **Text Chunking** - LangChain's `RecursiveCharacterTextSplitter` splits text into overlapping chunks (500 chars, 100 overlap)
3. **Embedding Generation** - `all-MiniLM-L6-v2` sentence transformer generates 384-dimensional embeddings
4. **Vector Storage** - ChromaDB stores embeddings with cosine similarity indexing

#### Query Pipeline (Online)
1. **Query Embedding** - User question is embedded using the same model
2. **Similarity Search** - ChromaDB performs cosine similarity search to find top-K relevant chunks
3. **Context Assembly** - Retrieved chunks are assembled with page references
4. **Answer Generation** - Flan-T5 (or OpenAI) generates an answer grounded in the retrieved context
5. **Figure Detection** - System identifies and displays relevant paper diagrams

### Vector Database: ChromaDB

ChromaDB was chosen as the vector database for this project because:
- **Lightweight & Local** - No external server required, runs embedded in Python
- **Persistent Storage** - Data persists to disk across sessions
- **HNSW Indexing** - Fast approximate nearest neighbor search with cosine similarity
- **Metadata Filtering** - Supports filtering by page number, chunk type, etc.
- **Simple API** - Clean Python-native interface

## Paper Figures

The pipeline extracts and serves the following diagrams from the original paper:

| Figure | Description |
|--------|-------------|
| Figure 1 | The Transformer model architecture (encoder-decoder structure) |
| Figure 2 (left) | Scaled Dot-Product Attention mechanism |
| Figure 2 (right) | Multi-Head Attention mechanism |
| Attention Viz 1-3 | Encoder self-attention visualizations from Layer 5 |

## Tech Stack

| Component | Technology |
|-----------|------------|
| Vector Database | ChromaDB |
| Embeddings | all-MiniLM-L6-v2 (sentence-transformers) |
| LLM (Local) | Google Flan-T5-Base |
| LLM (Cloud) | OpenAI GPT-3.5 (optional) |
| PDF Processing | PyMuPDF (fitz) |
| Text Splitting | LangChain RecursiveCharacterTextSplitter |
| UI Framework | Streamlit |
| Diagram Generation | Matplotlib |

## Setup

### Prerequisites
- Python 3.10+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/marianadeem0209/RAG-AIAUN.git
cd RAG-AIAUN

# Install dependencies
pip install -r requirements.txt
```

### Running the Application

```bash
# Step 1: Ingest the paper into ChromaDB (first time only)
python -m src.vector_store

# Step 2: Generate the architecture diagram
python -m src.generate_diagram

# Step 3: Launch the Streamlit UI
streamlit run app.py
```

The app will be available at `http://localhost:8501`.

### Using OpenAI (Optional)

To use OpenAI instead of the local Flan-T5 model:
1. Check the "Use OpenAI API" box in the sidebar
2. Enter your OpenAI API key

## Project Structure

```
RAG-AIAUN/
├── app.py                          # Streamlit UI application
├── requirements.txt                # Python dependencies
├── README.md
├── src/
│   ├── __init__.py
│   ├── pdf_extractor.py            # PDF text & figure extraction
│   ├── vector_store.py             # ChromaDB setup & ingestion
│   ├── rag_pipeline.py             # RAG query pipeline
│   └── generate_diagram.py         # Architecture diagram generator
├── data/
│   ├── paper/
│   │   └── attention_is_all_you_need.pdf
│   ├── figures/                    # Extracted paper figures
│   └── chromadb/                   # ChromaDB persistent storage
└── diagrams/
    └── rag_pipeline_architecture.png
```

## Example Queries

- "What is the Transformer architecture?"
- "How does multi-head attention work?"
- "What is scaled dot-product attention?"
- "What are positional encodings and why are they needed?"
- "What BLEU scores did the Transformer achieve on WMT 2014?"
- "Show me the Transformer architecture diagram"
