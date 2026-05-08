"""Set up ChromaDB vector store and ingest paper chunks."""

import os

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

from src.pdf_extractor import extract_text_from_pdf, get_all_figure_info

CHROMA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "chromadb")
COLLECTION_NAME = "attention_paper"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def get_embedding_model():
    """Load the sentence-transformer embedding model."""
    return SentenceTransformer(EMBEDDING_MODEL)


def get_chroma_client():
    """Get a persistent ChromaDB client."""
    os.makedirs(CHROMA_DIR, exist_ok=True)
    return chromadb.PersistentClient(path=CHROMA_DIR)


def chunk_text(pages, chunk_size=500, chunk_overlap=100):
    """Split extracted page texts into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    for page in pages:
        page_chunks = splitter.split_text(page["text"])
        for i, chunk in enumerate(page_chunks):
            chunks.append(
                {
                    "id": f"page{page['page_number']}_chunk{i}",
                    "text": chunk,
                    "metadata": {
                        "page_number": page["page_number"],
                        "chunk_index": i,
                        "source": "attention_is_all_you_need",
                    },
                }
            )
    return chunks


def create_figure_chunks():
    """Create text chunks for paper figures so they can be retrieved."""
    figure_info = get_all_figure_info()
    chunks = []
    for filename, info in figure_info.items():
        text = f"{info['title']}\n\n{info['description']}"
        chunks.append(
            {
                "id": f"figure_{filename}",
                "text": text,
                "metadata": {
                    "page_number": info["page"],
                    "type": "figure",
                    "filename": filename,
                    "title": info["title"],
                    "source": "attention_is_all_you_need",
                },
            }
        )
    return chunks


def ingest_paper(force_reingest=False):
    """Extract text from the paper, chunk it, embed it, and store in ChromaDB."""
    client = get_chroma_client()

    existing = client.list_collections()
    collection_names = [c.name if hasattr(c, "name") else c for c in existing]

    if COLLECTION_NAME in collection_names and not force_reingest:
        collection = client.get_collection(name=COLLECTION_NAME)
        if collection.count() > 0:
            print(
                f"Collection '{COLLECTION_NAME}' already exists "
                f"with {collection.count()} documents. Skipping ingestion."
            )
            return collection

    if COLLECTION_NAME in collection_names:
        client.delete_collection(name=COLLECTION_NAME)

    print("Extracting text from PDF...")
    pages = extract_text_from_pdf()
    print(f"Extracted {len(pages)} pages")

    print("Chunking text...")
    text_chunks = chunk_text(pages)
    figure_chunks = create_figure_chunks()
    all_chunks = text_chunks + figure_chunks
    print(f"Created {len(text_chunks)} text chunks + {len(figure_chunks)} figure chunks")

    print(f"Loading embedding model: {EMBEDDING_MODEL}...")
    model = get_embedding_model()

    print("Generating embeddings...")
    texts = [c["text"] for c in all_chunks]
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=32)

    print("Storing in ChromaDB...")
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    ids = [c["id"] for c in all_chunks]
    metadatas = [c["metadata"] for c in all_chunks]

    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings.tolist(),
        metadatas=metadatas,
    )

    print(f"Ingested {collection.count()} documents into ChromaDB")
    return collection


def query_vector_store(query, n_results=5):
    """Query the vector store and return relevant chunks."""
    client = get_chroma_client()
    collection = client.get_collection(name=COLLECTION_NAME)

    model = get_embedding_model()
    query_embedding = model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    formatted = []
    for i in range(len(results["ids"][0])):
        formatted.append(
            {
                "id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
            }
        )
    return formatted


if __name__ == "__main__":
    collection = ingest_paper(force_reingest=True)
    print(f"\nTotal documents in collection: {collection.count()}")

    test_queries = [
        "What is self-attention?",
        "What is the Transformer architecture?",
        "How does multi-head attention work?",
    ]
    for q in test_queries:
        print(f"\nQuery: {q}")
        results = query_vector_store(q, n_results=3)
        for r in results:
            print(f"  [{r['distance']:.4f}] {r['text'][:100]}...")
