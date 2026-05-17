"""RAG pipeline for answering questions about the Attention Is All You Need paper."""

import os
from typing import Optional

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, GenerationConfig

from src.pdf_extractor import get_all_figure_info
from src.vector_store import query_vector_store

DEFAULT_MODEL = "google/flan-t5-base"
FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "figures")


class RAGPipeline:
    """Retrieval-Augmented Generation pipeline for the Transformer paper."""

    def __init__(self, model_name: Optional[str] = None, use_openai: bool = False,
                 openai_api_key: Optional[str] = None):
        self.model_name = model_name or DEFAULT_MODEL
        self.use_openai = use_openai
        self.openai_api_key = openai_api_key
        self._generator = None

    def _get_generator(self):
        """Lazy-load the text generation model."""
        if self._generator is not None:
            return self._generator

        if self.use_openai and self.openai_api_key:
            self._generator = self._create_openai_generator()
        else:
            self._generator = self._create_local_generator()
        return self._generator

    def _create_local_generator(self):
        """Create a local HuggingFace model for generation."""
        print(f"Loading local model: {self.model_name}...")
        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        gen_config = GenerationConfig(max_new_tokens=512, do_sample=False)
        print("Model loaded successfully.")
        return {"model": model, "tokenizer": tokenizer, "gen_config": gen_config}

    def _create_openai_generator(self):
        """Create an OpenAI-based generator."""
        try:
            from langchain_community.llms import OpenAI

            return OpenAI(
                api_key=self.openai_api_key,
                model_name="gpt-3.5-turbo-instruct",
                max_tokens=512,
            )
        except ImportError:
            print("OpenAI not available, falling back to local model.")
            return self._create_local_generator()

    def retrieve(self, query: str, n_results: int = 5):
        """Retrieve relevant chunks from the vector store."""
        results = query_vector_store(query, n_results=n_results)
        return results

    def _check_figure_relevance(self, query: str, retrieved_chunks: list):
        """Check if any retrieved chunks reference figures."""
        figure_info = get_all_figure_info()
        relevant_figures = []

        query_lower = query.lower()
        figure_keywords = [
            "figure", "diagram", "architecture", "image", "visualization",
            "attention pattern", "model structure", "illustration",
        ]
        query_mentions_figure = any(kw in query_lower for kw in figure_keywords)

        for chunk in retrieved_chunks:
            metadata = chunk.get("metadata", {})
            if metadata.get("type") == "figure":
                filename = metadata.get("filename", "")
                if filename in figure_info:
                    relevant_figures.append(
                        {
                            "filename": filename,
                            "path": os.path.join(FIGURES_DIR, filename),
                            "info": figure_info[filename],
                        }
                    )

        if query_mentions_figure and not relevant_figures:
            for filename, info in figure_info.items():
                title_lower = info["title"].lower()
                desc_lower = info["description"].lower()
                if any(
                    term in title_lower or term in desc_lower
                    for term in query_lower.split()
                    if len(term) > 3
                ):
                    relevant_figures.append(
                        {
                            "filename": filename,
                            "path": os.path.join(FIGURES_DIR, filename),
                            "info": info,
                        }
                    )

        return relevant_figures

    def _build_prompt(self, query: str, context_chunks: list) -> str:
        """Build the prompt for the language model."""
        context_texts = []
        for chunk in context_chunks:
            page = chunk["metadata"].get("page_number", "?")
            context_texts.append(f"[Page {page}] {chunk['text']}")

        context = "\n\n".join(context_texts)

        prompt = (
            "You are a helpful research assistant. Answer the question based on "
            "the provided context from the paper 'Attention Is All You Need' by "
            "Vaswani et al. (2017). Be accurate, detailed, and cite specific "
            "sections when possible.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            "Answer:"
        )
        return prompt

    def generate_answer(self, query: str, context_chunks: list) -> str:
        """Generate an answer using the language model."""
        prompt = self._build_prompt(query, context_chunks)
        generator = self._get_generator()

        if self.use_openai and self.openai_api_key:
            response = generator.invoke(prompt)
            return response.strip()

        model = generator["model"]
        tokenizer = generator["tokenizer"]
        gen_config = generator["gen_config"]
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        outputs = model.generate(**inputs, generation_config=gen_config)
        return tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

    def query(self, question: str, n_results: int = 5):
        """Full RAG pipeline: retrieve context, check figures, generate answer."""
        retrieved = self.retrieve(question, n_results=n_results)

        relevant_figures = self._check_figure_relevance(question, retrieved)

        answer = self.generate_answer(question, retrieved)

        sources = []
        for chunk in retrieved:
            page = chunk["metadata"].get("page_number", "?")
            source_type = chunk["metadata"].get("type", "text")
            sources.append(
                {
                    "page": page,
                    "type": source_type,
                    "preview": chunk["text"][:150] + "..."
                    if len(chunk["text"]) > 150
                    else chunk["text"],
                    "distance": chunk["distance"],
                }
            )

        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "figures": relevant_figures,
        }


if __name__ == "__main__":
    rag = RAGPipeline()

    test_questions = [
        "What is the Transformer architecture?",
        "How does multi-head attention work?",
        "What are the key results on machine translation?",
    ]

    for q in test_questions:
        print(f"\n{'='*60}")
        print(f"Q: {q}")
        result = rag.query(q)
        print(f"A: {result['answer']}")
        print(f"Sources: {len(result['sources'])} chunks")
        if result["figures"]:
            print(f"Figures: {[f['info']['title'] for f in result['figures']]}")
