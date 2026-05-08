"""Generate architecture diagram of the RAG pipeline."""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

DIAGRAMS_DIR = os.path.join(os.path.dirname(__file__), "..", "diagrams")


def draw_rounded_box(ax, x, y, width, height, text, color, text_color="white",
                     fontsize=10, alpha=0.95):
    """Draw a rounded rectangle with centered text."""
    box = FancyBboxPatch(
        (x - width / 2, y - height / 2),
        width,
        height,
        boxstyle="round,pad=0.15",
        facecolor=color,
        edgecolor="white",
        linewidth=1.5,
        alpha=alpha,
    )
    ax.add_patch(box)
    ax.text(
        x, y, text,
        ha="center", va="center",
        fontsize=fontsize, fontweight="bold",
        color=text_color,
        wrap=True,
    )
    return box


def draw_arrow(ax, start_xy, end_xy, color="#555555"):
    """Draw a curved arrow between two points."""
    arrow = FancyArrowPatch(
        start_xy, end_xy,
        arrowstyle="-|>",
        mutation_scale=15,
        linewidth=2,
        color=color,
        connectionstyle="arc3,rad=0.0",
    )
    ax.add_patch(arrow)


def generate_rag_pipeline_diagram(output_path=None):
    """Generate and save the RAG pipeline architecture diagram."""
    if output_path is None:
        os.makedirs(DIAGRAMS_DIR, exist_ok=True)
        output_path = os.path.join(DIAGRAMS_DIR, "rag_pipeline_architecture.png")

    fig, ax = plt.subplots(1, 1, figsize=(18, 14))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 14)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor("#1a1a2e")

    # Title
    ax.text(
        9, 13.3,
        "RAG Pipeline Architecture",
        ha="center", va="center",
        fontsize=22, fontweight="bold",
        color="#e0e0e0",
    )
    ax.text(
        9, 12.8,
        '"Attention Is All You Need" Question Answering System',
        ha="center", va="center",
        fontsize=13,
        color="#aaaaaa",
        style="italic",
    )

    # Colors
    c_input = "#e74c3c"
    c_process = "#3498db"
    c_store = "#2ecc71"
    c_model = "#9b59b6"
    c_output = "#f39c12"
    c_data = "#1abc9c"

    # === INGESTION PIPELINE (Top) ===
    ax.text(
        4.5, 12.0,
        "INGESTION PIPELINE (Offline)",
        ha="center", va="center",
        fontsize=12, fontweight="bold",
        color="#e74c3c",
    )

    # PDF Source
    draw_rounded_box(ax, 1.5, 11.0, 2.4, 0.9,
                     "PDF Paper\n(Attention Is All\nYou Need)", c_input, fontsize=8)

    # PDF Extractor
    draw_rounded_box(ax, 4.5, 11.0, 2.2, 0.9,
                     "PDF Extractor\n(PyMuPDF)", c_process, fontsize=9)

    # Two outputs from extractor
    draw_rounded_box(ax, 4.5, 9.5, 2.2, 0.8,
                     "Text Content\n(15 pages)", c_data, fontsize=9)

    draw_rounded_box(ax, 7.8, 11.0, 2.2, 0.8,
                     "Figures & Diagrams\n(6 images)", c_data, fontsize=9)

    # Text Splitter
    draw_rounded_box(ax, 4.5, 8.2, 2.4, 0.8,
                     "Text Chunking\n(RecursiveCharacter\nTextSplitter)", c_process, fontsize=8)

    # Embedding Model
    draw_rounded_box(ax, 4.5, 6.8, 2.4, 0.8,
                     "Embedding Model\n(all-MiniLM-L6-v2)", c_model, fontsize=8)

    # ChromaDB
    draw_rounded_box(ax, 4.5, 5.3, 2.6, 1.0,
                     "ChromaDB\nVector Database\n(Persistent Storage)", c_store, fontsize=9)

    # Arrows for ingestion
    draw_arrow(ax, (2.7, 11.0), (3.4, 11.0), "#e74c3c")
    draw_arrow(ax, (5.6, 11.0), (6.7, 11.0), "#3498db")
    draw_arrow(ax, (4.5, 10.55), (4.5, 9.9), "#3498db")
    draw_arrow(ax, (4.5, 9.1), (4.5, 8.6), "#1abc9c")
    draw_arrow(ax, (4.5, 7.8), (4.5, 7.2), "#3498db")
    draw_arrow(ax, (4.5, 6.4), (4.5, 5.8), "#9b59b6")

    # === QUERY PIPELINE (Bottom) ===
    ax.text(
        12.5, 12.0,
        "QUERY PIPELINE (Online)",
        ha="center", va="center",
        fontsize=12, fontweight="bold",
        color="#2ecc71",
    )

    # User Question
    draw_rounded_box(ax, 12.5, 11.0, 2.2, 0.8,
                     "User Question", c_input, fontsize=10)

    # Query Embedding
    draw_rounded_box(ax, 12.5, 9.5, 2.4, 0.8,
                     "Query Embedding\n(all-MiniLM-L6-v2)", c_model, fontsize=8)

    # Similarity Search
    draw_rounded_box(ax, 12.5, 8.0, 2.4, 0.8,
                     "Cosine Similarity\nSearch (Top-K)", c_process, fontsize=9)

    # Retrieved Context
    draw_rounded_box(ax, 12.5, 6.5, 2.4, 0.8,
                     "Retrieved Context\n(Relevant Chunks)", c_data, fontsize=9)

    # Prompt Builder
    draw_rounded_box(ax, 12.5, 5.0, 2.4, 0.8,
                     "Prompt Builder\n(Context + Question)", c_process, fontsize=9)

    # LLM
    draw_rounded_box(ax, 12.5, 3.5, 2.6, 1.0,
                     "Language Model\n(Flan-T5 / OpenAI)", c_model, fontsize=9)

    # Answer
    draw_rounded_box(ax, 12.5, 2.0, 2.2, 0.8,
                     "Generated Answer\n+ Sources + Figures", c_output, fontsize=9)

    # Streamlit UI
    draw_rounded_box(ax, 12.5, 0.7, 2.4, 0.8,
                     "Streamlit UI\n(Interactive Chat)", c_output, fontsize=9)

    # Arrows for query pipeline
    draw_arrow(ax, (12.5, 10.6), (12.5, 9.9), "#e74c3c")
    draw_arrow(ax, (12.5, 9.1), (12.5, 8.4), "#9b59b6")
    draw_arrow(ax, (12.5, 7.6), (12.5, 6.9), "#3498db")
    draw_arrow(ax, (12.5, 6.1), (12.5, 5.4), "#1abc9c")
    draw_arrow(ax, (12.5, 4.6), (12.5, 4.0), "#3498db")
    draw_arrow(ax, (12.5, 3.0), (12.5, 2.4), "#9b59b6")
    draw_arrow(ax, (12.5, 1.6), (12.5, 1.1), "#f39c12")

    # Cross-pipeline arrow: ChromaDB -> Similarity Search
    arrow_cross = FancyArrowPatch(
        (5.8, 5.3), (11.3, 8.0),
        arrowstyle="-|>",
        mutation_scale=15,
        linewidth=2.5,
        color="#2ecc71",
        connectionstyle="arc3,rad=-0.2",
        linestyle="--",
    )
    ax.add_patch(arrow_cross)

    # Cross-pipeline arrow: Figures -> Answer
    arrow_figs = FancyArrowPatch(
        (8.9, 11.0), (11.8, 2.4),
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=1.5,
        color="#1abc9c",
        connectionstyle="arc3,rad=-0.15",
        linestyle=":",
    )
    ax.add_patch(arrow_figs)

    # Legend
    legend_items = [
        (c_input, "Input/Output"),
        (c_process, "Processing"),
        (c_store, "Vector Store"),
        (c_model, "ML Models"),
        (c_data, "Data"),
        (c_output, "Results/UI"),
    ]
    for i, (color, label) in enumerate(legend_items):
        patch = mpatches.FancyBboxPatch(
            (0.5 + i * 2.6, 0.2), 0.4, 0.3,
            boxstyle="round,pad=0.05",
            facecolor=color,
            edgecolor="white",
            linewidth=1,
        )
        ax.add_patch(patch)
        ax.text(
            1.1 + i * 2.6, 0.35,
            label,
            fontsize=8, color="#cccccc",
            va="center",
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor="#1a1a2e", edgecolor="none")
    plt.close()
    print(f"Architecture diagram saved to: {output_path}")
    return output_path


if __name__ == "__main__":
    generate_rag_pipeline_diagram()
