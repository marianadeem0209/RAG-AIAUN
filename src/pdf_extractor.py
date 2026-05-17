"""Extract text and figures from the 'Attention Is All You Need' PDF."""

import os
import fitz  # PyMuPDF

PAPER_PATH = os.path.join(
    os.path.dirname(__file__), "..", "data", "paper", "attention_is_all_you_need.pdf"
)
FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "figures")

FIGURE_METADATA = {
    "page3_fig1.png": {
        "title": "Figure 1: The Transformer - Model Architecture",
        "description": (
            "The Transformer model architecture showing the encoder-decoder structure "
            "with multi-head attention, feed-forward networks, positional encoding, "
            "and residual connections with layer normalization."
        ),
        "page": 3,
    },
    "page4_fig1.png": {
        "title": "Figure 2 (left): Scaled Dot-Product Attention",
        "description": (
            "Scaled Dot-Product Attention mechanism diagram showing the flow from "
            "Q, K, V inputs through MatMul, Scale, optional Mask, SoftMax, "
            "and final MatMul to produce the output."
        ),
        "page": 4,
    },
    "page4_fig2.png": {
        "title": "Figure 2 (right): Multi-Head Attention",
        "description": (
            "Multi-Head Attention mechanism diagram showing how multiple attention "
            "heads operate in parallel with linear projections, then concatenated "
            "and projected to produce the final output."
        ),
        "page": 4,
    },
}

ATTENTION_VIS_PAGES = {
    "page13_full.png": {
        "title": "Attention Visualizations - Encoder Self-Attention (1)",
        "description": (
            "Visualization of attention patterns from the encoder self-attention "
            "in layer 5 of 6, showing how different heads attend to different "
            "parts of the input sequence for long-distance dependencies."
        ),
        "page": 13,
    },
    "page14_full.png": {
        "title": "Attention Visualizations - Encoder Self-Attention (2)",
        "description": (
            "Additional attention visualization examples showing two different "
            "attention heads in layer 5, illustrating how the model learns "
            "different syntactic and semantic relationships."
        ),
        "page": 14,
    },
    "page15_full.png": {
        "title": "Attention Visualizations - Encoder Self-Attention (3)",
        "description": (
            "Further attention visualizations from the encoder, demonstrating "
            "the model's ability to attend to relevant positions across the "
            "input sequence with different attention patterns per head."
        ),
        "page": 15,
    },
}


def extract_text_from_pdf(pdf_path=None):
    """Extract all text from the PDF, organized by page."""
    if pdf_path is None:
        pdf_path = PAPER_PATH

    doc = fitz.open(pdf_path)
    pages = []
    for i, page in enumerate(doc):
        text = page.get_text()
        if text.strip():
            pages.append({"page_number": i + 1, "text": text.strip()})
    doc.close()
    return pages


def extract_figures(pdf_path=None, output_dir=None):
    """Extract embedded images and render diagram pages from the PDF."""
    if pdf_path is None:
        pdf_path = PAPER_PATH
    if output_dir is None:
        output_dir = FIGURES_DIR

    os.makedirs(output_dir, exist_ok=True)
    doc = fitz.open(pdf_path)
    extracted = []

    for i, page in enumerate(doc):
        images = page.get_images(full=True)
        for j, img in enumerate(images):
            xref = img[0]
            base_image = doc.extract_image(xref)
            image_bytes = base_image["image"]
            ext = base_image["ext"]
            filename = f"page{i+1}_fig{j+1}.{ext}"
            filepath = os.path.join(output_dir, filename)
            with open(filepath, "wb") as f:
                f.write(image_bytes)
            extracted.append(
                {
                    "filename": filename,
                    "path": filepath,
                    "page": i + 1,
                    "size": len(image_bytes),
                }
            )

    # Render attention visualization pages at high resolution
    vis_pages = [12, 13, 14]  # 0-indexed pages 13-15
    for page_num in vis_pages:
        if page_num < len(doc):
            page = doc[page_num]
            mat = fitz.Matrix(3, 3)
            pix = page.get_pixmap(matrix=mat)
            filename = f"page{page_num+1}_full.png"
            filepath = os.path.join(output_dir, filename)
            pix.save(filepath)
            extracted.append(
                {
                    "filename": filename,
                    "path": filepath,
                    "page": page_num + 1,
                    "type": "full_page_render",
                }
            )

    doc.close()
    return extracted


def get_all_figure_info():
    """Return metadata for all figures from the paper."""
    all_figures = {}
    all_figures.update(FIGURE_METADATA)
    all_figures.update(ATTENTION_VIS_PAGES)
    return all_figures


if __name__ == "__main__":
    pages = extract_text_from_pdf()
    print(f"Extracted text from {len(pages)} pages")
    for p in pages:
        print(f"  Page {p['page_number']}: {len(p['text'])} chars")

    figures = extract_figures()
    print(f"\nExtracted {len(figures)} figures")
    for f in figures:
        print(f"  {f['filename']} (page {f['page']})")
