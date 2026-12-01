import tempfile
from pathlib import Path

import streamlit as st

from rag_pipeline import RAGPipeline
from document_processor import DocumentProcessor
from pdf_processor import PDFProcessor

st.set_page_config(
    page_title="Neural RAG Engine",
    page_icon="🧠",
    layout="wide"
)

st.title("Neural RAG Engine")
st.caption("Local AI-powered document intelligence")

with st.sidebar:
    st.header("Configuration")

    model = st.selectbox(
        "Language Model",
        ["qwen2.5:1.5b"]
    )

    top_k = st.slider("Retrieved Sources", 1, 10, 3)

    uploaded = st.file_uploader(
        "Upload a document",
        type=["pdf", "txt"]
    )

@st.cache_resource(max_entries=2)
def build_pipeline(documents, model_name):
    return RAGPipeline(list(documents), model_name)

documents = [
    "Retrieval augmented generation combines retrieval and language generation.",
    "Hybrid retrieval combines lexical and semantic search.",
    "Ollama enables local language model inference.",
    "Transformer embeddings represent semantic meaning.",
    "FastAPI provides Python REST API capabilities."
]

if uploaded:
    try:
        if uploaded.name.lower().endswith(".pdf"):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "document.pdf"
                path.write_bytes(uploaded.getvalue())

                documents = [
                    item["text"]
                    for item in PDFProcessor().process(path)
                ]
        else:
            text = uploaded.getvalue().decode("utf-8-sig")
            documents = DocumentProcessor().chunk(text)

        st.sidebar.success(
            f"{len(documents)} document chunks loaded"
        )
    except Exception as exc:
        st.error(f"Document processing failed: {exc}")
        st.stop()

if not documents:
    st.warning("No readable document text was found.")
    st.stop()

col1, col2, col3 = st.columns(3)

col1.metric("Document Chunks", len(documents))
col2.metric("Retrieval", "Hybrid")
col3.metric("Inference", "Local")

question = st.text_area(
    "Ask your document a question",
    placeholder="What is this document about?"
)

if st.button("Generate Answer", type="primary"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        try:
            with st.spinner("Retrieving context and generating answer..."):
                pipeline = build_pipeline(tuple(documents), model)
                result = pipeline.ask(question, top_k)

            st.subheader("AI Answer")
            st.write(result["answer"])

            st.subheader("Retrieved Sources")

            for index, source in enumerate(result["sources"], 1):
                with st.expander(f"Source {index}"):
                    st.write(source["document"])
                    st.caption(
                        f"Fusion score: {source['score']:.6f}"
                    )
        except Exception as exc:
            st.error(f"Inference failed: {exc}")

st.divider()
st.caption(
    "Powered by Sentence Transformers, scikit-learn and Ollama."
)
