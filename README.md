# Neural RAG Engine

![Python](https://img.shields.io/badge/Python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-API-green)
![PyTorch](https://img.shields.io/badge/PyTorch-AI-red)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B)
![Ollama](https://img.shields.io/badge/Ollama-Local_LLM-black)
![CI](https://github.com/tharukakaru/neural-rag-engine/actions/workflows/ci.yml/badge.svg)

An experimental local Retrieval-Augmented Generation framework
combining lexical search, transformer embeddings, hybrid retrieval
and local language model inference.

## Features

- TF-IDF lexical retrieval
- Transformer-based semantic retrieval
- Reciprocal Rank Fusion hybrid search
- Configurable overlapping document chunking
- PDF and text document ingestion
- Local LLM inference through Ollama
- Interactive Streamlit interface
- FastAPI retrieval API
- Retrieval evaluation and benchmarking
- Automated tests and GitHub Actions CI
- Docker deployment configuration

## Architecture

```mermaid
flowchart TD
    A[PDF or Text Document] --> B[Document Processor]
    B --> C[Text Chunks]
    Q[User Question] --> D[TF-IDF Retrieval]
    Q --> E[Neural Retrieval]
    C --> D
    C --> E
    D --> F[Reciprocal Rank Fusion]
    E --> F
    F --> G[Retrieved Context]
    G --> H[Ollama - Qwen 2.5]
    H --> I[Generated Answer]
    G --> J[Retrieved Sources]
```

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.12 |
| Lexical retrieval | scikit-learn |
| Embeddings | Sentence Transformers |
| Embedding model | all-MiniLM-L6-v2 |
| AI framework | PyTorch |
| Language model | Qwen 2.5 1.5B |
| Local inference | Ollama |
| Backend | FastAPI |
| Frontend | Streamlit |
| PDF processing | pypdf |
| CI/CD | GitHub Actions |

## Installation

Clone the repository:

```bash
git clone https://github.com/tharukakaru/neural-rag-engine.git
cd neural-rag-engine
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
pip install -r requirements-neural.txt
pip install -r requirements-ui.txt
```

Install Ollama separately and download the language model:

```bash
ollama pull qwen2.5:1.5b
```

## Running the Application

Start Ollama if it is not already running.

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

## REST API

```bash
python -m uvicorn api:app --port 8000
```

API documentation: http://localhost:8000/docs

The current REST API provides lexical retrieval.

## Run the RAG Demo

```bash
python rag_demo.py
```

## Run Automated Tests

```bash
python -m unittest discover -v
```

## Retrieval Benchmark

```bash
python benchmark.py
```

Results measured on a Ryzen 7 8845HS laptop with 16 GB RAM.

| Method | Recall@3 | Precision@3 | MRR | Latency |
|---|---:|---:|---:|---:|
| TF-IDF | 75% | 25% | 0.625 | 0.70 ms |
| Neural | 100% | 41.67% | 1.000 | 6.38 ms |
| Hybrid | 87.5% | 33.33% | 0.8333 | 7.36 ms |

These results represent a four-query demonstration benchmark,
not general retrieval accuracy.

## Docker

An experimental Docker configuration is included.

```bash
docker build -t neural-rag-engine .
docker run -p 8000:8000 neural-rag-engine
```

The container targets the retrieval API.
Container execution has not yet been validated.

## Limitations

- Scanned PDF documents require additional OCR support.
- Generated answers and citations may be inaccurate.
- Evaluation currently uses a small demonstration dataset.
- Neural and generative components require expanded test coverage.
- Docker deployment is not yet validated.

## Roadmap

- Persistent vector database integration
- Multi-document retrieval
- Streaming LLM responses
- Page-level source citations in the UI
- Expanded retrieval and generation evaluation
- Full RAG API integration
- Validated container deployment

## Project Status

Experimental AI engineering portfolio project.
