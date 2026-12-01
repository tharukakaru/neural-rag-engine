# Neural RAG Engine

![Python](https://img.shields.io/badge/Python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Framework-009688)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-scikit--learn-orange)
![CI](https://github.com/tharukakaru/neural-rag-engine/actions/workflows/ci.yml/badge.svg)
![Status](https://img.shields.io/badge/Status-Active%20Development-green)

## Overview

A modular document retrieval and RAG experimentation toolkit built using Python, FastAPI and scikit-learn.

The current implementation uses TF-IDF vectorization and cosine similarity for document retrieval and relevance ranking.

## Key Features

- Document indexing and vectorization
- Cosine similarity ranking
- Configurable top-k retrieval
- REST API with FastAPI
- Interactive Swagger documentation
- Automated unit testing
- GitHub Actions continuous integration

## System Architecture

    Input Documents
          |
          v
    TF-IDF Vectorization
          |
          v
    Document Index
          |
          v
    Cosine Similarity Ranking <--- User Query
          |
          v
    Ranked Results
          |
          v
    FastAPI Response

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.12 |
| Machine Learning | scikit-learn |
| Retrieval | TF-IDF |
| Ranking | Cosine Similarity |
| Backend | FastAPI |
| Server | Uvicorn |
| Testing | unittest |
| CI | GitHub Actions |

## Getting Started

    git clone https://github.com/tharukakaru/neural-rag-engine.git
    cd neural-rag-engine
    pip install -r requirements.txt
    python demo.py

## Run the API

    python -m uvicorn api:app --port 8000

Swagger documentation: http://localhost:8000/docs

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | Service status |
| GET | /health | Health check |
| POST | /search | Document retrieval |

## Automated Testing

    python -m unittest discover -v

The initial five retrieval unit tests have passed locally.

## Roadmap

- [x] Core retrieval engine
- [x] REST API
- [x] Automated testing
- [x] Continuous integration
- [ ] Neural embeddings
- [ ] Hybrid search
- [ ] LLM integration
- [ ] Document ingestion
- [ ] Docker deployment
- [ ] Retrieval benchmarking

## Project Status

Active development. This version implements lexical retrieval.
Neural retrieval and generative capabilities are planned extensions.
