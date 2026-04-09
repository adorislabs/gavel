# Project Context — DRG Code Prediction Demo

## What this is
A demonstration reimplementing the prompt framework from Feng (2025), "Can LLMs effectively assist medical coding?" — but swapping in Gemini models and a RAG-based retrieval pipeline.

Paper: https://doi.org/10.21203/rs.3.rs-5750190/v1  
Original repo: https://github.com/yfeng002/gptmedicalcoding

## Core idea
Given a hospital **discharge summary** (free text), predict the correct **MS-DRG code** (integer label). The paper's approach:
1. Build a taxonomy of DRG codes with human-readable guideline descriptions (via meta-prompt)
2. At inference, retrieve semantically similar training examples (many-shot dynamic in-context learning)
3. Combine taxonomy + guidelines + retrieved examples + test input into one big prompt
4. Send to LLM → get predicted DRG code

## Our modifications
- **LLM**: Gemini 2.5 Flash for ALL tasks (guidelines, synthetic data, predictions) instead of GPT-4o
- **Embeddings**: local sentence-transformers (`all-MiniLM-L6-v2`) instead of sentence-T5-large
- **Scale**: top 10 DRG codes instead of 30
- **Data**: no MIMIC-IV access — using sample data from the paper's repo + synthetic test cases
- **RAG**: FAISS index over training discharge summaries for dynamic retrieval

## Top 10 DRG codes (from paper's DRG30.csv, most frequent)
392, 871, 885, 291, 470, 603, 292, 690, 683, 378

## Directory structure
```
sop rp1 demo/
├── CONTEXT.md              ← this file
├── requirements.txt
├── .env.example
├── config.py               ← model names, paths, hyperparams
├── data/
│   ├── fetch_repo_data.py  ← pulls CSVs/JSONs from GitHub
│   ├── synthetic_testgen.py← makes fake discharge summaries for demo
│   └── (downloaded: DRG30.csv, drg_34_dissection.csv, drg_guidelines.json, drg_samples.csv)
├── rag/
│   ├── embedder.py         ← builds FAISS index from training pool
│   └── retriever.py        ← given test input, fetch top-N similar examples
├── guidelines/
│   └── guideline_gen.py    ← meta-prompt: DRG definitions → classification guidelines
├── pipeline/
│   ├── prompt_builder.py   ← assembles full system + user prompt
│   ├── predictor.py        ← calls Gemini for predictions
│   └── evaluator.py        ← accuracy, top-k accuracy, macro-F1
├── run_pipeline.py         ← end-to-end orchestrator
└── demo.ipynb              ← presentation notebook
```

## Key decisions
- We keep the paper's prompt structure almost verbatim (system message w/ taxonomy, user message w/ examples + instructions)
- Guidelines are pre-generated in drg_guidelines.json from the repo; we also include the script showing how they'd be generated
- The synthetic test data is only for demo purposes — real eval would need MIMIC-IV
- All Gemini calls go through `google-genai` SDK

## Status
- [x] Data pipeline
- [x] RAG index (44 vectors, 384 dims)
- [x] Guideline generation (loaded from repo)
- [x] Prediction pipeline (Gemini 2.5 Flash)
- [x] Evaluation (80% top-1, 100% top-3, 0.600 macro-F1 on 5 samples)
- [x] Demo notebook
- [x] Presentation (presentation.tex)
