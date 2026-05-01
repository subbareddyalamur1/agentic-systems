# HR Policy RAG Assistant

A Retrieval-Augmented Generation (RAG) powered chatbot for InnoTech Solutions' internal HR policies.

## Features
- Persistent vector database using ChromaDB.
- Local embeddings using Sentence Transformers (`all-MiniLM-L6-v2`).
- Grounded generation using local Ollama LLM (`gemma3:1b`).
- Side-by-side comparison between RAG-enabled and plain LLM responses.

## Setup
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Ensure Ollama is running locally with the `gemma3:1b` model pulled.
3. Run the script:
   ```bash
   python hr_policy_rag.py
   ```
