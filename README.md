# Simple RAG App (Terminal)

A minimal Retrieval-Augmented Generation (RAG) application that runs entirely in the terminal. Load PDF or TXT documents and ask questions about them using local LLMs via Ollama.

## Prerequisites

- Python 3.8+
- [Ollama](https://ollama.ai/) installed and running
- A model pulled in Ollama (default: `mistral`)

## Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/rag-app.git
cd rag-app
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Make sure Ollama is running:
```bash
ollama serve
```

4. Pull a model (if you haven't already):
```bash
ollama pull mistral
```

## Usage

Run the app:
```bash
python main.py
```

### Commands

| Command | Description |
|---------|-------------|
| `load <file_path>` | Load a PDF or TXT file |
| `ask <question>` | Ask a question about loaded documents |
| `clear` | Clear all loaded documents |
| `quit` | Exit the app |

You can also just type your question directly (without `ask`) once documents are loaded.

### Example

```
> load /path/to/document.pdf
Loading '/path/to/document.pdf'...
Split into 15 chunks.
Successfully loaded 'document.pdf'!

> What is this document about?

Thinking...

Answer: This document is about...
```

## Configuration

To use a different Ollama model, edit the `MODEL_NAME` variable in `main.py`:

```python
MODEL_NAME = "mistral"  # Change to your preferred model
```

## How It Works

1. **Document Loading**: PDFs and TXT files are loaded and split into chunks
2. **Embedding**: Chunks are embedded using Ollama's embedding model
3. **Storage**: Embeddings are stored in ChromaDB (persisted locally in `./chroma_db`)
4. **Retrieval**: When you ask a question, relevant chunks are retrieved
5. **Generation**: The LLM generates an answer based on the retrieved context

## Tech Stack

- [LangChain](https://langchain.com/) - LLM framework
- [Ollama](https://ollama.ai/) - Local LLM runtime
- [ChromaDB](https://www.trychroma.com/) - Vector database
- [PyPDF](https://pypdf.readthedocs.io/) - PDF parsing
