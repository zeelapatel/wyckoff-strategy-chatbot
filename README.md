# Wyckoff Trading Chatbot

A RAG (Retrieval-Augmented Generation) chatbot for answering questions about the Wyckoff trading method.

## Project Structure

```
wcoff_chatbot/
├── app.py                      # Main Streamlit application entry point
├── requirements.txt            # Python dependencies
├── data/                       # Data folder for documents (PDF, CSV, TXT, DOCX)
├── src/                        # Source code modules
│   ├── __init__.py
│   ├── config.py              # Configuration constants
│   ├── document_loader.py     # Document loading utilities
│   ├── text_chunker.py        # Text chunking utilities
│   └── rag_system.py          # RAG system implementation
└── utils/                      # Utility modules
    ├── __init__.py
    └── ui_components.py       # UI components and styling
```

## Features

- **Multi-format Support**: Loads PDF, CSV, TXT, and DOCX files from the `data/` folder
- **LLM Integration**: Uses OpenAI GPT-3.5-turbo for intelligent response generation
- **Semantic Search**: Uses sentence transformers for document retrieval
- **Document Chunking**: Splits documents into manageable chunks for better retrieval
- **RAG Pipeline**: Retrieval-Augmented Generation for accurate, context-aware responses

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Set up your OpenAI API key (optional, can be set in the app sidebar):
```bash
export OPENAI_API_KEY=your_api_key_here
```

3. Place your documents in the `data/` folder

## Usage

Run the Streamlit app:
```bash
streamlit run app.py
```

## Configuration

Edit `src/config.py` to customize:
- LLM model (default: gpt-3.5-turbo)
- Chunk size and overlap
- Retrieval parameters
- System prompts

## Supported File Types

- PDF (`.pdf`)
- CSV (`.csv`)
- Text files (`.txt`)
- Word documents (`.docx`)

