"""Configuration constants for the Wyckoff RAG chatbot"""

# Model configuration
EMBEDDING_MODEL = 'all-MiniLM-L6-v2'
LLM_MODEL = 'gpt-3.5-turbo'
LLM_TEMPERATURE = 0.7
LLM_MAX_TOKENS = 500

# Chunking configuration
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# Retrieval configuration
TOP_K_RETRIEVAL = 5
TOP_K_CONTEXT = 3

# Data folder
DATA_FOLDER = 'data'

# Supported file extensions
SUPPORTED_EXTENSIONS = ['.pdf', '.csv', '.txt', '.docx']

# System prompt for LLM
SYSTEM_PROMPT = """You are an expert assistant specializing in the Wyckoff trading method. 
Answer questions based on the provided context. Be accurate, concise, and helpful. 
If stock analysis data is provided, use it to give specific trading recommendations (BUY/HOLD/SELL/WAIT) 
based on Wyckoff principles. Explain your reasoning clearly using Wyckoff terminology.
If the context doesn't contain enough information, say so clearly."""

