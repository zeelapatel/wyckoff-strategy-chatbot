"""RAG (Retrieval-Augmented Generation) system for Wyckoff chatbot"""

import os
import numpy as np
import streamlit as st
from pathlib import Path
from typing import Optional
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from openai import OpenAI
from dotenv import load_dotenv

from src.document_loader import DocumentLoader
from src.text_chunker import TextChunker
from src.backtest import WyckoffBacktest
from src.config import (
    EMBEDDING_MODEL,
    LLM_MODEL,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    TOP_K_RETRIEVAL,
    TOP_K_CONTEXT,
    DATA_FOLDER,
    SUPPORTED_EXTENSIONS,
    SYSTEM_PROMPT
)


class WyckoffRAG:
    """RAG system for Wyckoff trading method chatbot"""
    
    def __init__(self):
        self.embedding_model = None
        self.llm_client = None
        self.documents = []
        self.chunks = []
        self.embeddings = None
        self.chunker = TextChunker(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        self.backtest_engine = None
        
    @st.cache_resource
    def load_embedding_model(_self):
        """Load the sentence transformer model"""
        return SentenceTransformer(EMBEDDING_MODEL)
    
    def initialize_llm(self, api_key=None):
        """Initialize LLM client"""
        if api_key:
            api_key = api_key.strip()
            if api_key:
                try:
                    self.llm_client = OpenAI(api_key=api_key)
                    return True
                except Exception as e:
                    st.error(f"Error initializing OpenAI client: {e}")
                    return False
        
        # Try to get from environment (reload .env to ensure latest)
        # Try multiple possible locations for .env file
        base_dir = os.path.dirname(os.path.dirname(__file__))
        env_paths = [
            os.path.join(base_dir, '.env'),
            '.env',
            os.path.expanduser('~/.env'),
        ]
        
        for env_path in env_paths:
            if os.path.exists(env_path):
                load_dotenv(dotenv_path=env_path, override=True)
                break
        else:
            # Try default load_dotenv() which searches for .env
            load_dotenv(override=True)
        
        # Get API key from environment, strip whitespace
        api_key = os.getenv('OPENAI_API_KEY', '').strip()
        
        if not api_key:
            # Try session state as fallback
            api_key = st.session_state.get('openai_api_key', '').strip()
        
        if api_key:
            try:
                self.llm_client = OpenAI(api_key=api_key)
                return True
            except Exception as e:
                st.error(f"Error initializing OpenAI client: {e}")
                return False
        else:
            st.warning("OpenAI API key not found. Please set it in .env file or in the sidebar.")
            return False
    
    @st.cache_data
    def load_all_files(_self, data_folder=DATA_FOLDER):
        """Load all supported files from data folder"""
        documents = []
        data_path = Path(data_folder)
        
        if not data_path.exists():
            st.error(f"Data folder '{data_folder}' not found!")
            return []
        
        files_loaded = []
        
        for file_path in data_path.iterdir():
            if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                try:
                    doc = DocumentLoader.load_file(str(file_path))
                    if doc and doc['text']:
                        documents.append(doc)
                        files_loaded.append(file_path.name)
                except Exception as e:
                    st.warning(f"Error loading {file_path.name}: {e}")
        
        if files_loaded:
            st.success(f"Loaded {len(files_loaded)} file(s): {', '.join(files_loaded)}")
        else:
            st.warning("No supported files found in data folder!")
        
        return documents
    
    def create_chunks(self, documents):
        """Create chunks from all documents"""
        all_chunks = []
        for doc in documents:
            chunks = self.chunker.chunk_text(
                doc['text'],
                metadata={
                    'file_name': doc['file_name'],
                    'file_path': doc['file_path'],
                    'file_type': doc['file_type']
                }
            )
            all_chunks.extend(chunks)
        return all_chunks
    
    @st.cache_data
    def create_embeddings(_self, _model, chunks):
        """Create embeddings for all chunks"""
        texts = [chunk['text'] for chunk in chunks]
        if not texts:
            return None
        embeddings = _model.encode(texts, convert_to_tensor=False, show_progress_bar=True)
        return embeddings
    
    def retrieve_relevant_context(self, query, top_k=TOP_K_RETRIEVAL):
        """Retrieve most relevant chunks based on semantic similarity"""
        if self.embeddings is None or len(self.chunks) == 0:
            return []
        
        # Encode the query
        query_embedding = self.embedding_model.encode([query], convert_to_tensor=False)
        
        # Calculate cosine similarity
        similarities = cosine_similarity(query_embedding, self.embeddings)[0]
        
        # Get top-k indices
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        # Get relevant contexts
        relevant_contexts = []
        for idx in top_indices:
            chunk = self.chunks[idx]
            relevant_contexts.append({
                'text': chunk['text'],
                'metadata': chunk['metadata'],
                'similarity': float(similarities[idx])
            })
        
        return relevant_contexts
    
    def detect_stock_symbol(self, query: str) -> Optional[str]:
        """
        Detect stock symbol in user query.
        
        Args:
            query: User's question
        
        Returns:
            Stock symbol if detected, None otherwise
        """
        import re
        
        # Common stock name mappings
        # Note: Google/Alphabet has two tickers: GOOGL (Class A with voting) and GOOG (Class C without voting)
        # Defaulting to GOOGL as it's more commonly used
        stock_mappings = {
            'google': 'GOOGL',  # Alphabet Class A (with voting rights)
            'alphabet': 'GOOGL',  # Alphabet Class A (with voting rights)
            'googl': 'GOOGL',  # Direct ticker reference
            'goog': 'GOOG',  # Alphabet Class C (without voting rights)
            'apple': 'AAPL',
            'microsoft': 'MSFT',
            'amazon': 'AMZN',
            'meta': 'META',
            'facebook': 'META',
            'tesla': 'TSLA',
            'nvidia': 'NVDA',
            'netflix': 'NFLX',
            'disney': 'DIS',
            'jpmorgan': 'JPM',
            'bank of america': 'BAC',
            'goldman sachs': 'GS',
            'walmart': 'WMT',
            'coca cola': 'KO',
            'pepsi': 'PEP',
            'mcdonalds': 'MCD',
            'starbucks': 'SBUX'
        }
        
        query_lower = query.lower()
        
        # Check for stock name mappings
        for name, symbol in stock_mappings.items():
            if name in query_lower:
                return symbol
        
        # Check for ticker symbols (1-5 uppercase letters, possibly with dots)
        # Pattern matches: word boundaries, standalone uppercase letters (1-5 chars)
        # Also handles cases like "GOOGL stock" or "with AAPL" or "MSFT"
        ticker_pattern = r'\b([A-Z]{1,5})\b'
        query_upper = query.upper()
        matches = re.findall(ticker_pattern, query_upper)
        
        # Filter out common words that might match
        common_words = {
            'THE', 'AND', 'FOR', 'ARE', 'BUT', 'NOT', 'YOU', 'ALL', 'CAN', 'HER', 
            'WAS', 'ONE', 'OUR', 'OUT', 'DAY', 'GET', 'HAS', 'HIM', 'HIS', 'HOW', 
            'ITS', 'MAY', 'NEW', 'NOW', 'OLD', 'SEE', 'TWO', 'WHO', 'WAY', 'USE', 
            'YOUR', 'WHAT', 'WHEN', 'WITH', 'THIS', 'THAT', 'THEY', 'THEM', 'THESE', 
            'THOSE', 'WOULD', 'COULD', 'SHOULD', 'ABOUT', 'AFTER', 'BEFORE', 'DURING', 
            'WHILE', 'UNTIL', 'SINCE', 'FROM', 'INTO', 'OVER', 'UNDER', 'ABOVE', 
            'BELOW', 'BETWEEN', 'AMONG', 'THROUGH', 'ACROSS', 'BEHIND', 'BESIDE',
            'I', 'A', 'AN', 'AS', 'AT', 'BE', 'BY', 'DO', 'GO', 'IF', 'IS', 'IT',
            'ME', 'MY', 'NO', 'OF', 'ON', 'OR', 'SO', 'TO', 'UP', 'WE', 'YES'
        }
        
        # Also check for common stock-related words that might be confused
        stock_context_words = {'STOCK', 'STOCKS', 'SHARE', 'SHARES', 'TICKER', 'SYMBOL'}
        
        for match in matches:
            # Skip if it's a common word
            if match in common_words:
                continue
            
            # Prefer longer matches (3-5 chars are more likely to be tickers)
            # But also accept 1-2 char matches if they're valid tickers
            if len(match) >= 3:
                # Check if it's not immediately followed by stock-related words (to avoid false positives)
                match_idx = query_upper.find(match)
                if match_idx != -1:
                    # Check surrounding context
                    after_match = query_upper[match_idx + len(match):match_idx + len(match) + 10].strip()
                    # If followed by "STOCK" or similar, it's likely a ticker
                    if any(word in after_match for word in stock_context_words) or len(match) >= 4:
                        return match
            
            # For 1-2 character matches, be more strict - only if it's a known single-letter ticker
            # or if it appears in a stock context
            if len(match) <= 2:
                match_idx = query_upper.find(match)
                if match_idx != -1:
                    after_match = query_upper[match_idx + len(match):match_idx + len(match) + 10].strip()
                    # Only accept if explicitly mentioned with "stock" or similar
                    if any(word in after_match for word in stock_context_words):
                        return match
        
        return None
    
    def generate_response(self, query, relevant_contexts):
        """Generate response using LLM based on retrieved contexts"""
        if not self.llm_client:
            return "LLM not initialized. Please set OpenAI API key in the sidebar.", "Error", relevant_contexts
        
        # Detect stock symbol in query
        stock_symbol = self.detect_stock_symbol(query)
        stock_analysis = None
        
        # If stock detected, run analysis
        if stock_symbol:
            try:
                if self.backtest_engine is None:
                    self.backtest_engine = WyckoffBacktest()
                
                stock_analysis = self.backtest_engine.get_current_signals(stock_symbol)
                
                # If analysis failed (returned None), add a note to the response
                if stock_analysis is None:
                    # Still continue but we'll mention the issue in the response
                    pass
            except Exception as e:
                # Continue without analysis if it fails
                stock_analysis = None
        
        # If stock was detected but analysis failed, provide helpful message
        if stock_symbol and stock_analysis is None:
            return f"I detected you're asking about {stock_symbol} stock, but I couldn't retrieve data for it. The stock may be delisted, the symbol may be incorrect, or there may be a data issue. Please verify the stock symbol and try again.", "Error", []
        
        if not relevant_contexts and not stock_analysis:
            return "I couldn't find relevant information to answer your question. Please try rephrasing or ask about Wyckoff trading method.", "Unknown", []
        
        # Build context from retrieved chunks
        context_text = "\n\n".join([
            f"[Source: {ctx['metadata']['file_name']}]\n{ctx['text']}"
            for ctx in relevant_contexts[:TOP_K_CONTEXT]
        ]) if relevant_contexts else "General Wyckoff trading method knowledge."
        
        # Add stock analysis to context if available
        analysis_text = ""
        if stock_analysis:
            analysis_text = f"""

CURRENT STOCK ANALYSIS FOR {stock_analysis['stock_symbol']}:
- Current Price: ${stock_analysis['current_price']:.2f}
- Wyckoff Recommendation: {stock_analysis['recommendation']}
- Reasoning: {'; '.join(stock_analysis['reasoning'])}
- Recent Signals: Spring={stock_analysis['recent_spring']}, Breakout={stock_analysis['recent_breakout']}, Exit={stock_analysis['recent_exit']}
- Current Position: {'LONG' if stock_analysis['current_position'] == 1 else 'CASH'}
- Support Level: ${stock_analysis['range_low']:.2f} (Range Low)
- Resistance Level: ${stock_analysis['range_high']:.2f} (Range High)
- Strategy Performance (last 180 days): {stock_analysis['strategy_return']:.2%}
- Buy-and-Hold Performance: {stock_analysis['buyhold_return']:.2%}

Based on this analysis, provide a clear trading recommendation (BUY/HOLD/SELL/WAIT) using Wyckoff principles."""
        
        # Create prompt for LLM
        user_prompt = f"""Based on the following context about Wyckoff trading method, please answer this question:

Context:
{context_text}{analysis_text}

Question: {query}

Please provide a comprehensive and accurate answer based on the context provided. If stock analysis is included, incorporate it into your recommendation."""
        
        try:
            response = self.llm_client.chat.completions.create(
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=LLM_TEMPERATURE,
                max_tokens=LLM_MAX_TOKENS
            )
            
            answer = response.choices[0].message.content
            
            # Extract source files
            source_files = list(set([ctx['metadata']['file_name'] for ctx in relevant_contexts]))
            label = ", ".join(source_files[:3])  # Show up to 3 source files
            
            return answer, label, relevant_contexts
            
        except Exception as e:
            st.error(f"Error generating response: {e}")
            # Fallback to simple response
            if relevant_contexts and relevant_contexts[0]['similarity'] > 0.7:
                return relevant_contexts[0]['text'], relevant_contexts[0]['metadata']['file_name'], relevant_contexts
            else:
                return "I encountered an error while generating a response. Please try again.", "Error", relevant_contexts


def initialize_rag():
    """Initialize RAG system"""
    if 'rag' not in st.session_state:
        with st.spinner("Loading Wyckoff knowledge base..."):
            rag = WyckoffRAG()
            rag.embedding_model = rag.load_embedding_model()
            
            # Load all files from data folder
            rag.documents = rag.load_all_files(DATA_FOLDER)
            
            if rag.documents:
                # Create chunks
                rag.chunks = rag.create_chunks(rag.documents)
                
                # Create embeddings
                if rag.chunks:
                    rag.embeddings = rag.create_embeddings(rag.embedding_model, rag.chunks)
                    st.session_state.rag = rag
                    st.session_state.data_loaded = True
                else:
                    st.error("No text content found in loaded files.")
                    st.session_state.data_loaded = False
            else:
                st.session_state.data_loaded = False

