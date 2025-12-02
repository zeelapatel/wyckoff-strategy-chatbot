"""Main Streamlit application for Wyckoff Trading Chatbot"""

import streamlit as st
from datetime import datetime
import os
from dotenv import load_dotenv

from src.rag_system import initialize_rag
from src.config import DATA_FOLDER, SUPPORTED_EXTENSIONS
from src.backtest import WyckoffBacktest
from utils.ui_components import apply_custom_css, render_sidebar, render_backtest_sidebar, render_backtest_controls_main
from utils.visualizations import plot_pnl_comparison, display_metrics, display_fundamentals, plot_wyckoff_indicators

# Load environment variables from .env file (with explicit path)
# Try multiple possible locations for .env file
env_paths = [
    os.path.join(os.path.dirname(__file__), '.env'),  # Same directory as app.py
    '.env',  # Current working directory
    os.path.expanduser('~/.env'),  # Home directory
]

env_path = None
for path in env_paths:
    if os.path.exists(path):
        env_path = path
        break

if env_path:
    load_dotenv(dotenv_path=env_path, override=True)
else:
    # Try default load_dotenv() which searches for .env in current and parent directories
    load_dotenv(override=True)

# Page configuration
st.set_page_config(
    page_title="Wyckoff Trading Chatbot",
    page_icon="📈",
    layout="wide"
)

# Apply custom CSS
apply_custom_css()


def render_chat_interface(rag):
    """Render the chat interface"""
    # Initialize chat history
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    
    # Suggested questions section (only show when no messages)
    if len(st.session_state.messages) == 0:
        st.subheader("💡 Suggested Questions")
        suggested_questions = [
            "What should I do today with GOOGL stock?",
            "Explain the Wyckoff accumulation phase",
            "What is a Spring signal in Wyckoff method?",
            "How does Wyckoff detect distribution?",
            "What should I do today with AAPL stock?",
            "Explain the Wyckoff trading cycle"
        ]
        
        cols = st.columns(2)
        for idx, question in enumerate(suggested_questions):
            col = cols[idx % 2]
            if col.button(question, key=f"suggested_q_{idx}", use_container_width=True):
                # Store question to process
                st.session_state.pending_question = question
                st.rerun()
        
        st.divider()
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "label" in message and message["label"] != "Error":
                st.caption(f"📁 Sources: {message['label']}")
    
    # Chat input - always available (users can type their own questions)
    user_input = st.chat_input("Ask me about Wyckoff trading method...")
    
    # Handle pending question from suggested questions (if button was clicked)
    if 'pending_question' in st.session_state:
        prompt = st.session_state.pending_question
        del st.session_state.pending_question
    # Or use what user typed
    elif user_input:
        prompt = user_input
    else:
        prompt = None
    
    if prompt:
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            # Check if stock symbol is detected
            stock_symbol = rag.detect_stock_symbol(prompt) if hasattr(rag, 'detect_stock_symbol') else None
            
            with st.spinner("Analyzing..." if stock_symbol else "Thinking..."):
                # Ensure LLM is initialized if API key is available
                if st.session_state.get('openai_api_key') and not rag.llm_client:
                    rag.initialize_llm(st.session_state.get('openai_api_key'))
                
                # Retrieve relevant contexts
                relevant_contexts = rag.retrieve_relevant_context(prompt, top_k=5)
                
                # Generate response (will automatically run stock analysis if symbol detected)
                response, label, contexts = rag.generate_response(prompt, relevant_contexts)
                
                st.markdown(response)
                if label and label != "Error":
                    st.caption(f"📁 Sources: {label}")
                
                # Show relevant sources
                if contexts:
                    with st.expander("🔍 View Related Sources"):
                        for i, ctx in enumerate(contexts[:3], 1):
                            st.write(f"**Source {i}** from *{ctx['metadata']['file_name']}* (Similarity: {ctx['similarity']:.2f})")
                            st.write(f"```\n{ctx['text'][:200]}...\n```")
                            st.divider()
        
        # Add assistant response to chat history
        st.session_state.messages.append({
            "role": "assistant", 
            "content": response,
            "label": label
        })


def render_backtest_interface():
    """Render the backtest and fundamentals interface"""
    # Render backtest controls in main area
    result = render_backtest_controls_main()
    
    if result is None:
        st.info("👈 Configure backtest parameters above to get started.")
        return
    
    stock_symbol, start_date, end_date, show_fundamentals, run_backtest = result
    
    if not stock_symbol:
        st.info("👈 Enter a stock symbol above to begin.")
        return
    
    # Initialize backtest engine
    if 'backtest_engine' not in st.session_state:
        st.session_state.backtest_engine = WyckoffBacktest()
    
    backtest_engine = st.session_state.backtest_engine
    
    # Check if we should run backtest (button was clicked) or display existing results
    should_run = run_backtest
    has_results = st.session_state.get('backtest_results') is not None
    
    # Check if parameters changed and we need to rerun
    if has_results:
        existing_results = st.session_state.backtest_results
        params_changed = (
            existing_results.get('stock_symbol') != stock_symbol or
            existing_results.get('start_date') != start_date.strftime("%Y-%m-%d") or
            existing_results.get('end_date') != end_date.strftime("%Y-%m-%d")
        )
        if params_changed:
            st.session_state.backtest_results = None
            has_results = False
    
    # Run backtest when button is clicked or display existing results
    if should_run or has_results:
        if run_backtest:
            with st.spinner(f"Running backtest for {stock_symbol}..."):
                try:
                    start_str = start_date.strftime("%Y-%m-%d")
                    end_str = end_date.strftime("%Y-%m-%d")
                    
                    df, metrics = backtest_engine.run_backtest(stock_symbol, start_str, end_str)
                    
                    # Store results in session state
                    st.session_state.backtest_results = {
                        'df': df,
                        'metrics': metrics,
                        'stock_symbol': stock_symbol,
                        'start_date': start_str,
                        'end_date': end_str
                    }
                    
                    st.success(f"Backtest completed for {stock_symbol}!")
                    st.session_state.run_backtest_clicked = False  # Reset button state
                    
                except Exception as e:
                    st.error(f"Error running backtest: {str(e)}")
                    st.session_state.backtest_results = None
                    st.session_state.run_backtest_clicked = False
                    return
        
        # Display results if available
        if st.session_state.get('backtest_results') is not None:
            results = st.session_state.backtest_results
            df = results['df']
            metrics = results['metrics']
            symbol = results['stock_symbol']
            
            # Display Wyckoff Indicators Chart
            st.subheader("📈 Wyckoff Indicators Chart")
            st.write("Trading signals (Spring, Breakout, Exit) overlaid on price chart:")
            fig_indicators = plot_wyckoff_indicators(df, symbol)
            st.pyplot(fig_indicators)
            
            st.divider()
            
            # Display metrics
            st.subheader(f"📊 Backtest Results: {symbol}")
            display_metrics(metrics)
            
            st.divider()
            
            # Display PnL visualization
            st.subheader("📈 Performance Visualization")
            fig = plot_pnl_comparison(df, symbol)
            st.pyplot(fig)
            
            # Display fundamentals if enabled
            if show_fundamentals:
                st.divider()
                with st.spinner("Fetching fundamental data..."):
                    fundamentals = backtest_engine.get_fundamentals(symbol)
                    if fundamentals:
                        display_fundamentals(fundamentals)
                    else:
                        st.warning("Unable to fetch fundamental data for this stock.")
        else:
            st.info("Click 'Run Backtest' to see results.")
    else:
        st.info("👈 Click 'Run Backtest' in the sidebar to analyze the selected stock.")


def main():
    """Main application function"""
    # Header
    st.markdown('<div class="main-header">📈 Wyckoff Trading Method Chatbot</div>', 
                unsafe_allow_html=True)
    
    # Sidebar for configuration
    with st.sidebar:
        # Initialize RAG system first
        initialize_rag()
        
        # Get RAG instance if available
        rag = st.session_state.get('rag', None)
        
        # Get API key from .env file or session state (with .env as default)
        # Reload .env to ensure we have the latest
        if env_path:
            load_dotenv(dotenv_path=env_path, override=True)
        else:
            load_dotenv(override=True)
        
        # Get API key from environment, strip whitespace
        # Also try reading directly from .env file if os.getenv fails
        env_api_key = os.getenv('OPENAI_API_KEY', '').strip()
        
        # If not found, try reading .env file directly (handles whitespace issues)
        if not env_api_key and env_path and os.path.exists(env_path):
            try:
                with open(env_path, 'r') as f:
                    for line in f:
                        line = line.strip()
                        if line.startswith('OPENAI_API_KEY') or 'OPENAI_API_KEY' in line:
                            # Handle both OPENAI_API_KEY=value and   OPENAI_API_KEY=value formats
                            if '=' in line:
                                env_api_key = line.split('=', 1)[1].strip().strip('"').strip("'")
                                break
            except Exception as e:
                st.warning(f"Could not read .env file: {e}")
        
        # Get from session state or use .env value
        session_api_key = st.session_state.get('openai_api_key', '').strip()
        api_key = session_api_key if session_api_key else env_api_key
        
        # If we have an API key from .env and not in session state, set it
        if env_api_key and not session_api_key:
            st.session_state.openai_api_key = env_api_key
            api_key = env_api_key
        
        # Render main sidebar (only configuration, no backtest controls)
        render_sidebar(rag, api_key)
    
    if not st.session_state.get('data_loaded', False):
        st.error("Failed to load data files. Please ensure supported files are in the 'data' folder.")
        st.info(f"Supported file types: {', '.join(SUPPORTED_EXTENSIONS)}")
        return
    
    # Create tabs for Chat and Backtest
    tab1, tab2 = st.tabs(["💬 Chat", "📊 Backtest & Fundamentals"])
    
    with tab1:
        render_chat_interface(rag)
    
    with tab2:
        render_backtest_interface()


if __name__ == "__main__":
    main()
