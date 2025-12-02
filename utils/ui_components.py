"""UI components and styling for Streamlit app"""

import streamlit as st
from datetime import datetime, timedelta


def apply_custom_css():
    """Apply custom CSS styling"""
    st.markdown("""
        <style>
        .main-header {
            font-size: 2.5rem;
            font-weight: bold;
            color: #1f77b4;
            text-align: center;
            margin-bottom: 2rem;
        }
        .chat-message {
            padding: 1rem;
            border-radius: 0.5rem;
            margin-bottom: 1rem;
        }
        .user-message {
            background-color: #e3f2fd;
            border-left: 4px solid #1f77b4;
        }
        .bot-message {
            background-color: #f5f5f5;
            border-left: 4px solid #4caf50;
        }
        </style>
    """, unsafe_allow_html=True)


def render_sidebar(rag, api_key):
    """Render sidebar with configuration and info"""
    st.header("⚙️ Configuration")
    
    # OpenAI API Key input
    api_key_input = st.text_input(
        "OpenAI API Key",
        type="password",
        value=api_key,
        help="Enter your OpenAI API key to enable LLM responses. You can also set it in .env file as OPENAI_API_KEY"
    )
    if api_key_input:
        st.session_state.openai_api_key = api_key_input
        # Track if user manually entered a key (different from .env value)
        if api_key_input != api_key:
            st.session_state.openai_api_key_manually_set = True
    
    # Show indicator if API key is loaded from .env
    if api_key and api_key_input == api_key and not st.session_state.get('openai_api_key_manually_set', False):
        st.caption("ℹ️ API key loaded from .env file")
    
    st.divider()
    
    if st.session_state.get('data_loaded', False):
        # Initialize LLM if API key is provided
        if api_key_input:
            if not rag.llm_client:
                rag.initialize_llm(api_key_input)
        
        st.header("📊 Knowledge Base Info")
        st.write(f"""
        **Files Loaded:** {len(rag.documents)}
        **Total Chunks:** {len(rag.chunks)}
        **LLM Status:** {'✅ Active' if rag.llm_client else '❌ Not Configured'}
        """)
        
        st.divider()
        
        st.header("📚 Loaded Files")
        for doc in rag.documents:
            file_size = len(doc['text'])
            st.write(f"• **{doc['file_name']}** ({doc['file_type']}) - {file_size:,} chars")
        
        st.divider()
        
        if st.button("🔄 Reload Data"):
            st.cache_data.clear()
            st.cache_resource.clear()
            if 'rag' in st.session_state:
                del st.session_state.rag
            st.rerun()
    
    st.divider()
    
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()


def render_backtest_sidebar():
    """Render sidebar controls for backtesting"""
    st.header("📊 Backtest Controls")
    
    # Stock symbol input
    stock_symbol = st.text_input(
        "Stock Symbol",
        value=st.session_state.get('backtest_symbol', 'GOOGL'),
        placeholder="e.g., AAPL, GOOGL, MSFT",
        help="Enter a stock ticker symbol to analyze",
        key="backtest_symbol_input"
    ).upper().strip()
    
    if stock_symbol:
        st.session_state.backtest_symbol = stock_symbol
    
    st.divider()
    
    # Date range selection
    st.subheader("📅 Date Range")
    
    # Default dates (last 5 years to today)
    default_end = datetime.now()
    default_start = default_end - timedelta(days=5*365)
    
    col1, col2 = st.columns(2)
    
    with col1:
        start_date = st.date_input(
            "Start Date",
            value=st.session_state.get('backtest_start_date', default_start.date()),
            max_value=datetime.now().date(),
            help="Select the start date for backtesting",
            key="backtest_start_date_input"
        )
        st.session_state.backtest_start_date = start_date
    
    with col2:
        end_date = st.date_input(
            "End Date",
            value=st.session_state.get('backtest_end_date', default_end.date()),
            max_value=datetime.now().date(),
            min_value=start_date,
            help="Select the end date for backtesting",
            key="backtest_end_date_input"
        )
        st.session_state.backtest_end_date = end_date
    
    # Validate date range
    if end_date <= start_date:
        st.error("End date must be after start date")
        return None, None, None
    
    st.divider()
    
    # Fundamental analysis toggle
    show_fundamentals = st.checkbox(
        "Show Fundamental Analysis",
        value=st.session_state.get('show_fundamentals', True),
        help="Display fundamental data for the selected stock",
        key="show_fundamentals_checkbox"
    )
    st.session_state.show_fundamentals = show_fundamentals
    
    st.divider()
    
    # Run backtest button
    run_backtest = st.button(
        "🚀 Run Backtest",
        type="primary",
        use_container_width=True,
        help="Run the Wyckoff strategy backtest with the selected parameters",
        key="run_backtest_button"
    )
    
    # Set flag in session state when button is clicked
    if run_backtest:
        st.session_state.run_backtest_clicked = True
    elif 'run_backtest_clicked' not in st.session_state:
        st.session_state.run_backtest_clicked = False
    
    # Validate date range
    if end_date <= start_date:
        st.error("End date must be after start date")
        return None
    
    return stock_symbol, start_date, end_date, show_fundamentals


def render_backtest_controls_main():
    """Render backtest controls in the main area (not sidebar)"""
    st.subheader("📊 Backtest Configuration")
    
    col1, col2, col3 = st.columns([2, 2, 1])
    
    with col1:
        stock_symbol = st.text_input(
            "Stock Symbol",
            value=st.session_state.get('backtest_symbol', 'GOOGL'),
            placeholder="e.g., AAPL, GOOGL, MSFT",
            help="Enter a stock ticker symbol to analyze",
            key="backtest_symbol_main"
        ).upper().strip()
        
        if stock_symbol:
            st.session_state.backtest_symbol = stock_symbol
    
    with col2:
        # Default dates (last 5 years to today)
        default_end = datetime.now()
        default_start = default_end - timedelta(days=5*365)
        
        start_date = st.date_input(
            "Start Date",
            value=st.session_state.get('backtest_start_date', default_start.date()),
            max_value=datetime.now().date(),
            help="Select the start date for backtesting",
            key="backtest_start_date_main"
        )
        st.session_state.backtest_start_date = start_date
    
    with col3:
        end_date = st.date_input(
            "End Date",
            value=st.session_state.get('backtest_end_date', default_end.date()),
            max_value=datetime.now().date(),
            min_value=start_date,
            help="Select the end date for backtesting",
            key="backtest_end_date_main"
        )
        st.session_state.backtest_end_date = end_date
    
    col1, col2, col3 = st.columns([1, 1, 2])
    
    with col1:
        show_fundamentals = st.checkbox(
            "Show Fundamentals",
            value=st.session_state.get('show_fundamentals', True),
            help="Display fundamental data for the selected stock",
            key="show_fundamentals_main"
        )
        st.session_state.show_fundamentals = show_fundamentals
    
    with col2:
        run_backtest = st.button(
            "🚀 Run Backtest",
            type="primary",
            use_container_width=True,
            help="Run the Wyckoff strategy backtest",
            key="run_backtest_main"
        )
        
        if run_backtest:
            st.session_state.run_backtest_clicked = True
        elif 'run_backtest_clicked' not in st.session_state:
            st.session_state.run_backtest_clicked = False
    
    # Validate date range
    if end_date <= start_date:
        st.error("End date must be after start date")
        return None, None, None, None, False
    
    return stock_symbol, start_date, end_date, show_fundamentals, run_backtest

