"""Visualization helpers for backtest results"""

import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd
from typing import Dict, Optional


def plot_pnl_comparison(df: pd.DataFrame, stock_symbol: str) -> plt.Figure:
    """
    Generate PnL comparison chart for Wyckoff Strategy vs Buy-and-Hold.
    
    Args:
        df: DataFrame with backtest results
        stock_symbol: Stock ticker symbol for title
    
    Returns:
        Matplotlib figure object
    """
    fig, ax = plt.subplots(figsize=(14, 6))
    
    ax.plot(df.index, df['Cumulative_PnL_Strategy'], label="Wyckoff Strategy", linewidth=2)
    ax.plot(df.index, df['Cumulative_PnL_BuyHold'], label="Buy and Hold", linestyle='--', linewidth=2)
    
    ax.set_title(f"Wyckoff Strategy vs Buy-and-Hold ({stock_symbol})", fontsize=16, fontweight='bold')
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Cumulative PnL", fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    return fig


def display_metrics(metrics: Dict) -> None:
    """
    Display performance metrics in a formatted way.
    
    Args:
        metrics: Dictionary of performance metrics
    """
    if not metrics:
        st.warning("No metrics available to display.")
        return
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            "Strategy Return",
            f"{metrics.get('strategy_return', 0):.2%}",
            delta=f"{metrics.get('outperformance', 0):.2%} vs Buy-Hold"
        )
    
    with col2:
        st.metric(
            "Buy-and-Hold Return",
            f"{metrics.get('buyhold_return', 0):.2%}"
        )
    
    with col3:
        st.metric(
            "Number of Trades",
            int(metrics.get('num_trades', 0))
        )
    
    # Additional metrics in expander
    with st.expander("📊 Detailed Performance Metrics"):
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Strategy Metrics:**")
            st.write(f"- Volatility: {metrics.get('strategy_volatility', 0):.2%}")
            st.write(f"- Sharpe Ratio: {metrics.get('strategy_sharpe', 0):.2f}")
            st.write(f"- Max Drawdown: {metrics.get('max_drawdown_strategy', 0):.2%}")
        
        with col2:
            st.write("**Buy-and-Hold Metrics:**")
            st.write(f"- Volatility: {metrics.get('buyhold_volatility', 0):.2%}")
            st.write(f"- Sharpe Ratio: {metrics.get('buyhold_sharpe', 0):.2f}")
            st.write(f"- Max Drawdown: {metrics.get('max_drawdown_buyhold', 0):.2%}")


def plot_wyckoff_indicators(df: pd.DataFrame, stock_symbol: str) -> plt.Figure:
    """
    Generate a chart showing price with Wyckoff indicators (Spring, Breakout, Range High/Low).
    
    Args:
        df: DataFrame with OHLCV data and Wyckoff indicators
        stock_symbol: Stock ticker symbol for title
    
    Returns:
        Matplotlib figure object
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True, 
                                    gridspec_kw={'height_ratios': [3, 1]})
    
    # Plot price with indicators
    ax1.plot(df.index, df['Close'], label='Close Price', linewidth=1.5, color='black', alpha=0.7)
    
    # Plot Range High and Range Low
    if 'Range_High' in df.columns:
        ax1.plot(df.index, df['Range_High'], label='Range High (Resistance)', 
                linewidth=1, color='red', linestyle='--', alpha=0.6)
    if 'Range_Low' in df.columns:
        ax1.plot(df.index, df['Range_Low'], label='Range Low (Support)', 
                linewidth=1, color='green', linestyle='--', alpha=0.6)
    
    # Mark Spring signals
    if 'Spring' in df.columns:
        spring_points = df[df['Spring'] == True]
        if not spring_points.empty:
            ax1.scatter(spring_points.index, spring_points['Low'], 
                       color='blue', marker='^', s=100, label='Spring Signal', zorder=5, edgecolors='darkblue')
    
    # Mark Breakout signals
    if 'Breakout' in df.columns:
        breakout_points = df[df['Breakout'] == True]
        if not breakout_points.empty:
            ax1.scatter(breakout_points.index, breakout_points['Close'], 
                       color='orange', marker='v', s=100, label='Breakout Signal', zorder=5, edgecolors='darkorange')
    
    # Mark Exit signals
    if 'Exit' in df.columns:
        exit_points = df[df['Exit'] == True]
        if not exit_points.empty:
            ax1.scatter(exit_points.index, exit_points['Close'], 
                       color='red', marker='x', s=100, label='Exit Signal', zorder=5, linewidths=2)
    
    ax1.set_title(f"Wyckoff Indicators Chart: {stock_symbol}", fontsize=16, fontweight='bold')
    ax1.set_ylabel("Price ($)", fontsize=12)
    ax1.legend(loc='best', fontsize=10, ncol=2)
    ax1.grid(True, alpha=0.3)
    
    # Plot volume
    if 'Volume' in df.columns:
        ax2.bar(df.index, df['Volume'], alpha=0.3, color='gray', label='Volume')
        volume_ma = df['Volume'].rolling(40).mean()
        ax2.plot(df.index, volume_ma, color='blue', linewidth=1, label='Volume MA (40)', alpha=0.7)
        ax2.set_ylabel("Volume", fontsize=12)
        ax2.legend(loc='best', fontsize=10)
        ax2.grid(True, alpha=0.3)
    
    ax2.set_xlabel("Date", fontsize=12)
    plt.tight_layout()
    
    return fig


def display_fundamentals(fundamentals: Optional[Dict]) -> None:
    """
    Display fundamental data in a formatted way.
    
    Args:
        fundamentals: Dictionary of fundamental data or None
    """
    if not fundamentals:
        st.warning("Unable to fetch fundamental data. Please check the stock symbol.")
        return
    
    st.subheader(f"📈 Fundamental Analysis: {fundamentals.get('symbol', 'N/A')}")
    
    # Company info
    st.write(f"**Company:** {fundamentals.get('company_name', 'N/A')}")
    st.write(f"**Sector:** {fundamentals.get('sector', 'N/A')} | **Industry:** {fundamentals.get('industry', 'N/A')}")
    
    st.divider()
    
    # Key metrics in columns
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        current_price = fundamentals.get('current_price', 'N/A')
        if isinstance(current_price, (int, float)):
            st.metric("Current Price", f"${current_price:.2f}")
        else:
            st.metric("Current Price", str(current_price))
        
        pe_ratio = fundamentals.get('pe_ratio', 'N/A')
        if isinstance(pe_ratio, (int, float)):
            st.metric("P/E Ratio", f"{pe_ratio:.2f}")
        else:
            st.metric("P/E Ratio", str(pe_ratio))
    
    with col2:
        market_cap = fundamentals.get('market_cap', 0)
        if market_cap > 0:
            if market_cap >= 1e12:
                st.metric("Market Cap", f"${market_cap/1e12:.2f}T")
            elif market_cap >= 1e9:
                st.metric("Market Cap", f"${market_cap/1e9:.2f}B")
            elif market_cap >= 1e6:
                st.metric("Market Cap", f"${market_cap/1e6:.2f}M")
            else:
                st.metric("Market Cap", f"${market_cap:,.0f}")
        else:
            st.metric("Market Cap", "N/A")
        
        forward_pe = fundamentals.get('forward_pe', 'N/A')
        if isinstance(forward_pe, (int, float)):
            st.metric("Forward P/E", f"{forward_pe:.2f}")
        else:
            st.metric("Forward P/E", str(forward_pe))
    
    with col3:
        beta = fundamentals.get('beta', 'N/A')
        if isinstance(beta, (int, float)):
            st.metric("Beta", f"{beta:.2f}")
        else:
            st.metric("Beta", str(beta))
        
        dividend_yield = fundamentals.get('dividend_yield', 0)
        if isinstance(dividend_yield, (int, float)) and dividend_yield > 0:
            st.metric("Dividend Yield", f"{dividend_yield:.2%}")
        else:
            st.metric("Dividend Yield", "N/A")
    
    with col4:
        week_high = fundamentals.get('52_week_high', 'N/A')
        if isinstance(week_high, (int, float)):
            st.metric("52W High", f"${week_high:.2f}")
        else:
            st.metric("52W High", str(week_high))
        
        week_low = fundamentals.get('52_week_low', 'N/A')
        if isinstance(week_low, (int, float)):
            st.metric("52W Low", f"${week_low:.2f}")
        else:
            st.metric("52W Low", str(week_low))
    
    # Additional metrics in expander
    with st.expander("📋 Additional Fundamental Data"):
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Valuation Metrics:**")
            peg = fundamentals.get('peg_ratio', 'N/A')
            st.write(f"- PEG Ratio: {peg if isinstance(peg, str) else f'{peg:.2f}'}")
            
            pb = fundamentals.get('price_to_book', 'N/A')
            st.write(f"- Price to Book: {pb if isinstance(pb, str) else f'{pb:.2f}'}")
            
            eps = fundamentals.get('eps', 'N/A')
            st.write(f"- EPS: {eps if isinstance(eps, str) else f'${eps:.2f}'}")
        
        with col2:
            st.write("**Financial Metrics:**")
            revenue = fundamentals.get('revenue', 0)
            if revenue > 0:
                if revenue >= 1e9:
                    st.write(f"- Revenue: ${revenue/1e9:.2f}B")
                else:
                    st.write(f"- Revenue: ${revenue/1e6:.2f}M")
            else:
                st.write("- Revenue: N/A")
            
            margin = fundamentals.get('profit_margin', 'N/A')
            if isinstance(margin, (int, float)):
                st.write(f"- Profit Margin: {margin:.2%}")
            else:
                st.write(f"- Profit Margin: {margin}")
            
            avg_volume = fundamentals.get('average_volume', 'N/A')
            if isinstance(avg_volume, (int, float)):
                st.write(f"- Avg Volume: {avg_volume:,.0f}")
            else:
                st.write(f"- Avg Volume: {avg_volume}")

