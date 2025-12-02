"""Wyckoff Trading Strategy Backtest Module"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, Tuple, Optional


class WyckoffBacktest:
    """Wyckoff Trading Strategy Backtest Engine"""
    
    def __init__(self, window: int = 40):
        """
        Initialize the Wyckoff backtest engine.
        
        Args:
            window: Rolling window size for range detection (default: 40 days)
        """
        self.window = window
    
    def run_backtest(
        self, 
        stock_symbol: str, 
        start_date: str, 
        end_date: str
    ) -> Tuple[pd.DataFrame, Dict]:
        """
        Run Wyckoff strategy backtest for a given stock and date range.
        
        Args:
            stock_symbol: Stock ticker symbol (e.g., 'AAPL', 'GOOGL')
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
        
        Returns:
            Tuple of (DataFrame with backtest results, metrics dictionary)
        """
        try:
            # Download stock data with explicit auto_adjust=False to avoid FutureWarning
            stock = yf.download(
                stock_symbol, 
                start=start_date, 
                end=end_date, 
                progress=False,
                auto_adjust=False,
                actions=False
            )
            
            if stock.empty:
                raise ValueError(f"No data available for {stock_symbol}. The stock may be delisted or the symbol may be incorrect.")
            
            # Handle multi-level columns (yfinance returns)
            if isinstance(stock.columns, pd.MultiIndex):
                # Try to extract the ticker column
                if stock_symbol in stock.columns.levels[1]:
                    df = stock.xs(stock_symbol, axis=1, level='Ticker')
                else:
                    # If ticker not found, use first column
                    df = stock.iloc[:, 0].to_frame()
                    df.columns = ['Close']
                    # Try to get other columns if available
                    if len(stock.columns) > 1:
                        for col in ['Open', 'High', 'Low', 'Volume']:
                            if col in stock.columns.levels[0]:
                                df[col] = stock.xs(col, axis=1, level=0).iloc[:, 0]
            else:
                df = stock.copy()
            
            if df.empty:
                raise ValueError(f"No data available for {stock_symbol}. The stock may be delisted or the symbol may be incorrect.")
            
            # Ensure we have required columns
            required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                raise ValueError(f"Missing required columns for {stock_symbol}: {missing_cols}")
            
            # Apply Wyckoff strategy
            df = self._apply_wyckoff_strategy(df)
            
            # Calculate metrics
            metrics = self.calculate_metrics(df)
            
            return df, metrics
            
        except ValueError as e:
            # Re-raise ValueError as-is
            raise
        except Exception as e:
            error_msg = str(e)
            if 'delisted' in error_msg.lower() or 'timezone' in error_msg.lower() or 'YFTzMissingError' in error_msg:
                raise ValueError(f"Stock {stock_symbol} may be delisted or unavailable. Please try a different stock symbol.")
            else:
                raise ValueError(f"Error running backtest for {stock_symbol}: {error_msg}")
    
    def _apply_wyckoff_strategy(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply Wyckoff trading strategy to the dataframe.
        
        Args:
            df: DataFrame with OHLCV data
        
        Returns:
            DataFrame with strategy signals and positions
        """
        # Rolling range to detect consolidation (Wyckoff Phase A/B)
        df['Range_High'] = df['Close'].rolling(self.window).max()
        df['Range_Low'] = df['Close'].rolling(self.window).min()
        
        # Detect Phase C (Spring Test)
        # Condition: price drops below range low (spring), then quickly recovers above
        df['Spring'] = (
            (df['Low'] < df['Range_Low'].shift(1)) &  # Low drops below min of window-day Close
            (df['Close'] > df['Range_Low'].shift(1)) &  # Close above min of window-day Close
            (df['Volume'] > df['Volume'].rolling(self.window).mean())  # Volume rises above average
        )
        
        # Detect Phase D (Breakout Confirmation)
        # Condition: breakout above resistance level (Range_High) with high volume
        df['Breakout'] = (
            (df['Close'] > df['Range_High'].shift(1)) &  # Close above max of window-day Close
            (df['Volume'] > df['Volume'].rolling(self.window).mean())  # Volume rises above average
        )
        
        # Signal logic
        df['Signal'] = 0
        df.loc[df['Spring'], 'Signal'] = 1   # Long entry
        df.loc[df['Breakout'], 'Signal'] = 1  # Add/confirm long
        
        # Exit when price drops back into the range (end of Phase D)
        # Today: Close[T] below max of window-day Close
        # Yesterday: Close[T-1] above max of window-day Close
        df['Exit'] = (df['Close'] < df['Range_High']) & (df['Close'].shift(1) > df['Range_High'])
        df.loc[df['Exit'], 'Signal'] = -1
        
        # Position management
        df['Position'] = 0
        position = 0
        for i in range(len(df)):
            signal = df['Signal'].iloc[i]
            if signal == 1:
                position = 1
            elif signal == -1:
                position = 0
            df.at[df.index[i], 'Position'] = position
        
        # Returns and performance
        df['Buy-and-Hold Return'] = df['Close'].pct_change()
        df['Strategy Return'] = df['Buy-and-Hold Return'] * df['Position']
        
        # Match notebook implementation: use cumsum (approximation)
        df['Cumulative_PnL_Strategy'] = df['Strategy Return'].cumsum()
        df['Cumulative_PnL_BuyHold'] = df['Buy-and-Hold Return'].cumsum()
        
        return df
    
    def calculate_metrics(self, df: pd.DataFrame) -> Dict:
        """
        Calculate performance metrics from backtest results.
        
        Args:
            df: DataFrame with backtest results
        
        Returns:
            Dictionary of performance metrics
        """
        if df.empty or 'Cumulative_PnL_Strategy' not in df.columns:
            return {}
        
        # Final returns (matching notebook calculation)
        strategy_return = df['Cumulative_PnL_Strategy'].iloc[-1]
        buyhold_return = df['Cumulative_PnL_BuyHold'].iloc[-1]
        
        # Calculate additional metrics
        strategy_returns = df['Strategy Return'].dropna()
        buyhold_returns = df['Buy-and-Hold Return'].dropna()
        
        # Volatility (annualized)
        strategy_vol = strategy_returns.std() * np.sqrt(252) if len(strategy_returns) > 1 else 0
        buyhold_vol = buyhold_returns.std() * np.sqrt(252) if len(buyhold_returns) > 1 else 0
        
        # Sharpe ratio (assuming risk-free rate of 0)
        strategy_sharpe = (strategy_return / strategy_vol) if strategy_vol > 0 else 0
        buyhold_sharpe = (buyhold_return / buyhold_vol) if buyhold_vol > 0 else 0
        
        # Maximum drawdown (using cumulative returns)
        strategy_cummax = df['Cumulative_PnL_Strategy'].cummax()
        strategy_drawdown = df['Cumulative_PnL_Strategy'] - strategy_cummax
        max_drawdown_strategy = strategy_drawdown.min()
        
        buyhold_cummax = df['Cumulative_PnL_BuyHold'].cummax()
        buyhold_drawdown = df['Cumulative_PnL_BuyHold'] - buyhold_cummax
        max_drawdown_buyhold = buyhold_drawdown.min()
        
        # Number of trades
        signals = df['Signal'].abs()
        num_trades = (signals.diff() != 0).sum() // 2  # Count entry-exit pairs
        
        metrics = {
            'strategy_return': strategy_return,
            'buyhold_return': buyhold_return,
            'strategy_volatility': strategy_vol,
            'buyhold_volatility': buyhold_vol,
            'strategy_sharpe': strategy_sharpe,
            'buyhold_sharpe': buyhold_sharpe,
            'max_drawdown_strategy': max_drawdown_strategy,
            'max_drawdown_buyhold': max_drawdown_buyhold,
            'num_trades': num_trades,
            'outperformance': strategy_return - buyhold_return
        }
        
        return metrics
    
    def get_fundamentals(self, stock_symbol: str) -> Optional[Dict]:
        """
        Fetch fundamental data for a stock using yfinance.
        
        Args:
            stock_symbol: Stock ticker symbol
        
        Returns:
            Dictionary of fundamental data or None if error
        """
        try:
            ticker = yf.Ticker(stock_symbol)
            info = ticker.info
            
            # Extract key fundamental metrics
            fundamentals = {
                'symbol': stock_symbol,
                'company_name': info.get('longName', 'N/A'),
                'sector': info.get('sector', 'N/A'),
                'industry': info.get('industry', 'N/A'),
                'market_cap': info.get('marketCap', 0),
                'pe_ratio': info.get('trailingPE', 'N/A'),
                'forward_pe': info.get('forwardPE', 'N/A'),
                'peg_ratio': info.get('pegRatio', 'N/A'),
                'price_to_book': info.get('priceToBook', 'N/A'),
                'dividend_yield': info.get('dividendYield', 0),
                'eps': info.get('trailingEps', 'N/A'),
                'revenue': info.get('totalRevenue', 0),
                'profit_margin': info.get('profitMargins', 'N/A'),
                'beta': info.get('beta', 'N/A'),
                '52_week_high': info.get('fiftyTwoWeekHigh', 'N/A'),
                '52_week_low': info.get('fiftyTwoWeekLow', 'N/A'),
                'current_price': info.get('currentPrice', 'N/A'),
                'volume': info.get('volume', 'N/A'),
                'average_volume': info.get('averageVolume', 'N/A')
            }
            
            return fundamentals
            
        except Exception as e:
            return None
    
    def get_current_signals(self, stock_symbol: str, lookback_days: int = 180) -> Optional[Dict]:
        """
        Get current Wyckoff trading signals for a stock (for real-time recommendations).
        
        Args:
            stock_symbol: Stock ticker symbol
            lookback_days: Number of days to look back for analysis (default: 180)
        
        Returns:
            Dictionary with current signals and recommendation, or None if error
        """
        try:
            from datetime import timedelta
            end_date = datetime.now()
            start_date = end_date - timedelta(days=lookback_days)
            
            try:
                df, metrics = self.run_backtest(
                    stock_symbol,
                    start_date.strftime("%Y-%m-%d"),
                    end_date.strftime("%Y-%m-%d")
                )
            except ValueError as e:
                # Return None if stock is unavailable
                return None
            
            if df.empty:
                return None
            
            # Get the most recent data point
            latest = df.iloc[-1]
            recent_data = df.tail(5)  # Last 5 days for context
            
            # Determine current position
            current_position = latest['Position']
            
            # Check for recent signals
            recent_spring = recent_data['Spring'].any()
            recent_breakout = recent_data['Breakout'].any()
            recent_exit = recent_data['Exit'].any()
            
            # Get current price and range levels
            current_price = float(latest['Close'])
            range_high = float(latest['Range_High']) if not pd.isna(latest['Range_High']) else None
            range_low = float(latest['Range_Low']) if not pd.isna(latest['Range_Low']) else None
            
            # Determine recommendation based on Wyckoff signals
            recommendation = "HOLD"
            reasoning = []
            
            if recent_spring:
                recommendation = "BUY"
                reasoning.append("Spring signal detected - potential accumulation phase")
            elif recent_breakout:
                recommendation = "BUY"
                reasoning.append("Breakout signal detected - upward momentum confirmed")
            elif recent_exit:
                recommendation = "SELL"
                reasoning.append("Exit signal detected - distribution phase may be starting")
            elif current_position == 1:
                recommendation = "HOLD"
                reasoning.append("Currently in a long position based on Wyckoff strategy")
            else:
                recommendation = "WAIT"
                reasoning.append("No clear signals - waiting for accumulation or distribution phase")
            
            # Add price context
            if range_high and range_low:
                if current_price > range_high * 0.95:
                    reasoning.append(f"Price near resistance at ${range_high:.2f}")
                elif current_price < range_low * 1.05:
                    reasoning.append(f"Price near support at ${range_low:.2f}")
            
            signals = {
                'stock_symbol': stock_symbol,
                'current_price': current_price,
                'recommendation': recommendation,
                'reasoning': reasoning,
                'current_position': int(current_position),
                'recent_spring': bool(recent_spring),
                'recent_breakout': bool(recent_breakout),
                'recent_exit': bool(recent_exit),
                'range_high': range_high,
                'range_low': range_low,
                'strategy_return': metrics.get('strategy_return', 0),
                'buyhold_return': metrics.get('buyhold_return', 0)
            }
            
            return signals
            
        except Exception as e:
            return None

