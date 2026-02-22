import pandas as pd
import numpy as np
import warnings
from datetime import datetime

warnings.filterwarnings('ignore')

def calculate_full_metrics(returns, label, vix_mask=None, vix_returns=None):
    cum_prod = (1 + returns).cumprod()
    total_ret = cum_prod.iloc[-1] - 1
    ann_ret = (1 + total_ret)**(252/len(returns)) - 1
    vol = returns.std() * np.sqrt(252)
    sharpe = ann_ret / vol if vol != 0 else 0
    
    rolling_max = cum_prod.cummax()
    drawdown = (cum_prod - rolling_max) / rolling_max
    max_dd = drawdown.min()
    
    # Exposure Efficiency
    vix_days = 0
    avg_vix_ret = 0
    vix_wins = 0
    vix_win_rate = 0
    if vix_mask is not None:
        vix_days = vix_mask.sum()
        if vix_days > 0:
            avg_vix_ret = vix_returns[vix_mask].mean()
            vix_wins = (vix_returns[vix_mask] > 0).sum()
            vix_win_rate = (vix_wins / vix_days) * 100
    
    return {
        'Strategy': label,
        'Total Return': f"{total_ret*100:.22f}%" if total_ret > 1000 else f"{total_ret*100:.2f}%",
        'Annualized': f"{ann_ret*100:.2f}%",
        'Sharpe': round(sharpe, 2),
        'Max DD': f"{max_dd*100:.2f}%",
        'VIX Days': vix_days,
        'VIX Wins': vix_wins,
        'VIX Win %': f"{vix_win_rate:.1f}%",
        'Avg VIX Day': f"{avg_vix_ret*100:.2f}%"
    }

def run_comparative_analysis():
    # Load Data
    spy = pd.read_csv('untitled folder/SPY_Data - Masterlist.csv')
    moon = pd.read_csv('untitled folder/Luminosity_Data - Masterlist.csv')
    vix = pd.read_csv('untitled folder/Volatility_Data - Sheet1.csv')
    
    for d in [spy, moon, vix]: d['Date'] = pd.to_datetime(d['Date'])
    
    df = pd.merge(spy[['Date', 'Adj Close']], moon[['Date', 'Illumination_%']], on='Date')
    df = pd.merge(df, vix[['Date', 'Adj Close']], on='Date', suffixes=('_SPY', '_VIX'))
    df = df.sort_values('Date')
    
    df['spy_ret'] = df['Adj Close_SPY'].pct_change()
    df['vix_ret'] = df['Adj Close_VIX'].pct_change()
    df['sma_50'] = df['Adj Close_SPY'].rolling(50).mean()
    df = df.dropna().reset_index(drop=True)
    
    # Filter for full years 2011-2025
    df = df[(df['Date'] >= '2011-01-01') & (df['Date'] <= '2025-12-31')]
    
    results = []
    
    # 1. S&P 500 (Benchmark)
    results.append(calculate_full_metrics(df['spy_ret'], 'S&P 500 (Buy & Hold)'))
    
    # Common Trend Signal
    is_uptrend = (df['Adj Close_SPY'] >= df['sma_50'])
    is_downtrend = (~is_uptrend)

    # 2. Trend-to-Cash (SMA-50)
    cash_ret = np.zeros(len(df))
    cash_ret[is_uptrend] = df.loc[is_uptrend, 'spy_ret']
    results.append(calculate_full_metrics(pd.Series(cash_ret), 'Trend-Only (Cash)'))
    
    # 3. Trend-to-VIX (SMA-50)
    vix_trend_ret = np.zeros(len(df))
    vix_trend_ret[is_uptrend] = df.loc[is_uptrend, 'spy_ret']
    vix_trend_ret[is_downtrend] = df.loc[is_downtrend, 'vix_ret']
    results.append(calculate_full_metrics(pd.Series(vix_trend_ret), 'Trend-Only (VIX)', vix_mask=is_downtrend, vix_returns=df['vix_ret']))
    
    # 4. Moon-Only (VIX) - No Trend Filter
    is_vix_moon = (df['Illumination_%'] < 15)
    moon_only_ret = np.zeros(len(df))
    moon_only_ret[~is_vix_moon] = df.loc[~is_vix_moon, 'spy_ret']
    moon_only_ret[is_vix_moon] = df.loc[is_vix_moon, 'vix_ret']
    results.append(calculate_full_metrics(pd.Series(moon_only_ret), 'Moon-Only (VIX)', vix_mask=is_vix_moon, vix_returns=df['vix_ret']))

    # 5. Lunar Hybrid 15% (Full Dual-Filter)
    T1 = 15
    is_vix_h15 = (df['Illumination_%'] < T1) & (df['Adj Close_SPY'] < df['sma_50'])
    h15_ret = np.zeros(len(df))
    h15_ret[~is_vix_h15] = df.loc[~is_vix_h15, 'spy_ret']
    h15_ret[is_vix_h15] = df.loc[is_vix_h15, 'vix_ret']
    results.append(calculate_full_metrics(pd.Series(h15_ret), 'Lunar Hybrid 15%', vix_mask=is_vix_h15, vix_returns=df['vix_ret']))

    # 6. Lunar Hybrid 25% (Full Dual-Filter - VIX)
    T2 = 25
    is_vix_h25 = (df['Illumination_%'] < T2) & (df['Adj Close_SPY'] < df['sma_50'])
    h25_ret = np.zeros(len(df))
    h25_ret[~is_vix_h25] = df.loc[~is_vix_h25, 'spy_ret']
    h25_ret[is_vix_h25] = df.loc[is_vix_h25, 'vix_ret']
    results.append(calculate_full_metrics(pd.Series(h25_ret), 'Lunar Hybrid 25% (VIX)', vix_mask=is_vix_h25, vix_returns=df['vix_ret']))

    # 7. Hybrid-to-Cash 15%
    # Logic: If (Downtrend) AND (Illum < 15) -> Cash. Else SPY.
    # Note: This means during Full Moon downtrends, we STAY in SPY.
    is_cash_h15 = (df['Illumination_%'] < 15) & (df['Adj Close_SPY'] < df['sma_50'])
    ch15_ret = np.zeros(len(df))
    # We are in SPY unless the Cash condition is met
    ch15_ret[:] = df['spy_ret']
    ch15_ret[is_cash_h15] = 0 # Move to Cash
    results.append(calculate_full_metrics(pd.Series(ch15_ret), 'Hybrid-to-Cash 15%'))

    # 8. Hybrid-to-Cash 25%
    is_cash_h25 = (df['Illumination_%'] < 25) & (df['Adj Close_SPY'] < df['sma_50'])
    ch25_ret = np.zeros(len(df))
    ch25_ret[:] = df['spy_ret']
    ch25_ret[is_cash_h25] = 0
    results.append(calculate_full_metrics(pd.Series(ch25_ret), 'Hybrid-to-Cash 25%'))
    
    return pd.DataFrame(results)

if __name__ == "__main__":
    comparison_df = run_comparative_analysis()
    print("\n--- ABLATION STUDY: MOON ALPHA VS. TREND-ONLY (2011-2025) ---")
    print(comparison_df.to_string(index=False))
