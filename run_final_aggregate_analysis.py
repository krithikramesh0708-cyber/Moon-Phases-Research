import pandas as pd
import numpy as np
import warnings
from datetime import datetime

warnings.filterwarnings('ignore')

def calculate_full_metrics(returns, label):
    cum_prod = (1 + returns).cumprod()
    total_ret = cum_prod.iloc[-1] - 1
    # Annualized based on full period trading days
    ann_ret = (1 + total_ret)**(252/len(returns)) - 1
    vol = returns.std() * np.sqrt(252)
    sharpe = ann_ret / vol if vol != 0 else 0
    
    # Max Drawdown
    rolling_max = cum_prod.cummax()
    drawdown = (cum_prod - rolling_max) / rolling_max
    max_dd = drawdown.min()
    
    return {
        'Strategy': label,
        'Total Return (Full Period)': f"{total_ret*100:.2f}%",
        'Annualized Return': f"{ann_ret*100:.2f}%",
        'Sharpe Ratio': round(sharpe, 2),
        'Max Drawdown': f"{max_dd*100:.2f}%"
    }

def run_master_consolidation():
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
    
    # Filter for full years
    df = df[(df['Date'] >= '2011-01-01') & (df['Date'] <= '2025-12-31')]
    
    # --- YEARLY BREAKOUT TABLE ---
    yearly_rows = []
    years = sorted(df['Date'].dt.year.unique())
    
    # Calculate Returns for each strategy across the FULL timeframe
    full_period_rets = {'SPY': df['spy_ret']}
    
    for T in [15, 25]:
        is_spy = (df['Illumination_%'] >= T)
        is_vix = (~is_spy) & (df['Adj Close_SPY'] < df['sma_50'])
        
        strat_ret = np.zeros(len(df))
        strat_ret[is_spy] = df.loc[is_spy, 'spy_ret']
        strat_ret[is_vix] = df.loc[is_vix, 'vix_ret']
        full_period_rets[f'Hybrid_{T}%'] = pd.Series(strat_ret)
        
        # Add column to DF for yearly slice
        df[f'strat_{T}'] = strat_ret

    for year in years:
        ydf = df[df['Date'].dt.year == year]
        row = {'Year': year, 'SPY': f"{(ydf['spy_ret']+1).prod()-1:.1%}"}
        for T in [15, 25]:
            row[f'Hybrid_{T}%'] = f"{(ydf[f'strat_{T}']+1).prod()-1:.1%}"
        yearly_rows.append(row)

    # --- FINAL AGGREGATE TABLE ---
    agg_metrics = []
    agg_metrics.append(calculate_full_metrics(full_period_rets['SPY'], 'S&P 500 (Benchmark)'))
    agg_metrics.append(calculate_full_metrics(full_period_rets['Hybrid_15%'], 'Lunar Hybrid 15%'))
    agg_metrics.append(calculate_full_metrics(full_period_rets['Hybrid_25%'], 'Lunar Hybrid 25%'))
    
    return pd.DataFrame(yearly_rows), pd.DataFrame(agg_metrics)

if __name__ == "__main__":
    yearly_table, master_agg = run_master_consolidation()
    
    print("\n--- MASTER YEARLY PERFORMANCE COMPARISON (2011-2025) ---")
    print(yearly_table.to_string(index=False))
    
    print("\n--- FULL 15-YEAR CONSOLIDATED METRICS ---")
    print(master_agg.to_string(index=False))
