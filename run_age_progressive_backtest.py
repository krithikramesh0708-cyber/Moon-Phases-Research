import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings('ignore')

def calculate_metrics(returns, label, vix_mask=None, vix_returns=None):
    cum_prod = (1 + returns).cumprod()
    total_ret = cum_prod.iloc[-1] - 1
    ann_ret = (1 + total_ret)**(252/len(returns)) - 1
    vol = returns.std() * np.sqrt(252)
    sharpe = ann_ret / vol if vol != 0 else 0
    rolling_max = cum_prod.cummax()
    drawdown = (cum_prod - rolling_max) / rolling_max
    max_dd = drawdown.min()
    
    vix_days = 0
    if vix_mask is not None:
        vix_days = vix_mask.sum()
        
    return {
        'Strategy': label,
        'Total Return': f"{total_ret*100:.2f}%",
        'Annualized': f"{ann_ret*100:.2f}%",
        'Sharpe': round(sharpe, 2),
        'Max DD': f"{max_dd*100:.2f}%",
        'VIX Days': vix_days
    }

def run_age_backtest():
    # Load Data
    spy = pd.read_csv('untitled folder/SPY_Data - Masterlist.csv')
    moon = pd.read_csv('untitled folder/Luminosity_Data - Masterlist.csv')
    vix = pd.read_csv('untitled folder/Volatility_Data - Sheet1.csv')
    
    for d in [spy, moon, vix]: d['Date'] = pd.to_datetime(d['Date'])
    
    df = pd.merge(spy[['Date', 'Adj Close']], moon[['Date', 'Age_days']], on='Date')
    df = pd.merge(df, vix[['Date', 'Adj Close']], on='Date', suffixes=('_SPY', '_VIX'))
    df = df.sort_values('Date')
    
    df['spy_ret'] = df['Adj Close_SPY'].pct_change()
    df['vix_ret'] = df['Adj Close_VIX'].pct_change()
    df['sma_50'] = df['Adj Close_SPY'].rolling(50).mean()
    df = df.dropna().reset_index(drop=True)
    df = df[(df['Date'] >= '2011-01-01') & (df['Date'] <= '2025-12-31')]

    # Define Signals
    is_uptrend = (df['Adj Close_SPY'] >= df['sma_50'])
    is_downtrend = (~is_uptrend)
    
    # Age Quarters
    is_q1 = (df['Age_days'] < 7.4)
    is_q2 = (df['Age_days'] >= 7.4) & (df['Age_days'] < 14.75)
    is_q3 = (df['Age_days'] >= 14.75) & (df['Age_days'] < 22.1)
    is_q4 = (df['Age_days'] >= 22.1)
    
    results = []
    
    # 1. S&P 500
    results.append(calculate_metrics(df['spy_ret'], 'S&P 500 (Benchmark)'))
    
    # 2. Lunar Hybrid 25% (Comparison)
    # illum_25 logic (Old strategy)
    moon_full = pd.read_csv('untitled folder/Luminosity_Data - Masterlist.csv')
    moon_full['Date'] = pd.to_datetime(moon_full['Date'])
    df_h = pd.merge(df, moon_full[['Date', 'Illumination_%']], on='Date')
    is_vix_h25 = (df_h['Illumination_%'] < 25) & (df_h['Adj Close_SPY'] < df_h['sma_50'])
    h25_ret = np.zeros(len(df_h))
    h25_ret[~is_vix_h25] = df_h.loc[~is_vix_h25, 'spy_ret']
    h25_ret[is_vix_h25] = df_h.loc[is_vix_h25, 'vix_ret']
    results.append(calculate_metrics(pd.Series(h25_ret, index=df_h.index), 'Old Lunar Hybrid 25%'))

    # 3. New Strategy: Tiered Progressive Age
    # Logic:
    # - If Uptrend: SPY
    # - If Downtrend:
    #   - Q1: SPY (Always long during strong moon)
    #   - Q2 & Q3: Cash (Safe haven)
    #   - Q4: VIX (The Kill Zone)
    
    strat_ret = np.zeros(len(df))
    strat_ret[:] = df['spy_ret'] # Default to SPY (covers uptrend and Q1 Downtrend)
    
    # Transition to Cash for Q2/Q3 downtrends
    is_cash = is_downtrend & (is_q2 | is_q3)
    strat_ret[is_cash] = 0
    
    # Transition to VIX for Q4 downtrends
    is_vix_age = is_downtrend & is_q4
    strat_ret[is_vix_age] = df.loc[is_vix_age, 'vix_ret']
    
    results.append(calculate_metrics(pd.Series(strat_ret, index=df.index), 'Progressive Age Strategy', vix_mask=is_vix_age))

    # 4. "The Progressive Slider" (Linear Exposure)
    # VIX Exposure Weight = Age / MaxAge during downtrends
    # This is "holding more and more" VIX
    slider_ret = np.zeros(len(df))
    for i in range(len(df)):
        if df.iloc[i]['Adj Close_SPY'] >= df.iloc[i]['sma_50']:
            slider_ret[i] = df.iloc[i]['spy_ret']
        else:
            # Downtrend: Weight VIX by age
            age = df.iloc[i]['Age_days']
            v_weight = age / 29.53 # 0.0 at New Moon, 1.0 at End of Cycle
            s_weight = 1.0 - v_weight
            slider_ret[i] = (s_weight * df.iloc[i]['spy_ret']) + (v_weight * df.iloc[i]['vix_ret'])
            
    results.append(calculate_metrics(pd.Series(slider_ret, index=df.index), 'Linear Age Slider (VIX Weight)'))

    return pd.DataFrame(results)

if __name__ == "__main__":
    print("\n--- PERFORMANCE SUMMARY: PROGRESSIVE AGE STRATEGIES (2011-2025) ---")
    results_df = run_age_backtest()
    print(results_df.to_string(index=False))
