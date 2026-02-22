import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings('ignore')

def run_hybrid_logic(df, illum_series, threshold=15):
    spy_rets = df['spy_ret'].values
    vix_rets = df['vix_ret'].values
    is_downtrend = (df['Adj Close_SPY'] < df['sma_50']).values
    
    # Logic: VIX if Downtrend AND Illum < Threshold
    is_vix = is_downtrend & (illum_series < threshold)
    
    strat_rets = np.zeros(len(df))
    strat_rets[~is_vix] = spy_rets[~is_vix]
    strat_rets[is_vix] = vix_rets[is_vix]
    
    cum_prod = np.cumprod(1 + strat_rets)
    total_ret = cum_prod[-1] - 1
    
    ann_ret = (1 + total_ret)**(252/len(strat_rets)) - 1
    vol = np.std(strat_rets) * np.sqrt(252)
    sharpe = ann_ret / vol if vol != 0 else 0
    
    return total_ret, sharpe

def verify_hybrid():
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
    df = df[(df['Date'] >= '2011-01-01') & (df['Date'] <= '2025-12-31')].reset_index(drop=True)

    actual_ret, actual_sharpe = run_hybrid_logic(df, df['Illumination_%'].values, 15)
    print(f"ACTUAL HYBRID 15%: Total={actual_ret*100:,.2f}%, Sharpe={actual_sharpe:.2f}")

    n_sims = 10000
    random_rets = []
    
    illum_values = df['Illumination_%'].values
    
    for i in range(n_sims):
        shuffled_illum = np.random.permutation(illum_values)
        r, s = run_hybrid_logic(df, shuffled_illum, 15)
        random_rets.append(r)

    random_rets = np.array(random_rets)
    p_ret = (random_rets >= actual_ret).mean()

    print(f"Mean Random Hybrid Return: {random_rets.mean()*100:,.2f}%")
    print(f"P-Value: {p_ret:.4f}")

if __name__ == "__main__":
    verify_hybrid()
