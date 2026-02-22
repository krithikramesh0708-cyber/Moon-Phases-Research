import pandas as pd
import numpy as np
from scipy import stats
import warnings

warnings.filterwarnings('ignore')

def brute_force_significance():
    # Load Data
    spy = pd.read_csv('untitled folder/SPY_Data - Masterlist.csv')
    moon = pd.read_csv('untitled folder/Luminosity_Data - Masterlist.csv')
    vix = pd.read_csv('untitled folder/Volatility_Data - Sheet1.csv')
    
    # Robust Date Parsing
    spy['Date'] = pd.to_datetime(spy['Date'])
    moon['Date'] = pd.to_datetime(moon['Date'])
    vix['Date'] = pd.to_datetime(vix['Date'])
    
    df = pd.merge(spy[['Date', 'Adj Close']], moon[['Date', 'Illumination_%', 'Age_days', 'Distance_km']], on='Date')
    df = pd.merge(df, vix[['Date', 'Adj Close']], on='Date', suffixes=('_SPY', '_VIX'))
    df = df.sort_values('Date')
    
    df['spy_ret'] = df['Adj Close_SPY'].pct_change()
    df['vix_ret'] = df['Adj Close_VIX'].pct_change()
    df = df.dropna().reset_index(drop=True)
    
    print(f"Dataset Size: {len(df)} days")
    if len(df) == 0:
        print("ERROR: Merge resulted in empty dataset. Check Date overlaps.")
        return

    lunar_cols = ['Illumination_%', 'Age_days', 'Distance_km']
    market_metrics = ['spy_ret', 'vix_ret']
    
    print("\n--- BRUTE FORCE LUNAR SIGNIFICANCE DISCOVERY ---")
    
    results = []

    # 1. Linear Correlations (Pearson/Spearman)
    for l_col in lunar_cols:
        for m_met in market_metrics:
            # Drop Inf/NaN specifically for this pair
            clean = df[[l_col, m_met]].replace([np.inf, -np.inf], np.nan).dropna()
            corr, p = stats.spearmanr(clean[l_col], clean[m_met])
            if p < 0.05:
                results.append(f"CORRELATION: {l_col} vs {m_met} | p={p:.4f} (rho={corr:.4f})")
            
            # Correlation with Absolute Returns (Volatility proxy)
            corr_abs, p_abs = stats.spearmanr(clean[l_col], np.abs(clean[m_met]))
            if p_abs < 0.05:
                results.append(f"CORRELATION (ABS): {l_col} vs {m_met} | p={p_abs:.4f} (rho={corr_abs:.4f})")

    # 2. Threshold Tests (Compare Top 15% vs Bottom 15%)
    for l_col in lunar_cols:
        for q in [0.15]:
            low_val = df[l_col].quantile(q)
            high_val = df[l_col].quantile(1-q)
            
            mask_low = df[l_col] <= low_val
            mask_high = df[l_col] >= high_val
            
            for m_met in market_metrics:
                s_low = df[mask_low][m_met]
                s_high = df[mask_high][m_met]
                
                # Levene for Volatility
                _, p_vol = stats.levene(s_low, s_high)
                if p_vol < 0.05:
                    results.append(f"VOL DIFF: {l_col} (Low vs High {q}) on {m_met} | p={p_vol:.4f} (VolL={s_low.std()*100:.2f}%, VolH={s_high.std()*100:.2f}%)")

    # 3. New Moon Strategy Condition Significance
    df['sma_50'] = df['Adj Close_SPY'].rolling(50).mean()
    df = df.dropna()
    is_downtrend = df['Adj Close_SPY'] < df['sma_50']
    
    for T in [15, 25]:
        is_nm = df['Illumination_%'] < T
        vix_nm_down = df[is_nm & is_downtrend]['vix_ret']
        vix_other_shared = df[(~is_nm) & is_downtrend]['vix_ret']
        
        _, p_strat = stats.ttest_ind(vix_nm_down, vix_other_shared, equal_var=False)
        if p_strat < 0.05:
            results.append(f"STRATEGY ALPHA: NM {T}% vs Other (during Downtrend) on VIX_RET | p={p_strat:.4f}")

    print(f"\nFound {len(results)} significant relationships (p < 0.05):")
    for r in sorted(list(set(results))):
        print(f"  [!] {r}")

if __name__ == "__main__":
    brute_force_significance()
