import pandas as pd
import numpy as np
from scipy import stats
import warnings

warnings.filterwarnings('ignore')

def analyze_significance():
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
    df['vix_level'] = df['Adj Close_VIX']
    df['sma_50'] = df['Adj Close_SPY'].rolling(50).mean()
    df = df.dropna().reset_index(drop=True)
    
    # 15-Year Filter
    df = df[(df['Date'] >= '2011-01-01') & (df['Date'] <= '2025-12-31')]

    # Test Thresholds
    for T in [15, 25]:
        print(f"\n--- TESTING THRESHOLD: {T}% ---")
        new_moon_mask = (df['Illumination_%'] < T)
        below_sma = (df['Adj Close_SPY'] < df['sma_50'])
        
        nm_spy_rets = df[new_moon_mask]['spy_ret']
        other_spy_rets = df[~new_moon_mask]['spy_ret']

        # 1. Market Volatility (Levene's Test)
        _, p_val_vol = stats.levene(nm_spy_rets, other_spy_rets)
        print(f"1. Market Volatility P-Value: {p_val_vol:.4f}")
        
        # 2. VIX Level (T-Test)
        nm_vix_levels = df[new_moon_mask]['vix_level']
        other_vix_levels = df[~new_moon_mask]['vix_level']
        _, p_val_vix = stats.ttest_ind(nm_vix_levels, other_vix_levels, equal_var=False)
        print(f"2. VIX Level P-Value: {p_val_vix:.4f}")

        # 3. Strategy Interaction (Specific Alpha)
        # Does the VIX return more in a Downtrend if it's a New Moon?
        target_vix_rets = df[new_moon_mask & below_sma]['vix_ret']
        control_vix_rets = (~new_moon_mask & below_sma)
        
        # Compare VIX returns in Downtrend (Moon vs No Moon)
        vix_in_downtrend_nm = df[new_moon_mask & below_sma]['vix_ret']
        vix_in_downtrend_other = df[~new_moon_mask & below_sma]['vix_ret']
        
        _, p_val_int = stats.ttest_ind(vix_in_downtrend_nm, vix_in_downtrend_other, equal_var=False)
        print(f"3. VIX Strategy Interaction P-Value: {p_val_int:.4f}")

        # 5. VIX Volatility (Standard Deviation of VIX Returns)
        nm_vix_rets = df[new_moon_mask]['vix_ret']
        other_vix_rets = df[~new_moon_mask]['vix_ret']
        _, p_val_vix_vol = stats.levene(nm_vix_rets, other_vix_rets)
        print(f"5. VIX Volatility P-Value: {p_val_vix_vol:.4f}")
        print(f"   NM VIX Vol: {nm_vix_rets.std()*100:.2f}%, Other: {other_vix_rets.std()*100:.2f}%")

        # 6. Market Skewness (Is the market more 'crash-prone' or 'rocket-prone'?)
        skew_nm = stats.skew(nm_spy_rets)
        skew_other = stats.skew(other_spy_rets)
        # We can use a permutation test for skewness if we want, but for now just compare
        print(f"6. Market Skewness: NM: {skew_nm:.4f}, Other: {skew_other:.4f}")

if __name__ == "__main__":
    analyze_significance()
