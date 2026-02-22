import pandas as pd
import numpy as np
from scipy import stats
import warnings

warnings.filterwarnings('ignore')

def analyze_expanded_significance():
    # Load Data
    spy = pd.read_csv('untitled folder/SPY_Data - Masterlist.csv')
    moon = pd.read_csv('untitled folder/Luminosity_Data - Masterlist.csv')
    
    for d in [spy, moon]: d['Date'] = pd.to_datetime(d['Date'])
    
    df = pd.merge(spy[['Date', 'Adj Close']], moon, on='Date')
    df = df.sort_values('Date')
    
    df['spy_ret'] = df['Adj Close'].pct_change()
    df = df.dropna().reset_index(drop=True)
    df = df[(df['Date'] >= '2011-01-01') & (df['Date'] <= '2025-12-31')]

    print("--- EXPANDED LUNAR SIGNIFICANCE SEARCH ---")

    # 1. Supermoons / Perigee (Distance_km)
    # Median Distance
    median_dist = df['Distance_km'].median()
    close_mask = (df['Distance_km'] < df['Distance_km'].quantile(0.10)) # Closest 10%
    far_mask = (df['Distance_km'] > df['Distance_km'].quantile(0.90))   # Farthest 10%
    
    _, p_dist_vol = stats.levene(df[close_mask]['spy_ret'], df[far_mask]['spy_ret'])
    print(f"\n1. Perigee (Closest 10%) vs Apogee (Farthest 10%):")
    print(f"   Volatility P-Value: {p_dist_vol:.4f}")
    
    # 2. Moon Age (Phases)
    # Phase 0: New Moon (0-3.6 days, 25.8-29.5 days)
    # Phase 2: Full Moon (11-18 days)
    new_moon_age = (df['Age_days'] < 3) | (df['Age_days'] > 26.5)
    full_moon_age = (df['Age_days'] > 11.5) & (df['Age_days'] < 17.5)
    
    _, p_age_vol = stats.levene(df[new_moon_age]['spy_ret'], df[full_moon_age]['spy_ret'])
    print(f"\n2. Moon Age: New Moon vs Full Moon Age windows:")
    print(f"   Volatility P-Value: {p_age_vol:.4f}")

    # 3. Diameter (Arcsec)
    # Smallest vs Largest
    small_mask = (df['Diameter_arcsec'] < df['Diameter_arcsec'].quantile(0.10))
    large_mask = (df['Diameter_arcsec'] > df['Diameter_arcsec'].quantile(0.90))
    _, p_diam_vol = stats.levene(df[small_mask]['spy_ret'], df[large_mask]['spy_ret'])
    print(f"\n3. Diameter (Apparent Size): Smallest vs Largest 10%:")
    print(f"   Volatility P-Value: {p_diam_vol:.4f}")

    # 4. Momentum (Change in Illumination)
    df['illum_diff'] = df['Illumination_%'].diff()
    fast_waxing = (df['illum_diff'] > df['illum_diff'].quantile(0.90))
    fast_waning = (df['illum_diff'] < df['illum_diff'].quantile(0.10))
    _, p_mom_ret = stats.ttest_ind(df[fast_waxing]['spy_ret'], df[fast_waning]['spy_ret'], equal_var=False)
    print(f"\n4. Momentum (Fast Waxing vs Fast Waning):")
    print(f"   Return P-Value: {p_mom_ret:.4f}")

if __name__ == "__main__":
    analyze_expanded_significance()
