import pandas as pd
import numpy as np
from scipy import stats
import warnings

warnings.filterwarnings('ignore')

def scan_significance():
    spy = pd.read_csv('untitled folder/SPY_Data - Masterlist.csv')
    moon = pd.read_csv('untitled folder/Luminosity_Data - Masterlist.csv')
    for d in [spy, moon]: d['Date'] = pd.to_datetime(d['Date'])
    df = pd.merge(spy[['Date', 'Adj Close']], moon, on='Date')
    df['spy_ret'] = df['Adj Close'].pct_change()
    df = df.dropna().reset_index(drop=True)
    df = df[(df['Date'] >= '2011-01-01') & (df['Date'] <= '2025-12-31')]

    results = []

    def log_test(name, series1, series2):
        if len(series1) < 30 or len(series2) < 30: return
        # T-Test (Mean)
        _, p_mean = stats.ttest_ind(series1, series2, equal_var=False)
        # Levene (Volatility)
        _, p_vol = stats.levene(series1, series2)
        
        if p_mean < 0.05:
            results.append(f"SIGNIFICANT MEAN: {name} (p={p_mean:.4f}, Mean1={series1.mean()*100:.4f}%, Mean2={series2.mean()*100:.4f}%)")
        if p_vol < 0.05:
            results.append(f"SIGNIFICANT VOLATILITY: {name} (p={p_vol:.4f}, Vol1={series1.std()*100:.4f}%, Vol2={series2.std()*100:.4f}%)")

    # Tests
    # 1. New Moon vs Rest
    log_test("New Moon (<15%) vs Rest", df[df['Illumination_%']<15]['spy_ret'], df[df['Illumination_%']>=15]['spy_ret'])
    
    # 2. Full Moon vs Rest
    log_test("Full Moon (>85%) vs Rest", df[df['Illumination_%']>85]['spy_ret'], df[df['Illumination_%']<=85]['spy_ret'])
    
    # 3. Perigee vs Rest
    dist_q20 = df['Distance_km'].quantile(0.20)
    log_test("Perigee (Closest 20%) vs Rest", df[df['Distance_km']<dist_q20]['spy_ret'], df[df['Distance_km']>=dist_q20]['spy_ret'])
    
    # 4. Apogee vs Rest
    dist_q80 = df['Distance_km'].quantile(0.80)
    log_test("Apogee (Farthest 20%) vs Rest", df[df['Distance_km']>dist_q80]['spy_ret'], df[df['Distance_km']<=dist_q80]['spy_ret'])
    
    # 5. New Moon + Perigee ("Super New Moon") vs Rest
    log_test("Super New Moon (NM+Perigee) vs Rest", df[(df['Illumination_%']<15) & (df['Distance_km']<dist_q20)]['spy_ret'], df[~((df['Illumination_%']<15) & (df['Distance_km']<dist_q20))]['spy_ret'])

    print(f"--- SCAN COMPLETE: FOUND {len(results)} SIGNIFICANT RELATIONSHIPS ---")
    for r in results:
        print(r)

if __name__ == "__main__":
    scan_significance()
