import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings('ignore')

def run_hybrid_strategy(df, illumination_series, threshold=25):
    # Logic: Long VIX if (Illum < threshold) AND (Price < SMA-50). Else SPY.
    is_vix = (illumination_series < threshold) & (df['Adj Close_SPY'] < df['sma_50'])
    returns = np.zeros(len(df))
    returns[~is_vix] = df.loc[~is_vix, 'spy_ret']
    returns[is_vix] = df.loc[is_vix, 'vix_ret']
    
    cum_prod = (1 + returns).cumprod()
    final_ret = cum_prod[-1] - 1
    
    # Max Drawdown
    rolling_max = np.maximum.accumulate(cum_prod)
    drawdown = (cum_prod - rolling_max) / rolling_max
    max_dd = drawdown.min()
    
    return final_ret, (returns[is_vix] > 0).mean() if is_vix.sum() > 0 else 0, max_dd

def perform_statistical_test():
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
    df = df[(df['Date'] >= '2011-01-01') & (df['Date'] <= '2025-12-31')].reset_index(drop=True)
    
    # 1. Actual Result
    actual_ret, actual_win_rate, actual_mdd = run_hybrid_strategy(df, df['Illumination_%'], threshold=15)
    
    # 2. Monte Carlo Simulation (Permutation Test)
    n_simulations = 10000
    random_rets = []
    random_win_rates = []
    random_mdds = []
    
    print(f"Running {n_simulations} Monte Carlo simulations (Threshold 15%)...")
    
    illum_values = df['Illumination_%'].values
    
    for i in range(n_simulations):
        if i % 1000 == 0:
            print(f"Simulation {i}/{n_simulations}...")
        shuffled_illum = np.random.permutation(illum_values)
        r, w, m = run_hybrid_strategy(df, shuffled_illum, threshold=15)
        random_rets.append(r)
        random_win_rates.append(w)
        random_mdds.append(m)
    
    random_rets = np.array(random_rets)
    random_win_rates = np.array(random_win_rates)
    random_mdds = np.array(random_mdds)
    
    # P-Value calculation
    p_ret = (random_rets >= actual_ret).mean()
    p_win = (random_win_rates >= actual_win_rate).mean()
    # For Max DD, a "better" result is a HIGHER (less negative) number
    p_mdd = (random_mdds >= actual_mdd).mean()
    
    print("\n--- STATISTICAL SIGNIFICANCE RESULTS (15-Year Data) ---")
    print(f"Actual Strategy Total Return: {actual_ret*100:.2f}%")
    print(f"Actual Strategy VIX Win Rate: {actual_win_rate*100:.2f}%")
    print(f"Actual Strategy Max Drawdown: {actual_mdd*100:.2f}%")
    print("-" * 50)
    print(f"Monte Carlo Avg Return (Random): {random_rets.mean()*100:.2f}%")
    print(f"Monte Carlo Avg Win Rate (Random): {random_win_rates.mean()*100:.2f}%")
    print(f"Monte Carlo Avg Max Drawdown (Random): {random_mdds.mean()*100:.2f}%")
    print("-" * 50)
    print(f"P-Value (Total Return): {p_ret:.4f}")
    print(f"P-Value (Win Rate): {p_win:.4f}")
    print(f"P-Value (Max Drawdown): {p_mdd:.4f}")
    
    if p_ret < 0.05:
        print("\nCONCLUSION: The result is STATISTICALLY SIGNIFICANT (p < 0.05).")
        print("There is a less than 5% chance this outperformance was due to luck.")
    else:
        print("\nCONCLUSION: The result is NOT statistically significant (p >= 0.05).")
        print("The outperformance could reasonably be attributed to random chance.")

if __name__ == "__main__":
    perform_statistical_test()
