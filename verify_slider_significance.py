import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings('ignore')

def run_slider_logic(df, age_series):
    # Fixed inputs: spy_ret, vix_ret, below_sma
    # Variable input: age_series
    
    spy_rets = df['spy_ret'].values
    vix_rets = df['vix_ret'].values
    is_downtrend = (df['Adj Close_SPY'] < df['sma_50']).values
    
    # Calculate weights
    weights = age_series / 29.53
    
    # Strategy returns
    # Default to SPY
    strat_rets = spy_rets.copy()
    
    # Replace with weighted return only in downtrend
    mask = is_downtrend
    vix_weighted = (1.0 - weights[mask]) * spy_rets[mask] + weights[mask] * vix_rets[mask]
    strat_rets[mask] = vix_weighted
    
    # Performance metrics
    cum_prod = np.cumprod(1 + strat_rets)
    total_ret = cum_prod[-1] - 1
    
    # Sharpe Ratio
    ann_ret = (1 + total_ret)**(252/len(strat_rets)) - 1
    vol = np.std(strat_rets) * np.sqrt(252)
    sharpe = ann_ret / vol if vol != 0 else 0
    
    return total_ret, sharpe

def verify_luck():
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
    df = df[(df['Date'] >= '2011-01-01') & (df['Date'] <= '2025-12-31')].reset_index(drop=True)

    # 1. Actual Result
    actual_ret, actual_sharpe = run_slider_logic(df, df['Age_days'].values)
    print(f"ACTUAL SLIDER: Total={actual_ret*100:,.2f}%, Sharpe={actual_sharpe:.2f}")

    # 2. Monte Carlo
    n_sims = 10000
    random_rets = []
    random_sharpes = []
    
    age_values = df['Age_days'].values
    
    print(f"Running {n_sims} Monte Carlo simulations (Randomizing Moon Age)...")
    
    for i in range(n_sims):
        # Permutation Test: Shuffle the link between Moon Age and specific market days
        shuffled_age = np.random.permutation(age_values)
        r, s = run_slider_logic(df, shuffled_age)
        random_rets.append(r)
        random_sharpes.append(s)
        
        if i % 2000 == 0 and i > 0:
            print(f"  Simulation {i}/{n_sims}...")

    random_rets = np.array(random_rets)
    random_sharpes = np.array(random_sharpes)

    # Calculate P-Values
    p_ret = (random_rets >= actual_ret).mean()
    p_sharpe = (random_sharpes >= actual_sharpe).mean()

    print("\n--- FINAL LUCK VERIFICATION (MONTE CARLO) ---")
    print(f"Actual Return: {actual_ret*100:,.2f}%")
    print(f"Mean Random Return: {random_rets.mean()*100:,.2f}%")
    print(f"Actual Sharpe: {actual_sharpe:.4f}")
    print(f"Mean Random Sharpe: {random_sharpes.mean():.4f}")
    
    print(f"\n1. Total Return P-Value: {p_ret:.4f}")
    print(f"   (Probability that a random moon cycle beats the 456,581% return)")
    
    print(f"\n2. Sharpe Ratio P-Value: {p_sharpe:.4f}")
    print(f"   (Probability that a random moon cycle beats the 1.56 Sharpe)")

    if p_sharpe < 0.05:
        print("\nVERDICT: THE SLIDER STRATEGY IS STATISTICALLY SIGNIFICANT (p < 0.05)")
        print("This means the Moon's specific timing for the hedge is scientifically superior to random luck.")
    else:
        print("\nVERDICT: NOT STATISTICALLY SIGNIFICANT.")
        print("While the return is high, a random cycle could occasionally produce similar results.")

if __name__ == "__main__":
    verify_luck()
