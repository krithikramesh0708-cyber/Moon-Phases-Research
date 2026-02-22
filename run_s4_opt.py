import pandas as pd
import numpy as np
import os

def load_data():
    spy = pd.read_csv('SPY_Data - Masterlist.csv')
    moon = pd.read_csv('Luminosity_Data - Masterlist.csv')
    for d in [spy, moon]: d['Date'] = pd.to_datetime(d['Date'])
    df = pd.merge(spy[['Date', 'Adj Close']], moon[['Date', 'Illumination_%']], on='Date')
    df = df.sort_values('Date')
    df['spy_return'] = df['Adj Close'].pct_change()
    return df.dropna().reset_index(drop=True)

def run_opt():
    full_df = load_data()
    thresholds = [5, 10, 15, 20, 25]
    years_opt = [2015, 2016, 2017, 2018, 2019, 2020]
    results = []

    for t in thresholds:
        row = {'Threshold': f"{t}%"}
        for year in years_opt:
            df = full_df[full_df['Date'].dt.year == year].copy()
            if df.empty: continue
            
            # Strategy: Cash if Illum < t, else Long SPY
            strat_ret = np.where(df['Illumination_%'] < t, 0.0, df['spy_return'])
            
            cum_strat = (1 + strat_ret).prod() - 1
            vol_strat = strat_ret.std() * np.sqrt(252)
            sharpe = cum_strat / vol_strat if vol_strat != 0 else 0
            row[year] = round(sharpe, 3)
        results.append(row)
    
    return pd.DataFrame(results)

if __name__ == "__main__":
    try:
        res_df = run_opt()
        print("OPTIMIZATION_RESULTS_START")
        print(res_df.to_string(index=False))
        print("OPTIMIZATION_RESULTS_END")
    except Exception as e:
        print(f"ERROR: {str(e)}")
