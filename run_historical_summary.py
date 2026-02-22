import pandas as pd
import numpy as np

def load_master_data():
    spy = pd.read_csv('SPY_Data - Masterlist.csv')
    moon = pd.read_csv('Luminosity_Data - Masterlist.csv')
    vix = pd.read_csv('Volatility_Data - Sheet1.csv')
    
    for d in [spy, moon, vix]: d['Date'] = pd.to_datetime(d['Date'])
    
    df = pd.merge(spy[['Date', 'Adj Close']], moon[['Date', 'Illumination_%']], on='Date')
    df = pd.merge(df, vix[['Date', 'Adj Close']], on='Date', suffixes=('_SPY', '_VIX'))
    df = df.sort_values('Date')
    
    df['spy_ret'] = df['Adj Close_SPY'].pct_change()
    df['vix_ret'] = df['Adj Close_VIX'].pct_change()
    df['sma_50'] = df['Adj Close_SPY'].rolling(50).mean()
    
    return df.dropna().reset_index(drop=True)

def calculate_metrics(returns):
    cum_prod = (1 + returns).cumprod()
    total_ret = cum_prod.iloc[-1] - 1
    ann_ret = (1 + total_ret)**(252/len(returns)) - 1
    vol = returns.std() * np.sqrt(252)
    sharpe = ann_ret / vol if vol != 0 else 0
    rolling_max = cum_prod.cummax()
    drawdown = (cum_prod - rolling_max) / rolling_max
    max_dd = drawdown.min()
    return total_ret, ann_ret, sharpe, max_dd

def run_master_analysis():
    df = load_master_data()
    df = df[(df['Date'] >= '2011-01-01') & (df['Date'] <= '2025-12-31')]
    
    results = []
    
    # Yearly Breakout
    years = sorted(df['Date'].dt.year.unique())
    for year in years:
        ydf = df[df['Date'].dt.year == year].copy()
        if len(ydf) < 50: continue
        
        # SPY
        tr_spy, ar_spy, sh_spy, mdd_spy = calculate_metrics(ydf['spy_ret'])
        
        # 15% and 25%
        row = {'Year': year, 'SPY_Ret': f"{tr_spy*100:.2f}%", 'SPY_Sharpe': round(sh_spy, 2)}
        
        for T in [15, 25]:
            is_spy = (ydf['Illumination_%'] >= T)
            is_vix = (~is_spy) & (ydf['Adj Close_SPY'] < ydf['sma_50'])
            strat_ret = np.zeros(len(ydf))
            strat_ret[is_spy] = ydf.loc[is_spy, 'spy_ret']
            strat_ret[is_vix] = ydf.loc[is_vix, 'vix_ret']
            
            tr, ar, sh, mdd = calculate_metrics(pd.Series(strat_ret))
            row[f'Hyg_{T}%_Ret'] = f"{tr*100:.2f}%"
            row[f'Hyg_{T}%_Sharpe'] = round(sh, 2)
        
        results.append(row)
    
    # Full 15-Year Aggregate
    full_res = []
    # SPY
    tr_spy, ar_spy, sh_spy, mdd_spy = calculate_metrics(df['spy_ret'])
    full_res.append({'Strategy': 'S&P 500 (SPY)', 'Total Return': f"{tr_spy*100:.2f}%", 'Ann. Return': f"{ar_spy*100:.2f}%", 'Sharpe': round(sh_spy, 2), 'Max DD': f"{mdd_spy*100:.2f}%"})
    
    for T in [15, 25]:
        is_spy = (df['Illumination_%'] >= T)
        is_vix = (~is_spy) & (df['Adj Close_SPY'] < df['sma_50'])
        strat_ret = np.zeros(len(df))
        strat_ret[is_spy] = df.loc[is_spy, 'spy_ret']
        strat_ret[is_vix] = df.loc[is_vix, 'vix_ret']
        
        tr, ar, sh, mdd = calculate_metrics(pd.Series(strat_ret))
        full_res.append({'Strategy': f'Lunar Hybrid {T}%', 'Total Return': f"{tr*100:.2f}%", 'Ann. Return': f"{ar*100:.2f}%", 'Sharpe': round(sh, 2), 'Max DD': f"{mdd*100:.2f}%"})
        
    return pd.DataFrame(results), pd.DataFrame(full_res)

if __name__ == "__main__":
    yearly, aggregate = run_master_analysis()
    print("Aggregate Summary (2011-2025):")
    print(aggregate.to_string(index=False))
    print("\nYearly Return Comparison:")
    print(yearly.to_string(index=False))
