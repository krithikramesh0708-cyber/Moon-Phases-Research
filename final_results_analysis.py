import pandas as pd
import numpy as np

def calculate_metrics(returns):
    if len(returns) == 0: return 0, 0, 0, 0
    cum_prod = (1 + returns).cumprod()
    total_ret = cum_prod.iloc[-1] - 1
    ann_ret = (1 + total_ret)**(252/len(returns)) - 1
    vol = returns.std() * np.sqrt(252)
    sharpe = ann_ret / vol if vol > 0 else 0
    rolling_max = cum_prod.cummax()
    drawdown = (cum_prod - rolling_max) / rolling_max
    max_dd = drawdown.min()
    return total_ret, ann_ret, sharpe, max_dd

def run_analysis():
    spy = pd.read_csv('SPY_Data - Masterlist.csv')
    moon = pd.read_csv('Luminosity_Data - Masterlist.csv')
    vix = pd.read_csv('Volatility_Data - Sheet1.csv')
    
    for d in [spy, moon, vix]: d['Date'] = pd.to_datetime(d['Date'])
    
    df = pd.merge(spy[['Date', 'Adj Close']], moon[['Date', 'Illumination_%']], on='Date')
    df = pd.merge(df, vix[['Date', 'Adj Close']], on='Date', suffixes=('_SPY', '_VIX'))
    df = df.sort_values('Date')
    
    df['spy_return'] = df['Adj Close_SPY'].pct_change()
    df['vix_return'] = df['Adj Close_VIX'].pct_change()
    df['sma_50'] = df['Adj Close_SPY'].rolling(50).mean()
    df = df.dropna()
    
    # Filter 2011-2025
    df = df[(df['Date'] >= '2011-01-01') & (df['Date'] <= '2025-12-31')]
    
    years = sorted(df['Date'].dt.year.unique())
    yearly_results = []
    
    # Total Period Assets
    full_spy_rets = df['spy_return']
    full_h15_rets = np.zeros(len(df))
    full_h25_rets = np.zeros(len(df))
    
    idx_map = {date: i for i, date in enumerate(df['Date'])}
    
    for year in years:
        ydf = df[df['Date'].dt.year == year].copy()
        if len(ydf) < 50: continue
        
        res = {'Year': year}
        
        # S&P Benchmark
        t_spy, a_spy, s_spy, d_spy = calculate_metrics(ydf['spy_return'])
        res['SPY Return'] = f"{t_spy*100:.1f}%"
        res['SPY Sharpe'] = round(s_spy, 2)
        res['SPY MaxDD'] = f"{d_spy*100:.1f}%"
        
        for T in [15, 25]:
            is_spy = (ydf['Illumination_%'] >= T)
            is_vix = (~is_spy) & (ydf['Adj Close_SPY'] < ydf['sma_50'])
            
            strat_ret = np.zeros(len(ydf))
            strat_ret[is_spy] = ydf.loc[is_spy, 'spy_return']
            strat_ret[is_vix] = ydf.loc[is_vix, 'vix_return']
            
            # Fill full period arrays
            for i, date in enumerate(ydf['Date']):
                orig_idx = idx_map[date]
                if T == 15: full_h15_rets[orig_idx] = strat_ret[i]
                else: full_h25_rets[orig_idx] = strat_ret[i]
                
            t, a, s, dd = calculate_metrics(pd.Series(strat_ret))
            res[f'H{T}% Ret'] = f"{t*100:.1f}%"
            res[f'H{T}% Sharpe'] = round(s, 2)
            res[f'H{T}% MaxDD'] = f"{dd*100:.1f}%"
            
        yearly_results.append(res)
    
    # Full Period Aggregate
    full_spy_t, _, full_spy_s, full_spy_d = calculate_metrics(full_spy_rets)
    full_h15_t, _, full_h15_s, full_h15_d = calculate_metrics(pd.Series(full_h15_rets))
    full_h25_t, _, full_h25_s, full_h25_d = calculate_metrics(pd.Series(full_h25_rets))
    
    agg = [
        {'Strategy': 'S&P 500', 'Total Return': f"{full_spy_t*100:.1f}%", 'Sharpe': round(full_spy_s, 2), 'MaxDD': f"{full_spy_d*100:.1f}%"},
        {'Strategy': 'Hybrid 15%', 'Total Return': f"{full_h15_t*100:.1f}%", 'Sharpe': round(full_h15_s, 2), 'MaxDD': f"{full_h15_d*100:.1f}%"},
        {'Strategy': 'Hybrid 25%', 'Total Return': f"{full_h25_t*100:.1f}%", 'Sharpe': round(full_h25_s, 2), 'MaxDD': f"{full_h25_d*100:.1f}%"}
    ]
    
    return pd.DataFrame(yearly_results), pd.DataFrame(agg)

if __name__ == "__main__":
    yearly, aggregate = run_analysis()
    print("ANALYSIS_RESULTS_START")
    print(yearly.to_string(index=False))
    print("\nOVERALL_AGGREGATE")
    print(aggregate.to_string(index=False))
    print("ANALYSIS_RESULTS_END")
