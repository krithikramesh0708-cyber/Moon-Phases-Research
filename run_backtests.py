import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set style
plt.style.use('fivethirtyeight')

def load_data():
    # Load SPY data
    spy = pd.read_csv('SPY_Data - Masterlist.csv')
    spy['Date'] = pd.to_datetime(spy['Date'])
    spy = spy.sort_values('Date')
    
    # Load Moon data
    moon = pd.read_csv('Luminosity_Data - Masterlist.csv')
    moon['Date'] = pd.to_datetime(moon['Date'])
    moon = moon.sort_values('Date')
    
    # Load VIX data
    # Note: VIX data might have quotes and different format, let's be careful
    vix = pd.read_csv('Volatility_Data - Sheet1.csv')
    vix['Date'] = pd.to_datetime(vix['Date'])
    vix = vix.sort_values('Date')
    
    # Merge all
    df = pd.merge(spy[['Date', 'Adj Close']], moon[['Date', 'Illumination_%', 'Age_days']], on='Date', how='inner')
    df = pd.merge(df, vix[['Date', 'Adj Close']], on='Date', how='inner', suffixes=('_SPY', '_VIX'))
    
    # Calculate Daily Returns
    df['spy_return'] = df['Adj Close_SPY'].pct_change()
    df['vix_return'] = df['Adj Close_VIX'].pct_change()
    
    # Drop first row and filter 2015-2020
    df = df.dropna()
    df = df[(df['Date'] >= '2015-01-01') & (df['Date'] <= '2020-12-31')]
    
    return df.reset_index(drop=True)

def backtest_strategies(df):
    results = df[['Date', 'spy_return', 'vix_return']].copy()
    
    # 0. Benchmark: Buy & Hold SPY
    results['Benchmark'] = results['spy_return']
    
    # 1. New Moon Short Window (±1 day around NM)
    is_nm = (df['Illumination_%'] < 2.0)
    nm_window = (is_nm | is_nm.shift(1) | is_nm.shift(-1)).fillna(False)
    # Position: -1 during window, 0 otherwise
    results['S1_NM_Short'] = np.where(nm_window, -results['spy_return'], 0.0)
    
    # 2. Asymmetric Lunar Short + Long
    # Illum < 10% -> Short, > 70% -> Long, else Cash
    s2_pos = np.zeros(len(df))
    s2_pos[df['Illumination_%'] < 10.0] = -1.0
    s2_pos[df['Illumination_%'] > 70.0] = 1.0
    results['S2_Asym_SL'] = s2_pos * results['spy_return']
    
    # 3. Lunar Change Acceleration
    # Delta Illum > 2% -> Long, < -2% -> Short
    delta_illum = df['Illumination_%'].diff()
    s3_pos = np.zeros(len(df))
    s3_pos[delta_illum > 2.0] = 1.0
    s3_pos[delta_illum < -2.0] = -1.0
    results['S3_Delta_Illum'] = s3_pos * results['spy_return']
    
    # 4. Pure Lunar Exposure Filter
    # Illum < 15% -> Cash, else Long
    s4_pos = np.where(df['Illumination_%'] < 15.0, 0.0, 1.0)
    results['S4_Filter'] = s4_pos * results['spy_return']
    
    # 5. Lunar Volatility Harvest
    # Illum < 15% -> Long VIX, else Long SPY
    results['S5_Vol_Harvest'] = np.where(df['Illumination_%'] < 15.0, results['vix_return'], results['spy_return'])
    
    return results

def calculate_metrics(returns_df):
    metrics = {}
    strategy_names = [col for col in returns_df.columns if col not in ['Date', 'spy_return', 'vix_return']]
    
    for strat in strategy_names:
        ret = returns_df[strat]
        cum_ret = (1 + ret).cumprod()
        
        total_return = cum_ret.iloc[-1] - 1
        ann_return = (total_return + 1) ** (252 / len(ret)) - 1
        vol = ret.std() * np.sqrt(252)
        sharpe = ann_return / vol if vol != 0 else 0
        
        # Max Drawdown
        rolling_max = cum_ret.cummax()
        drawdown = (cum_ret - rolling_max) / rolling_max
        max_dd = drawdown.min()
        
        metrics[strat] = {
            'Total Return': total_return,
            'Annual Return': ann_return,
            'Annual Vol': vol,
            'Sharpe Ratio': sharpe,
            'Max Drawdown': max_dd
        }
    
    return pd.DataFrame(metrics).T

if __name__ == "__main__":
    df = load_data()
    results = backtest_strategies(df)
    metrics = calculate_metrics(results)
    
    # Save results
    metrics.to_csv('strategy_metrics.csv')
    
    # Cumulative P&L Plot
    plt.figure(figsize=(15, 8))
    cols = [col for col in results.columns if col not in ['Date', 'spy_return', 'vix_return']]
    for col in cols:
        plt.plot(results['Date'], (1 + results[col]).cumprod(), label=col)
    
    plt.title('Lunar Strategy P&L Comparison (2015-2020)')
    plt.ylabel('Growth of $1')
    plt.yscale('log')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('strategy_pnl_plot.png')
    
    print("Backtest Complete. Results saved to strategy_metrics.csv and strategy_pnl_plot.png")
    print("\nMetrics Summary:")
    print(metrics)
