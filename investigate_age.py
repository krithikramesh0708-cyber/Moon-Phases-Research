import pandas as pd
import numpy as np
from scipy import stats
import warnings

warnings.filterwarnings('ignore')

def investigate_age_significance():
    spy = pd.read_csv('untitled folder/SPY_Data - Masterlist.csv')
    moon = pd.read_csv('untitled folder/Luminosity_Data - Masterlist.csv')
    spy['Date'] = pd.to_datetime(spy['Date'])
    moon['Date'] = pd.to_datetime(moon['Date'])
    df = pd.merge(spy[['Date', 'Adj Close']], moon[['Date', 'Age_days']], on='Date')
    df['spy_ret'] = df['Adj Close'].pct_change()
    df = df.dropna()
    
    # Analyze the correlation direction
    corr, p = stats.spearmanr(df['Age_days'], df['spy_ret'])
    print(f"Age vs Returns Correlation: {corr:.4f} (p={p:.4f})")
    
    # Split by Moon Half (Young vs Old)
    young = df[df['Age_days'] < 14.75]['spy_ret']
    old = df[df['Age_days'] >= 14.75]['spy_ret']
    
    t, p_ttest = stats.ttest_ind(young, old, equal_var=False)
    print(f"\nYoung Moon (New -> Full) Avg Return: {young.mean()*100:.4f}%")
    print(f"Old Moon (Full -> New) Avg Return:   {old.mean()*100:.4f}%")
    print(f"P-Value (Difference): {p_ttest:.4f}")

    # Analyze by Moon Quarters
    q1 = df[df['Age_days'] < 7.4]['spy_ret']
    q2 = df[(df['Age_days'] >= 7.4) & (df['Age_days'] < 14.75)]['spy_ret']
    q3 = df[(df['Age_days'] >= 14.75) & (df['Age_days'] < 22.1)]['spy_ret']
    q4 = df[df['Age_days'] >= 22.1]['spy_ret']

    print(f"\nQuarterly returns:")
    print(f"Q1 (New -> 1st Q): {q1.mean()*100:.4f}%")
    print(f"Q2 (1st Q -> Full): {q2.mean()*100:.4f}%")
    print(f"Q3 (Full -> 3rd Q): {q3.mean()*100:.4f}%")
    print(f"Q4 (3rd Q -> New):  {q4.mean()*100:.4f}%")

if __name__ == "__main__":
    investigate_age_significance()
