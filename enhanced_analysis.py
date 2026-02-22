#!/usr/bin/env python3
"""
Enhanced Moon Phase Analysis - Finding Marginal Edges
This script explores more sophisticated relationships to find any potential predictive value
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.metrics import accuracy_score, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

# Try to import tensorflow
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    TF_AVAILABLE = True
    tf.random.set_seed(42)
except ImportError:
    TF_AVAILABLE = False

np.random.seed(42)
sns.set_style('whitegrid')

print("="*80)
print("ENHANCED MOON PHASE ANALYSIS - SEARCHING FOR MARGINAL EDGES")
print("="*80)

# Load and prepare data
print("\n1. Loading data...")
spy_df = pd.read_csv('SPY_Data - Masterlist.csv')
moon_df = pd.read_csv('Luminosity_Data - Masterlist.csv')

spy_df['Date'] = pd.to_datetime(spy_df['Date'])
moon_df['Date'] = pd.to_datetime(moon_df['Date'], format='%d %b %Y')

spy_df = spy_df.sort_values('Date').reset_index(drop=True)
moon_df = moon_df.sort_values('Date').reset_index(drop=True)

merged_df = pd.merge(spy_df, moon_df, on='Date', how='inner')
merged_df = merged_df[(merged_df['Date'] >= '2015-01-01') & (merged_df['Date'] <= '2020-12-31')]

# Calculate basic features
merged_df['log_return'] = np.log(merged_df['Close'] / merged_df['Close'].shift(1))
merged_df['volatility_10d'] = merged_df['log_return'].rolling(window=10).std()
merged_df['volatility_20d'] = merged_df['log_return'].rolling(window=20).std()
merged_df['moon_phase'] = merged_df['Illumination_%'] / 100.0

# ============================================================================
# ENHANCED FEATURE ENGINEERING
# ============================================================================
print("\n2. Creating enhanced features...")

# Moon phase features
merged_df['moon_illumination'] = merged_df['Illumination_%']
merged_df['moon_age'] = merged_df['Age_days']
merged_df['moon_distance'] = merged_df['Distance_km']

# Cyclic encoding of moon phase (better for neural networks)
merged_df['moon_sin'] = np.sin(2 * np.pi * merged_df['moon_age'] / 29.5)
merged_df['moon_cos'] = np.cos(2 * np.pi * merged_df['moon_age'] / 29.5)

# Binary moon phase indicators
merged_df['is_new_moon'] = (merged_df['Illumination_%'] < 15).astype(int)
merged_df['is_full_moon'] = (merged_df['Illumination_%'] > 85).astype(int)
merged_df['is_waxing'] = (merged_df['moon_age'] < 14.75).astype(int)
merged_df['is_waning'] = (merged_df['moon_age'] >= 14.75).astype(int)

# Market regime features
merged_df['return_5d'] = merged_df['log_return'].rolling(5).sum()
merged_df['return_20d'] = merged_df['log_return'].rolling(20).sum()
merged_df['is_uptrend'] = (merged_df['return_20d'] > 0).astype(int)
merged_df['is_downtrend'] = (merged_df['return_20d'] < 0).astype(int)
merged_df['is_high_vol'] = (merged_df['volatility_20d'] > merged_df['volatility_20d'].median()).astype(int)

# Interaction features (moon phase × market regime)
merged_df['new_moon_x_uptrend'] = merged_df['is_new_moon'] * merged_df['is_uptrend']
merged_df['full_moon_x_uptrend'] = merged_df['is_full_moon'] * merged_df['is_uptrend']
merged_df['new_moon_x_high_vol'] = merged_df['is_new_moon'] * merged_df['is_high_vol']
merged_df['full_moon_x_high_vol'] = merged_df['is_full_moon'] * merged_df['is_high_vol']

# Momentum features
merged_df['rsi_14'] = 50  # Placeholder - would calculate actual RSI
for i in range(14, len(merged_df)):
    gains = merged_df['log_return'].iloc[i-14:i].clip(lower=0).sum()
    losses = -merged_df['log_return'].iloc[i-14:i].clip(upper=0).sum()
    if losses == 0:
        merged_df.loc[i, 'rsi_14'] = 100
    else:
        rs = gains / losses
        merged_df.loc[i, 'rsi_14'] = 100 - (100 / (1 + rs))

merged_df['is_oversold'] = (merged_df['rsi_14'] < 30).astype(int)
merged_df['is_overbought'] = (merged_df['rsi_14'] > 70).astype(int)

# Drop NaN
merged_df = merged_df.dropna().reset_index(drop=True)

print(f"   Created {len(merged_df)} samples with enhanced features")

# ============================================================================
# REGIME-SPECIFIC ANALYSIS
# ============================================================================
print("\n" + "="*80)
print("3. REGIME-SPECIFIC ANALYSIS")
print("="*80)

print("\n3.1 Moon Effects During Different Market Regimes")

# Uptrend vs Downtrend
uptrend_data = merged_df[merged_df['is_uptrend'] == 1]
downtrend_data = merged_df[merged_df['is_downtrend'] == 1]

print("\nDuring UPTRENDS:")
uptrend_moon_stats = uptrend_data.groupby('is_new_moon')['log_return'].agg(['mean', 'std', 'count'])
uptrend_moon_stats.index = ['Other/Full', 'New Moon']
print(uptrend_moon_stats)

print("\nDuring DOWNTRENDS:")
downtrend_moon_stats = downtrend_data.groupby('is_new_moon')['log_return'].agg(['mean', 'std', 'count'])
downtrend_moon_stats.index = ['Other/Full', 'New Moon']
print(downtrend_moon_stats)

# High volatility vs Low volatility
high_vol_data = merged_df[merged_df['is_high_vol'] == 1]
low_vol_data = merged_df[merged_df['is_high_vol'] == 0]

print("\nDuring HIGH VOLATILITY:")
highvol_moon_stats = high_vol_data.groupby('is_full_moon')['log_return'].agg(['mean', 'std', 'count'])
highvol_moon_stats.index = ['Other/New', 'Full Moon']
print(highvol_moon_stats)

print("\nDuring LOW VOLATILITY:")
lowvol_moon_stats = low_vol_data.groupby('is_full_moon')['log_return'].agg(['mean', 'std', 'count'])
lowvol_moon_stats.index = ['Other/New', 'Full Moon']
print(lowvol_moon_stats)

# ============================================================================
# WAXING VS WANING ANALYSIS
# ============================================================================
print("\n" + "="*80)
print("4. WAXING VS WANING MOON ANALYSIS")
print("="*80)

waxing_waning_stats = merged_df.groupby('is_waxing')['log_return'].agg([
    ('count', 'count'),
    ('mean', 'mean'),
    ('std', 'std')
])
waxing_waning_stats.index = ['Waning', 'Waxing']
print("\nWaxing vs Waning Moon Returns:")
print(waxing_waning_stats)

t_stat, p_val = stats.ttest_ind(
    merged_df[merged_df['is_waxing'] == 1]['log_return'],
    merged_df[merged_df['is_waxing'] == 0]['log_return']
)
print(f"\nT-test (Waxing vs Waning): t={t_stat:.4f}, p={p_val:.4f}")

# ============================================================================
# ENHANCED NEURAL NETWORK MODELS
# ============================================================================
if TF_AVAILABLE:
    print("\n" + "="*80)
    print("5. ENHANCED NEURAL NETWORK MODELS")
    print("="*80)
    
    # Prepare data with enhanced features
    window_size = 20
    X_returns = []
    X_moon_basic = []
    X_moon_enhanced = []
    y_sign = []
    dates = []
    
    for i in range(window_size, len(merged_df) - 1):
        # Past returns
        returns_window = merged_df['log_return'].iloc[i-window_size:i].values
        X_returns.append(returns_window)
        
        # Basic moon feature
        moon_phase = merged_df['moon_phase'].iloc[i]
        X_moon_basic.append([moon_phase])
        
        # Enhanced moon features
        moon_enhanced = [
            merged_df['moon_sin'].iloc[i],
            merged_df['moon_cos'].iloc[i],
            merged_df['is_new_moon'].iloc[i],
            merged_df['is_full_moon'].iloc[i],
            merged_df['is_waxing'].iloc[i],
            merged_df['new_moon_x_uptrend'].iloc[i],
            merged_df['full_moon_x_uptrend'].iloc[i],
            merged_df['new_moon_x_high_vol'].iloc[i],
            merged_df['full_moon_x_high_vol'].iloc[i]
        ]
        X_moon_enhanced.append(moon_enhanced)
        
        # Target
        next_return = merged_df['log_return'].iloc[i+1]
        y_sign.append(1 if next_return > 0 else 0)
        dates.append(merged_df['Date'].iloc[i])
    
    X_returns = np.array(X_returns)
    X_moon_basic = np.array(X_moon_basic)
    X_moon_enhanced = np.array(X_moon_enhanced)
    y_sign = np.array(y_sign)
    
    # Train/test split
    dates_array = np.array(dates)
    split_date = pd.Timestamp('2019-01-01')
    train_mask = dates_array < split_date
    test_mask = dates_array >= split_date
    
    X_returns_train, X_returns_test = X_returns[train_mask], X_returns[test_mask]
    X_moon_basic_train, X_moon_basic_test = X_moon_basic[train_mask], X_moon_basic[test_mask]
    X_moon_enhanced_train, X_moon_enhanced_test = X_moon_enhanced[train_mask], X_moon_enhanced[test_mask]
    y_sign_train, y_sign_test = y_sign[train_mask], y_sign[test_mask]
    
    print(f"\n   Training: {len(X_returns_train)} samples")
    print(f"   Testing: {len(X_returns_test)} samples")
    
    # Model A: Baseline (returns only)
    print("\n   Training Model A (baseline)...")
    model_a = keras.Sequential([
        layers.Input(shape=(20,)),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(16, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    model_a.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model_a.fit(X_returns_train, y_sign_train, epochs=50, batch_size=32, 
                validation_split=0.2, verbose=0,
                callbacks=[keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)])
    
    # Model B: Basic moon phase
    print("   Training Model B (basic moon)...")
    X_train_basic = np.concatenate([X_returns_train, X_moon_basic_train], axis=1)
    X_test_basic = np.concatenate([X_returns_test, X_moon_basic_test], axis=1)
    
    model_b = keras.Sequential([
        layers.Input(shape=(21,)),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(16, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    model_b.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model_b.fit(X_train_basic, y_sign_train, epochs=50, batch_size=32,
                validation_split=0.2, verbose=0,
                callbacks=[keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)])
    
    # Model C: Enhanced moon features
    print("   Training Model C (enhanced moon)...")
    X_train_enhanced = np.concatenate([X_returns_train, X_moon_enhanced_train], axis=1)
    X_test_enhanced = np.concatenate([X_returns_test, X_moon_enhanced_test], axis=1)
    
    model_c = keras.Sequential([
        layers.Input(shape=(29,)),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(16, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    model_c.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model_c.fit(X_train_enhanced, y_sign_train, epochs=50, batch_size=32,
                validation_split=0.2, verbose=0,
                callbacks=[keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)])
    
    # Evaluate all models
    print("\n" + "="*80)
    print("6. MODEL COMPARISON - ENHANCED FEATURES")
    print("="*80)
    
    y_pred_a_prob = model_a.predict(X_returns_test, verbose=0).flatten()
    y_pred_a = (y_pred_a_prob > 0.5).astype(int)
    
    y_pred_b_prob = model_b.predict(X_test_basic, verbose=0).flatten()
    y_pred_b = (y_pred_b_prob > 0.5).astype(int)
    
    y_pred_c_prob = model_c.predict(X_test_enhanced, verbose=0).flatten()
    y_pred_c = (y_pred_c_prob > 0.5).astype(int)
    
    results = pd.DataFrame({
        'Model A (Baseline)': {
            'Accuracy': accuracy_score(y_sign_test, y_pred_a),
            'ROC-AUC': roc_auc_score(y_sign_test, y_pred_a_prob)
        },
        'Model B (Basic Moon)': {
            'Accuracy': accuracy_score(y_sign_test, y_pred_b),
            'ROC-AUC': roc_auc_score(y_sign_test, y_pred_b_prob)
        },
        'Model C (Enhanced Moon)': {
            'Accuracy': accuracy_score(y_sign_test, y_pred_c),
            'ROC-AUC': roc_auc_score(y_sign_test, y_pred_c_prob)
        }
    })
    
    print("\nModel Performance:")
    print(results)
    
    print("\nImprovements over Baseline:")
    print(f"  Basic Moon:    Accuracy {(results.loc['Accuracy', 'Model B (Basic Moon)'] - results.loc['Accuracy', 'Model A (Baseline)'])*100:+.2f}%")
    print(f"  Enhanced Moon: Accuracy {(results.loc['Accuracy', 'Model C (Enhanced Moon)'] - results.loc['Accuracy', 'Model A (Baseline)'])*100:+.2f}%")
    print(f"  Basic Moon:    ROC-AUC {(results.loc['ROC-AUC', 'Model B (Basic Moon)'] - results.loc['ROC-AUC', 'Model A (Baseline)'])*100:+.2f}%")
    print(f"  Enhanced Moon: ROC-AUC {(results.loc['ROC-AUC', 'Model C (Enhanced Moon)'] - results.loc['ROC-AUC', 'Model A (Baseline)'])*100:+.2f}%")
    
    # Save results
    results.to_csv('enhanced_model_comparison.csv')

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)
print("\nFiles generated:")
print("  - enhanced_model_comparison.csv")
print("\n✓ Enhanced analysis complete!")
