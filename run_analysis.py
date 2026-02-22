#!/usr/bin/env python3
"""
Moon Phase and Market Behavior Analysis
Diagnostic analysis to detect non-random associations between moon phases and S&P 500 behavior
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.calibration import calibration_curve
import warnings
warnings.filterwarnings('ignore')

# Try to import tensorflow, but continue if not available
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    TF_AVAILABLE = True
    # Set random seeds for reproducibility
    tf.random.set_seed(42)
except ImportError:
    print("WARNING: TensorFlow not available. Neural network analysis will be skipped.")
    TF_AVAILABLE = False

# Set random seed
np.random.seed(42)

# Set plotting style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

print("="*80)
print("MOON PHASE AND MARKET BEHAVIOR ANALYSIS")
print("="*80)
print("\n1. Loading and preparing data...")

# Load SPY data
spy_df = pd.read_csv('SPY_Data - Masterlist.csv')
print(f"   SPY data loaded: {spy_df.shape}")

# Load moon phase data
moon_df = pd.read_csv('Luminosity_Data - Masterlist.csv')
print(f"   Moon data loaded: {moon_df.shape}")

# Parse dates
spy_df['Date'] = pd.to_datetime(spy_df['Date'])
moon_df['Date'] = pd.to_datetime(moon_df['Date'], format='%d %b %Y')

# Sort by date
spy_df = spy_df.sort_values('Date').reset_index(drop=True)
moon_df = moon_df.sort_values('Date').reset_index(drop=True)

# Merge datasets
merged_df = pd.merge(spy_df, moon_df, on='Date', how='inner')

# Filter for 2015-2020
merged_df = merged_df[(merged_df['Date'] >= '2015-01-01') & (merged_df['Date'] <= '2020-12-31')]
print(f"   Filtered to 2015-2020: {merged_df.shape}")

# Calculate features
merged_df['log_return'] = np.log(merged_df['Close'] / merged_df['Close'].shift(1))
merged_df['volatility_10d'] = merged_df['log_return'].rolling(window=10).std()
merged_df['volatility_20d'] = merged_df['log_return'].rolling(window=20).std()
merged_df['moon_phase'] = merged_df['Illumination_%'] / 100.0

def categorize_moon_phase(illumination):
    if illumination < 15:
        return 'New Moon'
    elif illumination > 85:
        return 'Full Moon'
    else:
        return 'Other'

merged_df['moon_category'] = merged_df['Illumination_%'].apply(categorize_moon_phase)
merged_df = merged_df.dropna().reset_index(drop=True)

print(f"   Final dataset: {merged_df.shape}")
print(f"\n   Moon phase distribution:")
print(merged_df['moon_category'].value_counts())

# ============================================================================
# DISTRIBUTIONAL ANALYSIS
# ============================================================================
print("\n" + "="*80)
print("2. DISTRIBUTIONAL ANALYSIS")
print("="*80)

summary_stats = merged_df.groupby('moon_category')['log_return'].agg([
    ('count', 'count'),
    ('mean', 'mean'),
    ('median', 'median'),
    ('std', 'std'),
    ('skewness', lambda x: stats.skew(x)),
    ('5th_percentile', lambda x: np.percentile(x, 5)),
    ('95th_percentile', lambda x: np.percentile(x, 95))
])

print("\nSummary Statistics by Moon Phase:")
print(summary_stats)

# Statistical tests
new_moon_returns = merged_df[merged_df['moon_category'] == 'New Moon']['log_return']
full_moon_returns = merged_df[merged_df['moon_category'] == 'Full Moon']['log_return']
other_returns = merged_df[merged_df['moon_category'] == 'Other']['log_return']

t_stat_nf, p_val_nf = stats.ttest_ind(new_moon_returns, full_moon_returns)
t_stat_no, p_val_no = stats.ttest_ind(new_moon_returns, other_returns)
t_stat_fo, p_val_fo = stats.ttest_ind(full_moon_returns, other_returns)

print(f"\nT-tests:")
print(f"  New Moon vs Full Moon: t={t_stat_nf:.4f}, p={p_val_nf:.4f}")
print(f"  New Moon vs Other: t={t_stat_no:.4f}, p={p_val_no:.4f}")
print(f"  Full Moon vs Other: t={t_stat_fo:.4f}, p={p_val_fo:.4f}")

ks_stat_nf, ks_p_nf = stats.ks_2samp(new_moon_returns, full_moon_returns)
ks_stat_no, ks_p_no = stats.ks_2samp(new_moon_returns, other_returns)
ks_stat_fo, ks_p_fo = stats.ks_2samp(full_moon_returns, other_returns)

print(f"\nKolmogorov-Smirnov tests:")
print(f"  New Moon vs Full Moon: KS={ks_stat_nf:.4f}, p={ks_p_nf:.4f}")
print(f"  New Moon vs Other: KS={ks_stat_no:.4f}, p={ks_p_no:.4f}")
print(f"  Full Moon vs Other: KS={ks_stat_fo:.4f}, p={ks_p_fo:.4f}")

# Create visualizations
print("\n   Generating visualizations...")

# Histogram
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for i, category in enumerate(['New Moon', 'Full Moon', 'Other']):
    data = merged_df[merged_df['moon_category'] == category]['log_return']
    axes[i].hist(data, bins=50, alpha=0.7, edgecolor='black')
    axes[i].axvline(data.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {data.mean():.6f}')
    axes[i].set_title(f'{category} Returns Distribution')
    axes[i].set_xlabel('Log Return')
    axes[i].set_ylabel('Frequency')
    axes[i].legend()
    axes[i].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('returns_histogram_by_moon_phase.png', dpi=300, bbox_inches='tight')
plt.close()

# Box plot
plt.figure(figsize=(10, 6))
sns.boxplot(data=merged_df, x='moon_category', y='log_return', 
            order=['New Moon', 'Full Moon', 'Other'])
plt.title('Return Distribution by Moon Phase Category', fontsize=14, fontweight='bold')
plt.xlabel('Moon Phase Category', fontsize=12)
plt.ylabel('Log Return', fontsize=12)
plt.grid(True, alpha=0.3, axis='y')
plt.savefig('returns_boxplot_by_moon_phase.png', dpi=300, bbox_inches='tight')
plt.close()

# Time series
plt.figure(figsize=(16, 6))
colors = {'New Moon': 'darkblue', 'Full Moon': 'gold', 'Other': 'gray'}
for category in ['New Moon', 'Full Moon', 'Other']:
    subset = merged_df[merged_df['moon_category'] == category]
    plt.scatter(subset['Date'], subset['log_return'], 
               c=colors[category], label=category, alpha=0.6, s=10)
plt.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
plt.title('Daily Returns Over Time by Moon Phase Category', fontsize=14, fontweight='bold')
plt.xlabel('Date', fontsize=12)
plt.ylabel('Log Return', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('returns_timeseries_by_moon_phase.png', dpi=300, bbox_inches='tight')
plt.close()

# Dual-axis time series
fig, ax1 = plt.subplots(figsize=(16, 6))
ax1.plot(merged_df['Date'], merged_df['log_return'], color='blue', alpha=0.6, linewidth=0.8, label='Log Return')
ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
ax1.set_xlabel('Date', fontsize=12)
ax1.set_ylabel('Log Return', color='blue', fontsize=12)
ax1.tick_params(axis='y', labelcolor='blue')
ax1.grid(True, alpha=0.3)

ax2 = ax1.twinx()
ax2.plot(merged_df['Date'], merged_df['Illumination_%'], color='orange', alpha=0.7, linewidth=1.2, label='Moon Illumination %')
ax2.set_ylabel('Moon Illumination %', color='orange', fontsize=12)
ax2.tick_params(axis='y', labelcolor='orange')
ax2.set_ylim(0, 100)

plt.title('Market Returns and Moon Illumination Over Time', fontsize=14, fontweight='bold')
fig.legend(loc='upper left', bbox_to_anchor=(0.1, 0.9))
plt.savefig('returns_and_moon_illumination_timeseries.png', dpi=300, bbox_inches='tight')
plt.close()

print("   ✓ Visualizations saved")

# ============================================================================
# CONDITIONAL BEHAVIOR ANALYSIS
# ============================================================================
print("\n" + "="*80)
print("3. CONDITIONAL BEHAVIOR ANALYSIS")
print("="*80)

merged_df['down_day'] = (merged_df['log_return'] < 0).astype(int)
merged_df['consecutive_down_2'] = (
    (merged_df['down_day'] == 1) & 
    (merged_df['down_day'].shift(1) == 1)
)
merged_df['next_day_return'] = merged_df['log_return'].shift(-1)

condition_2down = merged_df[merged_df['consecutive_down_2'] == True].copy()

if len(condition_2down) > 0:
    stats_2down = condition_2down.groupby('moon_category')['next_day_return'].agg([
        ('count', 'count'),
        ('mean', 'mean'),
        ('median', 'median'),
        ('std', 'std')
    ])
    print("\nReturns Following 2 Consecutive Down Days:")
    print(stats_2down)
else:
    print("\nNo instances of 2 consecutive down days found.")

# High return days
return_std = merged_df['log_return'].std()
merged_df['high_return_day'] = (np.abs(merged_df['log_return']) > 1.5 * return_std)
merged_df['next_day_volatility'] = np.abs(merged_df['log_return'].shift(-1))

high_return_days = merged_df[merged_df['high_return_day'] == True].copy()

if len(high_return_days) > 0:
    stats_high_vol = high_return_days.groupby('moon_category')['next_day_volatility'].agg([
        ('count', 'count'),
        ('mean', 'mean'),
        ('median', 'median'),
        ('std', 'std')
    ])
    print("\nVolatility Following High-Return Days:")
    print(stats_high_vol)

# ============================================================================
# NEURAL NETWORK ANALYSIS (if TensorFlow available)
# ============================================================================
if TF_AVAILABLE:
    print("\n" + "="*80)
    print("4. NEURAL NETWORK PATTERN TEST")
    print("="*80)
    
    # Create rolling windows
    window_size = 20
    X_returns = []
    X_moon = []
    y_sign = []
    y_vol = []
    dates = []
    
    for i in range(window_size, len(merged_df) - 1):
        returns_window = merged_df['log_return'].iloc[i-window_size:i].values
        X_returns.append(returns_window)
        X_moon.append(merged_df['moon_phase'].iloc[i])
        next_return = merged_df['log_return'].iloc[i+1]
        y_sign.append(1 if next_return > 0 else 0)
        y_vol.append(np.abs(merged_df['log_return'].iloc[i+1]))
        dates.append(merged_df['Date'].iloc[i])
    
    X_returns = np.array(X_returns)
    X_moon = np.array(X_moon).reshape(-1, 1)
    y_sign = np.array(y_sign)
    vol_median = np.median(y_vol)
    y_vol = np.array([1 if v > vol_median else 0 for v in y_vol])
    
    print(f"\n   Created {len(X_returns)} samples with 20-day windows")
    
    # Train/test split
    dates_array = np.array(dates)
    split_date = pd.Timestamp('2019-01-01')
    train_mask = dates_array < split_date
    test_mask = dates_array >= split_date
    
    X_returns_train, X_returns_test = X_returns[train_mask], X_returns[test_mask]
    X_moon_train, X_moon_test = X_moon[train_mask], X_moon[test_mask]
    y_sign_train, y_sign_test = y_sign[train_mask], y_sign[test_mask]
    
    print(f"   Training set: {len(X_returns_train)} samples")
    print(f"   Test set: {len(X_returns_test)} samples")
    
    # Build models
    def build_mlp_without_moon():
        model = keras.Sequential([
            layers.Input(shape=(20,)),
            layers.Dense(64, activation='relu'),
            layers.Dense(32, activation='relu'),
            layers.Dense(16, activation='relu'),
            layers.Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        return model
    
    def build_mlp_with_moon():
        model = keras.Sequential([
            layers.Input(shape=(21,)),
            layers.Dense(64, activation='relu'),
            layers.Dense(32, activation='relu'),
            layers.Dense(16, activation='relu'),
            layers.Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        return model
    
    print("\n   Training Model A (without moon phase)...")
    model_a = build_mlp_without_moon()
    model_a.fit(X_returns_train, y_sign_train, epochs=50, batch_size=32, 
                validation_split=0.2, verbose=0,
                callbacks=[keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)])
    
    print("   Training Model B (with moon phase)...")
    X_train_with_moon = np.concatenate([X_returns_train, X_moon_train], axis=1)
    X_test_with_moon = np.concatenate([X_returns_test, X_moon_test], axis=1)
    model_b = build_mlp_with_moon()
    model_b.fit(X_train_with_moon, y_sign_train, epochs=50, batch_size=32,
                validation_split=0.2, verbose=0,
                callbacks=[keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)])
    
    # Evaluate
    y_pred_a_prob = model_a.predict(X_returns_test, verbose=0).flatten()
    y_pred_a = (y_pred_a_prob > 0.5).astype(int)
    
    y_pred_b_prob = model_b.predict(X_test_with_moon, verbose=0).flatten()
    y_pred_b = (y_pred_b_prob > 0.5).astype(int)
    
    metrics_a = {
        'Accuracy': accuracy_score(y_sign_test, y_pred_a),
        'Precision': precision_score(y_sign_test, y_pred_a, zero_division=0),
        'Recall': recall_score(y_sign_test, y_pred_a, zero_division=0),
        'F1-Score': f1_score(y_sign_test, y_pred_a, zero_division=0),
        'ROC-AUC': roc_auc_score(y_sign_test, y_pred_a_prob)
    }
    
    metrics_b = {
        'Accuracy': accuracy_score(y_sign_test, y_pred_b),
        'Precision': precision_score(y_sign_test, y_pred_b, zero_division=0),
        'Recall': recall_score(y_sign_test, y_pred_b, zero_division=0),
        'F1-Score': f1_score(y_sign_test, y_pred_b, zero_division=0),
        'ROC-AUC': roc_auc_score(y_sign_test, y_pred_b_prob)
    }
    
    comparison = pd.DataFrame({
        'Model A (No Moon)': metrics_a,
        'Model B (With Moon)': metrics_b,
        'Difference': {k: metrics_b[k] - metrics_a[k] for k in metrics_a.keys()}
    })
    
    print("\n" + "="*80)
    print("5. MODEL COMPARISON - Return Sign Prediction")
    print("="*80)
    print(comparison)
    print(f"\nBaseline (majority class): {max(np.bincount(y_sign_test)) / len(y_sign_test):.4f}")
    
    acc_improvement = metrics_b['Accuracy'] - metrics_a['Accuracy']
    print(f"\nAccuracy improvement from moon phase: {acc_improvement:.4f} ({acc_improvement*100:.2f}%)")

else:
    print("\n   Skipping neural network analysis (TensorFlow not available)")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "="*80)
print("ANALYSIS COMPLETE - KEY FINDINGS")
print("="*80)

print("\n1. Distributional Differences:")
for category in ['New Moon', 'Full Moon', 'Other']:
    mean_ret = summary_stats.loc[category, 'mean']
    print(f"   {category}: Mean return = {mean_ret:.6f}")

print("\n2. Statistical Significance:")
if p_val_nf < 0.05:
    print(f"   ✓ Significant difference between New Moon and Full Moon (p={p_val_nf:.4f})")
else:
    print(f"   ✗ No significant difference between New Moon and Full Moon (p={p_val_nf:.4f})")

if TF_AVAILABLE:
    print("\n3. Neural Network Results:")
    if acc_improvement > 0.01:
        print(f"   ✓ Moon phase adds incremental information (+{acc_improvement*100:.2f}% accuracy)")
    else:
        print(f"   ✗ Moon phase does not add meaningful information (+{acc_improvement*100:.2f}% accuracy)")

print("\n" + "="*80)
print("Files generated:")
print("  - returns_histogram_by_moon_phase.png")
print("  - returns_boxplot_by_moon_phase.png")
print("  - returns_timeseries_by_moon_phase.png")
print("  - returns_and_moon_illumination_timeseries.png")
print("="*80)

# Save summary
summary_stats.to_csv('summary_statistics_by_moon_phase.csv')
if TF_AVAILABLE:
    comparison.to_csv('model_comparison_return_sign.csv')

print("\n✓ Analysis complete!")
