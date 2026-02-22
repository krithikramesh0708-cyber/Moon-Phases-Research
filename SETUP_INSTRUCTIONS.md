# How to Run the Moon Phase Analysis

## Issue: Xcode Command Line Tools Required

Your Mac needs Xcode command line tools installed to run Python. Here are your options:

## Option 1: Install Xcode Command Line Tools (Recommended for Local)

1. Open Terminal
2. Run this command:
   ```bash
   xcode-select --install
   ```
3. Click "Install" in the popup dialog
4. Wait for installation to complete (5-10 minutes)
5. Then run the analysis:
   ```bash
   cd "/Users/krithikramesh/Antigravity/AP Research - Moon Phases"
   python3 run_analysis.py
   ```

## Option 2: Use Google Colab (Easiest - No Installation)

1. Go to https://colab.research.google.com/
2. Click "File" → "Upload notebook"
3. Upload `analysis_notebook.ipynb`
4. Upload your two CSV files:
   - Click the folder icon on the left
   - Upload `SPY_Data - Masterlist.csv`
   - Upload `Luminosity_Data - Masterlist.csv`
5. Click "Runtime" → "Run all"

The analysis will run in the cloud with all dependencies pre-installed!

## Option 3: Use Jupyter Notebook (After Installing Xcode)

After installing Xcode command line tools:

```bash
cd "/Users/krithikramesh/Antigravity/AP Research - Moon Phases"
pip3 install --user -r requirements.txt
jupyter notebook analysis_notebook.ipynb
```

Then click "Cell" → "Run All"

## What the Analysis Will Generate

When you run it, you'll get:

**Visualizations (PNG files):**
- `returns_histogram_by_moon_phase.png`
- `returns_boxplot_by_moon_phase.png`
- `returns_timeseries_by_moon_phase.png`
- `returns_and_moon_illumination_timeseries.png`
- `prediction_confidence_distributions.png`
- `calibration_curves_return_sign.png`
- `confusion_matrices_return_sign.png`

**Data Files (CSV):**
- `summary_statistics_by_moon_phase.csv`
- `model_comparison_return_sign.csv`
- `model_comparison_volatility.csv`

**Console Output:**
- Statistical test results
- Model performance metrics
- Summary of findings

## Recommendation

**Use Google Colab** - it's the fastest way to run this without any installation hassles. Everything is pre-configured in the cloud.
