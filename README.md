# Moon Phase Analysis & Stock Market Behavior

This project explores the statistically significant relationships between lunar cycles (illumination, phase, age) and market behavior (returns, volatility, skewness) using rigorous statistical testing and machine learning models.

## Overview

The research aim is to validate the existence of a "Lunar Effect" on financial markets (specifically the SPY ETF) with a p-value below 0.05.

### Key Features
- **Statistical Significance Testing**: Monte Carlo simulations and comparative studies.
- **Brute-Force Discovery**: Scanning across multiple lunar variables and timeframes.
- **Machine Learning**: Calibration of predictive models based on lunar signals.
- **Visualizations**: Distribution histograms, boxplots, and time-series analysis.

## Setup & Usage

### Prerequisites
- Python 3.x
- Required libraries listed in `requirements.txt`

### Installation
1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd Moon-Phases-Research
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running the Analysis
To run the main analysis script:
```bash
python run_analysis.py
```

For interactive exploration, use the Jupyter notebooks provided:
- `analysis_notebook.ipynb`: Core research and findings.
- `brute_force_discovery.py`: Background scans for significance.

## Project Structure
- `data/`: Contains CSV files for SPY pricing and Luminosity data.
- `enhanced_analysis.py`: Main research engine.
- `requirements.txt`: Python dependency list.
- `SETUP_INSTRUCTIONS.md`: Detailed environment setup guide.

## Research Findings
When you run the analysis, it generates several visualizations and summary statistics:
- Returns distribution by moon phase.
- Volatility optimization charts.
- Correlation matrices between illumination and pricing.
