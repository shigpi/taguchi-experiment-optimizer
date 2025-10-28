# Taguchi Experiment Optimizer

An **interactive Streamlit application** for designing and optimizing multi-variable experiments using **Taguchi orthogonal arrays**. Perfect for hyperparameter tuning, process optimization, and scientific experiments.

## Features

- **Interactive Experiment Design**: Define variables and their ranges with ease
- **Taguchi Orthogonal Arrays**: Supports L8, L9, and L27 arrays for efficient experiment planning
- **Result Input & Analysis**: Manually enter results and get optimal variable settings
- **Sensitivity Analysis**: Identify which variables have the biggest impact on results
- **Iterative Optimization**: Get suggested next experiments to refine the optimum
- **Export History**: Download all experiment rounds as a CSV report
- **Flexible Optimization Direction**: Works for both "higher is better" (e.g., accuracy) and "lower is better" (e.g., loss)

## Supported Taguchi Arrays

- **L8**: 2–7 factors, 2 levels each (8 experiments)
- **L9**: 2–4 factors, 3 levels each (9 experiments)  
- **L27**: 5–13 factors, 3 levels each (27 experiments)

## Quick Start

### Prerequisites

- Python 3.9+
- [uv](https://github.com/astral-sh/uv) (recommended) or pip

### Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd taguchi-experiment-optimizer

# Install dependencies with uv
uv sync

# Run the app
uv run streamlit run frontend/app.py

# Or with pip:
pip install -r requirements.txt  # if you generate one from pyproject.toml
streamlit run frontend/app.py

# Usage
- Define Variables: Specify the number of variables and their ranges
- Generate Experiments: Create an orthogonal experiment plan
- Run Experiments: Execute your experiments externally (Kaggle, local, etc.)
- Input Results: Enter results directly in the app
- Analyze: Get optimal settings and sensitivity analysis
- Refine: Use suggested experiments for iterative optimization
- Export: Download full experiment history as CSV
# Example Use Cases
- Machine Learning: Hyperparameter tuning for models
- Manufacturing: Process optimization for yield/quality
- Chemistry: Reaction condition optimization
- A/B Testing: Parameter optimization for conversion rates
# Project Structure:
taguchi-experiment-optimizer/
├── frontend/
│   └── app.py              # Main Streamlit application
├── pyproject.toml          # Project dependencies
└── README.md

# How It Works
- Design: Uses Taguchi orthogonal arrays to minimize the number of experiments while maintaining statistical validity
- Analyze: Calculates mean performance for each factor level to identify optimal settings
- Optimize: Suggests next experiments around the identified optimum for refinement
- Export: Saves complete experiment history for reporting and analysis