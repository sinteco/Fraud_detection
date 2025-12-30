# Fraud Detection System

## Overview
This project aims to build a robust fraud detection system for **Adey Innovations Inc.**, focusing on identifying fraudulent activities in both e-commerce and bank credit transactions. The system leverages advanced machine learning techniques to process transaction data, engineer relevant features, and deploy models that effectively distinguish between legitimate and fraudulent behavior.

A key objective is to balance security and user experience by minimizing false positives (legitimate transactions flagged as fraud) and false negatives (fraudulent transactions slipping through). The project also emphasizes model explainability using SHAP to provide insights into risk factors.

## Project Structure
The project is organized into the following logical directories:
- **`data/`**: Stores raw and processed datasets. (Note: Data files are typically git-ignored).
- **`src/`**: Contains the core source code for the project.
    - `data_preprocessing.py`: Modules for cleaning and transforming raw data.
    - `feature_engineering.py`: Functions for creating new features for modeling.
    - `model_building.py`: Code for training machine learning models.
    - `model_evaluation.py`: Tools for evaluating model performance and metrics.
- **`notebooks/`**: Jupyter notebooks for exploratory data analysis (EDA), prototyping features, and experimenting with models.
    - `eda-fraud-data.ipynb`: Initial exploration of the dataset.
    - `modeling.ipynb`: Model training and hyperparameter tuning experiments.
    - `shap-explainability.ipynb`: Analysis of model predictions using SHAP values.
- **`models/`**: Scripts with trained model artifacts (e.g., `.pkl`, `.joblib`).
- **`scripts/`**: Executable scripts for running pipeline steps.
    - `run_modeling.py`: Main script to execute the model training pipeline.
    - `run_shap_analysis.py`: Script to generate explainability reports.
    - `verify_pipeline.py`: Utility to verify the integrity of the data processing pipeline.
- **`tests/`**: Unit tests for the codebase.

## Setup Instructions

### Prerequisites
- Python 3.8+
- pip (Python package installer)

### Installation
1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd fraud-detection
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Running the Modeling Pipeline
To train the fraud detection model, run the modeling script:
```bash
python scripts/run_modeling.py
```

### Explaining Model Predictions
To generate SHAP values and explainability plots:
```bash
python scripts/run_shap_analysis.py
```

### Running Notebooks
You can explore the data and models interactively using Jupyter:
```bash
jupyter notebook
```
Navigate to the `notebooks/` directory to open the available notebooks.

## Testing
To run the test suite and ensure everything is working correctly:
```bash
pytest
```

## Contributing
Please follow the standard coding guidelines and ensure all new code is covered by unit tests. Run `flake8` and `black` to check for code style issues before committing.
