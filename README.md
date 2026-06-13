# Network Intrusion Detection System

This project implements a machine learning pipeline for network intrusion detection using the NSL-KDD dataset. It includes data preprocessing, feature selection, model training and evaluation, and a simple desktop interface for prediction.

## Project Structure

- `preprocess.py`: Cleans and encodes raw network traffic data.
- `feature_selection.py`: Selects the most relevant features for classification.
- `train_evaluate.py`: Trains the model and evaluates performance.
- `eda.py`: Performs exploratory analysis on the dataset.
- `gui_app.py`: Provides a local interface for running predictions.

## How to Run

1. Install required Python dependencies in your environment.
2. Run preprocessing and feature selection scripts.
3. Train the model using `train_evaluate.py`.
4. Launch the interface with `gui_app.py`.

## Dataset

The project is based on NSL-KDD train and test files available in this repository as source data.

## Notes

Generated model artifacts and large processed files are excluded from version control to keep the repository focused on source code.