# Amazon ML Challenge — Product Price Prediction

A machine learning pipeline for predicting product prices from catalog text and image features, built for the Amazon ML Challenge.

## Overview

This project implements a **Product Price Prediction** system using:
- **TF-IDF** text features from product catalog descriptions
- **One-Hot Encoded** categorical features (brand, unit)
- **Numerical** features (value, bullet count, text length)
- **Random Forest Regressor** for price prediction

## Project Structure

```
AmazonML/
├── main.py          # Training pipeline & prediction logic
├── utils.py         # Helper functions (text parsing, image utils)
├── dataset/
│   ├── train.csv    # Training data
│   ├── test.csv     # Test data
│   └── images/      # Product images (not tracked in git)
├── .gitignore
└── README.md
```

## How It Works

1. **Text Parsing**: Extracts structured fields (item name, brand, value, unit, bullet count) from semi-structured `catalog_content` using regex
2. **Feature Engineering**: Combines TF-IDF text vectors, one-hot encoded categories, and scaled numeric features via `ColumnTransformer`
3. **Model Training**: Fits a `RandomForestRegressor` (300 trees) on the combined feature matrix
4. **Prediction**: Generates price predictions for the test set

## Usage

### Install Dependencies

```bash
pip install pandas numpy scikit-learn joblib tqdm
```

### Run Training & Prediction

```bash
python main.py
```

This will:
- Parse and enrich training/test data
- Train the model and print validation MAE
- Save the model to `dataset/price_model.joblib`
- Generate predictions in `dataset/test_out.csv`

## Tech Stack

- Python 3.x
- scikit-learn (Pipeline, RandomForest, TF-IDF)
- pandas / numpy
- Optional: Keras + ResNet50 for image feature extraction
