# =========================================================
# main.py — Product Price Prediction Pipeline
# =========================================================

import os
import pandas as pd
import numpy as np
import random
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error
from joblib import dump

# Local imports
from utils import enrich_with_parsed_fields


# =========================================================
# CONFIG
# =========================================================

DATASET_FOLDER = 'dataset/'
IMAGE_FOLDER = os.path.join(DATASET_FOLDER, 'images')
MODEL_SAVE_PATH = os.path.join(DATASET_FOLDER, 'price_model.joblib')


# =========================================================
# PRICE PREDICTOR FUNCTION
# =========================================================

def predictor(sample_id, catalog_content, image_link, pipeline):
    """
    Predict price using the trained sklearn pipeline (text+structured).
    """
    df = pd.DataFrame([{
        'sample_id': sample_id,
        'catalog_content': catalog_content,
        'image_link': image_link,
    }])
    df = enrich_with_parsed_fields(df)
    price = pipeline.predict(df)[0]
    return round(float(price), 2)


# =========================================================
# TRAINING PIPELINE
# =========================================================

if __name__ == "__main__":
    print("Starting training pipeline...")

    # Load training data
    train_path = os.path.join(DATASET_FOLDER, 'train.csv')
    test_path = os.path.join(DATASET_FOLDER, 'test.csv')

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    print(f"Train samples: {len(train_df)} | Test samples: {len(test_df)}")

    # -----------------------------------------------------
    # STEP 1: Parse structured fields (no image downloads)
    # -----------------------------------------------------
    print("Parsing structured fields from catalog text...")
    train_df = enrich_with_parsed_fields(train_df)
    test_df = enrich_with_parsed_fields(test_df)

    # -----------------------------------------------------
    # STEP 2: Build ColumnTransformer + Pipeline
    # -----------------------------------------------------
    print("Building feature pipeline...")
    text_features = 'catalog_content'
    categorical_features = ['brand', 'unit']
    numeric_features = ['value', 'bullet_count', 'text_len']

    preprocessor = ColumnTransformer(
        transformers=[
            (
                'text',
                Pipeline([
                    ('imputer', SimpleImputer(strategy='constant', fill_value='')),
                    ('flatten', FunctionTransformer(lambda x: x.ravel(), accept_sparse=False)),
                    ('tfidf', TfidfVectorizer(max_features=2000, ngram_range=(1, 2)))
                ]),
                [text_features],
            ),
            (
                'cat',
                Pipeline([
                    ('imputer', SimpleImputer(strategy='constant', fill_value='unknown')),
                    ('ohe', OneHotEncoder(handle_unknown='ignore', min_frequency=10))
                ]),
                categorical_features,
            ),
            (
                'num',
                Pipeline([
                    ('imputer', SimpleImputer(strategy='median')),
                    ('scaler', StandardScaler())
                ]),
                numeric_features,
            ),
        ],
        remainder='drop'
    )

    pipeline = Pipeline(steps=[
        ('features', preprocessor),
        ('model', RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)),
    ])

    y_train = train_df['price'].values

    # -----------------------------------------------------
    # STEP 5: Train model
    # -----------------------------------------------------
    print("Training model...")
    pipeline.fit(train_df, y_train)

    # -----------------------------------------------------
    # STEP 6: Validate (optional)
    # -----------------------------------------------------
    X_tr, X_val, y_tr, y_val = train_test_split(train_df, y_train, test_size=0.2, random_state=42)
    pipeline.fit(X_tr, y_tr)
    preds_val = pipeline.predict(X_val)
    print(f"Validation MAE: {mean_absolute_error(y_val, preds_val):.2f}")

    # -----------------------------------------------------
    # STEP 7: Save model + vectorizer
    # -----------------------------------------------------
    print("Saving pipeline...")
    dump(pipeline, MODEL_SAVE_PATH)

    # -----------------------------------------------------
    # STEP 8: Generate Predictions for Test Set
    # -----------------------------------------------------
    print("Generating test predictions...")
    test_predictions = []

    for _, row in test_df.iterrows():
        pred = predictor(
            row['sample_id'],
            row['catalog_content'],
            row['image_link'],
            pipeline,
        )
        test_predictions.append(pred)

    test_df['price'] = test_predictions

    # Save results
    output_file = os.path.join(DATASET_FOLDER, 'test_out.csv')
    test_df[['sample_id', 'price']].to_csv(output_file, index=False)

    print(f"\nPredictions saved to {output_file}")
    print(test_df[['sample_id', 'price']].head())
