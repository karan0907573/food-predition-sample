#!/usr/bin/env python3
"""
Data preparation script for NutriClass project.
This script runs the feature engineering and data splitting steps.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.feature_selection import SelectKBest, f_classif
import warnings
warnings.filterwarnings('ignore')

def load_and_clean_data():
    """Load and clean the raw dataset."""
    print("Loading raw dataset...")
    
    # Load the dataset
    df = pd.read_csv('data/synthetic_food_dataset_imbalanced.csv')
    print(f"Original dataset shape: {df.shape}")
    
    # Basic cleaning
    print("Cleaning data...")
    
    # Remove rows with missing target
    df = df.dropna(subset=['Food_Name'])
    
    # Handle missing values in features
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    categorical_columns = df.select_dtypes(include=['object']).columns.drop('Food_Name')
    
    # Fill numeric missing values with median
    for col in numeric_columns:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].median(), inplace=True)
    
    # Fill categorical missing values with mode
    for col in categorical_columns:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].mode()[0], inplace=True)
    
    print(f"Cleaned dataset shape: {df.shape}")
    return df

def engineer_features(df):
    """Perform feature engineering."""
    print("Engineering features...")
    
    df_processed = df.copy()
    
    # Encode categorical features
    categorical_features = ['Meal_Type', 'Preparation_Method']
    
    # One-hot encode categorical features
    for feature in categorical_features:
        if feature in df_processed.columns:
            # Get dummies and add to dataframe
            dummies = pd.get_dummies(df_processed[feature], prefix=feature)
            df_processed = pd.concat([df_processed, dummies], axis=1)
            df_processed.drop(feature, axis=1, inplace=True)
    
    # Convert boolean features to numeric
    boolean_features = ['Is_Vegan', 'Is_Gluten_Free']
    for feature in boolean_features:
        if feature in df_processed.columns:
            df_processed[feature] = df_processed[feature].astype(int)
    
    # Scale numerical features
    numerical_features = ['Calories', 'Protein', 'Fat', 'Carbs', 'Sugar', 'Fiber', 
                         'Sodium', 'Cholesterol', 'Glycemic_Index', 'Water_Content', 'Serving_Size']
    
    scaler = StandardScaler()
    for feature in numerical_features:
        if feature in df_processed.columns:
            df_processed[feature] = scaler.fit_transform(df_processed[[feature]])
    
    print(f"Feature engineered dataset shape: {df_processed.shape}")
    
    # Save processed dataset
    output_dir = Path('data')
    output_dir.mkdir(exist_ok=True)
    
    processed_path = output_dir / 'processed_features_dataset.csv'
    df_processed.to_csv(processed_path, index=False)
    print(f"Processed dataset saved to: {processed_path}")
    
    # Save metadata
    metadata = {
        'categorical_features': categorical_features,
        'boolean_features': boolean_features,
        'numerical_features': numerical_features,
        'processing_steps': ['one_hot_encoding', 'boolean_conversion', 'standardization'],
        'selected_features': [col for col in df_processed.columns if col != 'Food_Name']
    }
    
    metadata_path = output_dir / 'feature_engineering_metadata.pkl'
    with open(metadata_path, 'wb') as f:
        pickle.dump(metadata, f)
    print(f"Metadata saved to: {metadata_path}")
    
    return df_processed, metadata

def split_data(df):
    """Split data into train/validation/test sets."""
    print("Splitting data...")
    
    # Separate features and target
    X = df.drop('Food_Name', axis=1)
    y = df['Food_Name']
    
    # Encode target
    target_encoder = LabelEncoder()
    y_encoded = target_encoder.fit_transform(y)
    
    print(f"Classes: {list(target_encoder.classes_)}")
    
    # First split: separate test set (20%)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    # Second split: separate validation from training (20% of remaining = 16% of total)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.2, random_state=42, stratify=y_temp
    )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Validation set: {X_val.shape[0]} samples") 
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Save datasets
    output_dir = Path('data')
    
    # Save feature matrices
    X_train.to_csv(output_dir / 'train_features.csv', index=False)
    X_val.to_csv(output_dir / 'val_features.csv', index=False)
    X_test.to_csv(output_dir / 'test_features.csv', index=False)
    
    # Save target vectors
    pd.Series(y_train, name='target').to_csv(output_dir / 'train_targets.csv', index=False)
    pd.Series(y_val, name='target').to_csv(output_dir / 'val_targets.csv', index=False)
    pd.Series(y_test, name='target').to_csv(output_dir / 'test_targets.csv', index=False)
    
    # Save complete datasets as pickle
    datasets = {
        'X_train': X_train, 'X_val': X_val, 'X_test': X_test,
        'y_train': y_train, 'y_val': y_val, 'y_test': y_test,
        'feature_names': X_train.columns.tolist(),
        'n_features': X_train.shape[1],
        'n_classes': len(target_encoder.classes_),
        'train_samples': len(X_train),
        'val_samples': len(X_val),
        'test_samples': len(X_test)
    }
    
    with open(output_dir / 'prepared_datasets.pkl', 'wb') as f:
        pickle.dump(datasets, f)
    
    # Save metadata
    metadata = {
        'target_encoder': target_encoder,
        'split_info': {
            'train_size': len(X_train),
            'val_size': len(X_val),
            'test_size': len(X_test),
            'random_state': 42,
            'stratified': True
        },
        'dataset_info': {
            'n_features': X_train.shape[1],
            'n_classes': len(target_encoder.classes_),
            'feature_names': X_train.columns.tolist()
        }
    }
    
    with open(output_dir / 'data_preparation_metadata.pkl', 'wb') as f:
        pickle.dump(metadata, f)
    
    print("Data splitting completed and saved!")
    return datasets, metadata

def main():
    """Main data preparation pipeline."""
    print("=" * 60)
    print("NUTRICLASS DATA PREPARATION PIPELINE")
    print("=" * 60)
    
    # Step 1: Load and clean data
    df_clean = load_and_clean_data()
    
    # Step 2: Feature engineering
    df_processed, fe_metadata = engineer_features(df_clean)
    
    # Step 3: Data splitting
    datasets, split_metadata = split_data(df_processed)
    
    print("\n" + "=" * 60)
    print("DATA PREPARATION COMPLETE!")
    print("=" * 60)
    print(f"✓ Processed dataset ready for model training")
    print(f"✓ {datasets['n_features']} features, {datasets['n_classes']} classes")
    print(f"✓ Train: {datasets['train_samples']}, Val: {datasets['val_samples']}, Test: {datasets['test_samples']}")
    print(f"✓ All files saved to 'data/' directory")

if __name__ == "__main__":
    main()