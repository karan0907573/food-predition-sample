"""
User Input Scaler for NutriClass Food Classification

This module provides functions to scale user input values (like 250 calories, 15g fat)
to the same scale used during model training, so predictions work correctly.
"""

import pickle
import pandas as pd
import numpy as np
from pathlib import Path

def load_scaler_and_metadata():
    """
    Load the scaler and metadata used during training.
    
    Returns:
        tuple: (scaler, feature_names, class_names)
    """
    # Load feature engineering metadata (contains the scaler)
    fe_metadata_path = Path('data/feature_engineering_metadata.pkl')
    data_metadata_path = Path('data/data_preparation_metadata.pkl')
    
    with open(fe_metadata_path, 'rb') as f:
        fe_metadata = pickle.load(f)
    
    with open(data_metadata_path, 'rb') as f:
        data_metadata = pickle.load(f)
    
    scaler = fe_metadata['scaler']
    feature_names = fe_metadata['selected_features']
    class_names = data_metadata['target_encoder'].classes_
    
    return scaler, feature_names, class_names

def create_user_input_sample(user_values, feature_names):
    """
    Create a properly formatted sample from user input values.
    
    Args:
        user_values (dict): Dictionary with feature names and user-provided values
                           Example: {'Calories': 250, 'Fat': 15, 'Protein': 8, ...}
        feature_names (list): List of all feature names expected by the model
        
    Returns:
        pd.DataFrame: Properly formatted sample ready for scaling and prediction
    """
    # Create a sample with default values (we'll use median values from training data)
    # These are approximate median values from typical food data
    default_values = {
        'Calories': 200,
        'Protein': 10,
        'Fat': 8,
        'Carbs': 25,
        'Sugar': 5,
        'Fiber': 3,
        'Sodium': 300,
        'Cholesterol': 20,
        'Glycemic_Index': 50,
        'Water_Content': 60,
        'Serving_Size': 100,
        'Is_Vegan': 0,
        'Is_Gluten_Free': 0,
        'Meal_Type_breakfast': 0,
        'Meal_Type_dinner': 0,
        'Meal_Type_lunch': 0,
        'Meal_Type_snack': 0,
        'Preparation_Method_baked': 0,
        'Preparation_Method_fried': 0,
        'Preparation_Method_grilled': 0,
        'Preparation_Method_raw': 0
    }
    
    # Create sample with default values
    sample_data = {}
    for feature in feature_names:
        sample_data[feature] = default_values.get(feature, 0)
    
    # Update with user-provided values
    for feature, value in user_values.items():
        if feature in sample_data:
            sample_data[feature] = value
        else:
            print(f"Warning: Feature '{feature}' not found in model features")
    
    # Create DataFrame
    sample_df = pd.DataFrame([sample_data])
    
    return sample_df

def scale_user_input(user_values, scaler, feature_names):
    """
    Scale user input values using the same scaler used during training.
    
    Args:
        user_values (dict): Dictionary with feature names and raw user values
        scaler: The fitted StandardScaler from training
        feature_names (list): List of feature names in correct order
        
    Returns:
        pd.DataFrame: Scaled sample ready for model prediction
    """
    # Create properly formatted sample
    sample_df = create_user_input_sample(user_values, feature_names)
    
    print("Raw user input sample:")
    print(sample_df.iloc[0])
    
    # Scale the sample using the training scaler
    scaled_sample = scaler.transform(sample_df)
    
    # Convert back to DataFrame with proper column names
    scaled_df = pd.DataFrame(scaled_sample, columns=feature_names)
    
    print("\nScaled sample for model prediction:")
    print(scaled_df.iloc[0])
    
    return scaled_df

def predict_food_with_user_input(model, user_values, scaler, feature_names, class_names):
    """
    Complete pipeline: scale user input and make prediction.
    
    Args:
        model: Trained ML model
        user_values (dict): User input values
        scaler: Fitted scaler from training
        feature_names (list): Feature names
        class_names (list): Class names
        
    Returns:
        dict: Prediction results
    """
    # Scale the user input
    scaled_input = scale_user_input(user_values, scaler, feature_names)
    
    # Make prediction
    prediction = model.predict(scaled_input)
    probabilities = model.predict_proba(scaled_input)
    
    # Get predicted food name
    predicted_class = prediction[0]
    predicted_food = class_names[predicted_class]
    confidence = probabilities[0][predicted_class]
    
    # Get top 3 predictions
    top_3_indices = np.argsort(probabilities[0])[-3:][::-1]
    top_3_predictions = []
    for idx in top_3_indices:
        top_3_predictions.append({
            'food': class_names[idx],
            'probability': probabilities[0][idx]
        })
    
    results = {
        'predicted_food': predicted_food,
        'confidence': confidence,
        'top_3_predictions': top_3_predictions,
        'raw_prediction': predicted_class
    }
    
    return results

# Example usage function
def example_usage():
    """
    Example of how to use the scaler with user input.
    """
    print("=" * 60)
    print("USER INPUT SCALING EXAMPLE")
    print("=" * 60)
    
    # Load scaler and metadata
    scaler, feature_names, class_names = load_scaler_and_metadata()
    
    print(f"Loaded scaler: {type(scaler)}")
    print(f"Number of features: {len(feature_names)}")
    print(f"Number of classes: {len(class_names)}")
    print(f"Classes: {list(class_names)}")
    
    # Example user input (realistic fried food values)
    user_input = {
        'Calories': 350,           # High calories for fried food
        'Fat': 20,                 # High fat content
        'Protein': 12,             # Moderate protein
        'Carbs': 30,               # Moderate carbs
        'Sugar': 3,                # Low sugar
        'Sodium': 600,             # High sodium (fried foods are salty)
        'Water_Content': 40,       # Lower water content
        'Preparation_Method_fried': 1,  # Fried preparation
        'Preparation_Method_raw': 0,
        'Preparation_Method_baked': 0,
        'Preparation_Method_grilled': 0,
        'Is_Vegan': 0,
        'Is_Gluten_Free': 0
    }
    
    print(f"\nUser input values:")
    for key, value in user_input.items():
        print(f"  {key}: {value}")
    
    # Scale the input
    scaled_input = scale_user_input(user_input, scaler, feature_names)
    
    print(f"\nScaled input ready for model prediction!")
    print(f"Shape: {scaled_input.shape}")
    
    return scaled_input, scaler, feature_names, class_names

if __name__ == "__main__":
    # Run example
    scaled_sample, scaler, features, classes = example_usage()
    
    print("\n" + "="*60)
    print("READY FOR MODEL PREDICTION")
    print("="*60)
    print("You can now use 'scaled_sample' with your trained model:")
    print("prediction = model.predict(scaled_sample)")
    print("probabilities = model.predict_proba(scaled_sample)")