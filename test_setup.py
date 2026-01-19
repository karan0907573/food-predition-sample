#!/usr/bin/env python3
"""
Test script to verify the project setup and data loading functionality.
This script tests the basic functionality without requiring Jupyter notebook execution.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for testing
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

def test_data_loading():
    """Test the data loading functionality."""
    print("Testing data loading functionality...")
    
    # Test file path
    data_file = Path('data/synthetic_food_dataset_imbalanced.csv')
    
    if not data_file.exists():
        print(f"❌ Error: Dataset file not found at {data_file}")
        return False
    
    try:
        # Load the dataset
        df = pd.read_csv(data_file)
        
        # Expected columns based on requirements
        expected_columns = [
            'Calories', 'Protein', 'Fat', 'Carbs', 'Sugar', 'Fiber', 'Sodium', 
            'Cholesterol', 'Glycemic_Index', 'Water_Content', 'Serving_Size',
            'Meal_Type', 'Preparation_Method', 'Is_Vegan', 'Is_Gluten_Free', 'Food_Name'
        ]
        
        # Validate required columns exist
        missing_columns = set(expected_columns) - set(df.columns)
        if missing_columns:
            print(f"❌ Error: Missing required columns: {missing_columns}")
            return False
            
        print(f"✓ Dataset loaded successfully")
        print(f"✓ Dataset shape: {df.shape}")
        print(f"✓ All required columns present")
        
        # Basic data exploration
        print(f"\nBasic dataset information:")
        print(f"- Number of samples: {len(df)}")
        print(f"- Number of features: {len(df.columns) - 1}")  # Excluding target
        print(f"- Target classes: {df['Food_Name'].nunique()}")
        print(f"- Food types: {list(df['Food_Name'].unique())}")
        
        # Check for missing values
        missing_count = df.isnull().sum().sum()
        print(f"- Missing values: {missing_count}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error loading dataset: {str(e)}")
        return False

def test_libraries():
    """Test that all required libraries are available."""
    print("Testing required libraries...")
    
    required_libraries = [
        ('pandas', pd),
        ('numpy', np),
        ('matplotlib', matplotlib),
        ('seaborn', sns)
    ]
    
    missing_libraries = []
    
    for lib_name, lib_module in required_libraries:
        try:
            version = getattr(lib_module, '__version__', 'unknown')
            print(f"✓ {lib_name}: {version}")
        except Exception as e:
            print(f"❌ {lib_name}: Error - {str(e)}")
            missing_libraries.append(lib_name)
    
    # Test scikit-learn and xgboost separately
    try:
        import sklearn
        print(f"✓ scikit-learn: {sklearn.__version__}")
    except ImportError:
        print("❌ scikit-learn: Not installed")
        missing_libraries.append('scikit-learn')
    
    try:
        import xgboost
        print(f"✓ xgboost: {xgboost.__version__}")
    except ImportError:
        print("❌ xgboost: Not installed")
        missing_libraries.append('xgboost')
    
    return len(missing_libraries) == 0

def test_directory_structure():
    """Test that the project directory structure is correct."""
    print("Testing project directory structure...")
    
    required_dirs = ['notebooks', 'data', 'models', 'results']
    missing_dirs = []
    
    for dir_name in required_dirs:
        dir_path = Path(dir_name)
        if dir_path.exists() and dir_path.is_dir():
            print(f"✓ {dir_name}/ directory exists")
        else:
            print(f"❌ {dir_name}/ directory missing")
            missing_dirs.append(dir_name)
    
    # Check for key files
    key_files = [
        'notebooks/01_data_processing_and_cleaning.ipynb',
        'data/synthetic_food_dataset_imbalanced.csv',
        'requirements.txt'
    ]
    
    for file_path in key_files:
        if Path(file_path).exists():
            print(f"✓ {file_path} exists")
        else:
            print(f"❌ {file_path} missing")
            missing_dirs.append(file_path)
    
    return len(missing_dirs) == 0

def main():
    """Run all tests."""
    print("🚀 NutriClass Project Setup Verification")
    print("=" * 50)
    
    tests = [
        ("Directory Structure", test_directory_structure),
        ("Required Libraries", test_libraries),
        ("Data Loading", test_data_loading)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n📋 {test_name}")
        print("-" * 30)
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ Test failed with error: {str(e)}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 TEST SUMMARY")
    print("=" * 50)
    
    passed = 0
    for test_name, result in results:
        status = "✓ PASSED" if result else "❌ FAILED"
        print(f"{test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{len(results)} tests passed")
    
    if passed == len(results):
        print("\n🎉 All tests passed! Project setup is complete.")
        print("You can now proceed with the Jupyter notebook for data exploration.")
    else:
        print("\n⚠️  Some tests failed. Please check the setup before proceeding.")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())