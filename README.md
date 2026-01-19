# NutriClass Food Classification Project

A machine learning project that develops and compares multiple classification models to predict food names based on nutritional data.

## Project Structure

```
├── notebooks/                          # Jupyter notebooks for analysis
│   └── 01_data_processing_and_cleaning.ipynb
├── data/                               # Dataset files
│   └── synthetic_food_dataset_imbalanced.csv
├── models/                             # Trained model files
├── results/                            # Analysis results and reports
├── requirements.txt                    # Python dependencies
├── test_setup.py                      # Setup verification script
└── README.md                          # This file
```

## Setup Instructions

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Verify Setup**
   ```bash
   python test_setup.py
   ```

3. **Start Jupyter Notebook**
   ```bash
   jupyter notebook
   ```

## Dataset Information

- **Samples**: 31,700 food entries
- **Features**: 15 nutritional and categorical features
- **Target Classes**: 10 food types (Pizza, Ice Cream, Burger, Sushi, Donut, Steak, Apple, Banana, Pasta, Salad)
- **Missing Values**: 4,125 entries with missing data (will be handled during cleaning)

## Features

### Numerical Features
- Calories, Protein, Fat, Carbs, Sugar, Fiber
- Sodium, Cholesterol, Glycemic_Index
- Water_Content, Serving_Size

### Categorical Features
- Meal_Type (breakfast, lunch, dinner, snack)
- Preparation_Method (raw, fried, baked, grilled)

### Boolean Features
- Is_Vegan (True/False)
- Is_Gluten_Free (True/False)

## Next Steps

1. Run the data processing and cleaning notebook
2. Implement feature engineering pipeline
3. Train and evaluate 7 different classification models:
   - Logistic Regression
   - Decision Tree
   - Random Forest
   - K-Nearest Neighbors
   - Support Vector Machine
   - XGBoost
   - Gradient Boosting Classifier
4. Compare models and select the best performer
5. Save and document the final model

## Requirements Covered

✅ **Task 1.1**: Load and display data structure, shape, and basic statistics  
✅ **Task 1.2**: Identify missing values, data types, and unique values  
✅ **Task 1.3**: Generate plots showing feature distributions and target class balance  
✅ **Task 1.4**: Handle missing values and remove invalid entries  
✅ **Task 1.5**: Provide insights about dataset characteristics  

The project is now ready for the next phase: feature engineering and model development.