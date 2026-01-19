
# Support Vector Machine Model - Results Summary

## Model Configuration
- **Algorithm**: Support Vector Machine Classifier
- **Best Parameters**: {'C': 0.1, 'kernel': 'linear'}
- **Kernel Function**: linear
- **C Parameter**: 0.1
- **Gamma**: scale

## Performance Metrics

### Validation Set
- **Accuracy**: 0.9878
- **Precision (Macro)**: 0.9877
- **Recall (Macro)**: 0.9868
- **F1-Score (Macro)**: 0.9871

### Test Set
- **Accuracy**: 0.9882
- **Precision (Macro)**: 0.9892
- **Recall (Macro)**: 0.9876
- **F1-Score (Macro)**: 0.9883

## Support Vector Analysis
- **Total Support Vectors**: 1387
- **Support Vector Ratio**: 0.0684
- **Support Vectors per Class**: {'Apple': np.int32(146), 'Banana': np.int32(134), 'Burger': np.int32(341), 'Donut': np.int32(70), 'Ice Cream': np.int32(63), 'Pasta': np.int32(84), 'Pizza': np.int32(398), 'Salad': np.int32(26), 'Steak': np.int32(32), 'Sushi': np.int32(93)}

## Model Characteristics
- **Kernel-Based**: Uses kernel trick to handle non-linear relationships
- **Memory Efficient**: Only stores support vectors, not entire training set
- **Robust to Outliers**: Focus on support vectors makes it less sensitive to outliers
- **Effective in High Dimensions**: Works well with many features

## Files Generated
- svm_model.pkl
- svm_results.pkl
- svm_summary.md

Generated on: 2026-01-19 09:25:40
