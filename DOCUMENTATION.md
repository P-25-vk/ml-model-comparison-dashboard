# 📚 Complete Project Documentation

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Module Documentation](#module-documentation)
3. [API Reference](#api-reference)
4. [Model Details](#model-details)
5. [Metrics Explanation](#metrics-explanation)
6. [Best Practices](#best-practices)
7. [Deployment Guide](#deployment-guide)

---

## Architecture Overview

### System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Streamlit Dashboard                       │
│                    (User Interface)                          │
└────────────────────┬────────────────────────────────────────┘
                     │
     ┌───────────────┼───────────────┐
     │               │               │
     ▼               ▼               ▼
┌─────────┐    ┌──────────┐    ┌──────────┐
│  Data   │    │  Model   │    │Prediction│
│Generator│    │ Training │    │  System  │
└─────────┘    └──────────┘    └──────────┘
     │               │               │
     └───────────────┼───────────────┘
                     │
                     ▼
            ┌────────────────┐
            │ Preprocessing  │
            └────────────────┘
                     │
                     ▼
            ┌────────────────┐
            │  Evaluation    │
            └────────────────┘
```

### Data Flow

1. **Data Generation** → Creates synthetic customer dataset
2. **Preprocessing** → Cleans, encodes, and scales features
3. **Model Training** → Trains 7 ML algorithms
4. **Evaluation** → Calculates metrics and generates visualizations
5. **Hyperparameter Tuning** → Optimizes model parameters
6. **Prediction** → Makes real-time predictions using best model
7. **Dashboard** → Presents results interactively

---

## Module Documentation

### 1. data_generator.py

**Purpose**: Generate realistic customer purchase prediction dataset

**Class**: `DataGenerator`

**Key Methods**:


- `generate_dataset()`: Creates complete dataset with realistic correlations
- `save_dataset()`: Saves dataset to CSV file
- `_calculate_purchase_probability()`: Calculates target variable based on features

**Features Generated**:
- Age (18-75)
- Gender (Male/Female)
- Income ($20k-$200k)
- Education (High School, Bachelor, Master, PhD)
- Occupation (Student, Employee, Self-Employed, Business, Professional, Retired)
- MaritalStatus (Single, Married, Divorced)
- MonthlySpending ($100-$8000)
- ProductInterestScore (1-10)
- WebsiteVisits (1-50)
- PreviousPurchases (0-20)
- CustomerSegment (Budget, Standard, Premium, VIP)
- Purchased (0/1) - Target Variable

**Usage**:
```python
generator = DataGenerator(n_samples=5000, random_state=42)
df = generator.generate_dataset()
generator.save_dataset(df)
```

---

### 2. preprocessing.py

**Purpose**: Comprehensive data preprocessing pipeline

**Class**: `DataPreprocessor`

**Key Methods**:
- `analyze_data()`: Performs EDA and statistical analysis
- `handle_missing_values()`: Imputes missing data
- `remove_duplicates()`: Removes duplicate rows
- `encode_categorical_features()`: Label or one-hot encoding
- `scale_features()`: StandardScaler normalization
- `split_data()`: Train-test split with stratification

**Preprocessing Steps**:
1. Load data
2. Analyze for missing values and duplicates
3. Handle missing values (median for numerical, mode for categorical)
4. Encode categorical variables
5. Split into train/test sets (80/20)
6. Scale numerical features

**Usage**:
```python
preprocessor = DataPreprocessor(test_size=0.2, random_state=42)
data = preprocessor.preprocess_pipeline()
X_train, X_test, y_train, y_test = data['X_train'], data['X_test'], 
                                     data['y_train'], data['y_test']
```

---

### 3. model_training.py

**Purpose**: Train and manage multiple ML models

**Class**: `ModelTrainer`

**Models Supported**:
1. Logistic Regression
2. Decision Tree
3. Random Forest
4. K-Nearest Neighbors
5. Support Vector Machine
6. Naive Bayes
7. XGBoost

**Key Methods**:
- `initialize_models()`: Set up all model instances
- `train_model()`: Train individual model
- `train_all_models()`: Train all models sequentially
- `perform_cross_validation()`: K-fold cross-validation
- `get_best_model()`: Select best performing model
- `save_model()`: Persist trained model

**Training Process**:
1. Initialize all models with default parameters
2. Train each model on training data
3. Calculate train/test accuracy
4. Perform 5-fold cross-validation
5. Record training time
6. Save all models

**Usage**:
```python
trainer = ModelTrainer(random_state=42)
trainer.train_all_models(X_train, y_train, X_test, y_test)
trainer.perform_cross_validation(X_train, y_train, cv=5)
best_name, best_model, best_score = trainer.get_best_model('test_accuracy')
```

---

### 4. evaluation.py

**Purpose**: Comprehensive model evaluation

**Class**: `ModelEvaluator`

**Metrics Calculated**:
- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC Score
- Confusion Matrix

**Key Methods**:
- `evaluate_model()`: Evaluate single model
- `evaluate_all_models()`: Evaluate all trained models
- `plot_confusion_matrices()`: Generate confusion matrix plots
- `plot_roc_curves()`: Plot ROC curves for all models
- `plot_precision_recall_curves()`: Plot PR curves
- `get_best_model_recommendation()`: Recommend best model

**Visualizations Generated**:
- Confusion matrices (heatmap)
- ROC curves (line plot)
- Precision-Recall curves
- Model comparison chart

**Usage**:
```python
evaluator = ModelEvaluator()
evaluator.evaluate_all_models(trained_models, X_test, y_test)
summary_df = evaluator.get_evaluation_summary()
evaluator.plot_roc_curves(X_test, y_test, trained_models)
```

---

### 5. hyperparameter_tuning.py

**Purpose**: Optimize model hyperparameters

**Class**: `HyperparameterTuner`

**Models Tuned**:
1. Random Forest
2. SVM
3. XGBoost

**Tuning Methods**:
- GridSearchCV (exhaustive search)
- RandomizedSearchCV (random sampling)

**Parameter Grids**:

**Random Forest**:
- n_estimators: [50, 100, 200]
- max_depth: [5, 10, 15, None]
- min_samples_split: [2, 5, 10]
- min_samples_leaf: [1, 2, 4]

**SVM**:
- C: [0.1, 1, 10, 100]
- gamma: ['scale', 'auto', 0.001, 0.01, 0.1]
- kernel: ['rbf', 'poly', 'sigmoid']

**XGBoost**:
- n_estimators: [50, 100, 200]
- max_depth: [3, 5, 7, 9]
- learning_rate: [0.01, 0.1, 0.3]
- subsample: [0.7, 0.8, 0.9, 1.0]

**Usage**:
```python
tuner = HyperparameterTuner(cv=5, random_state=42)
tuner.tune_all_models(X_train, y_train, method='random')
summary_df = tuner.get_tuning_summary()
```

---

### 6. prediction.py

**Purpose**: Real-time prediction system

**Class**: `PredictionSystem`

**Key Methods**:
- `load_model()`: Load trained model from file
- `load_preprocessor()`: Load preprocessing objects
- `preprocess_input()`: Prepare input for prediction
- `predict()`: Make single prediction
- `predict_batch()`: Make batch predictions
- `validate_input()`: Validate user input

**Prediction Output**:
- Prediction (0 or 1)
- Result text ("Likely to Purchase" or "Not Likely to Purchase")
- Probability (0-1)
- Confidence score
- Recommendation text

**Usage**:
```python
predictor = PredictionSystem()
input_data = {
    'Age': 35,
    'Income': 75000,
    'MonthlySpending': 3000,
    # ... other features
}
result = predictor.predict(input_data)
print(result['result'], result['probability'])
```

---

### 7. visualization.py

**Purpose**: Generate data visualizations

**Class**: `DataVisualizer`

**Visualizations**:
1. Target distribution (bar + pie)
2. Age distribution (histogram + box plot)
3. Income distribution (histogram + violin)
4. Correlation heatmap
5. Feature importance (horizontal bar)
6. Cross-validation scores (bar + box)
7. ROC curves
8. Precision-Recall curves
9. Confusion matrices
10. Model comparison chart

**Usage**:
```python
visualizer = DataVisualizer()
visualizer.plot_target_distribution(df)
visualizer.plot_correlation_heatmap(df)
visualizer.plot_feature_importance(feature_importance)
```

---

## Model Details

### 1. Logistic Regression

**Type**: Linear Classification
**Use Case**: Baseline model, interpretable coefficients
**Pros**: Fast, interpretable, works well with linearly separable data
**Cons**: Assumes linear relationship, sensitive to outliers

**Parameters**:
```python
LogisticRegression(random_state=42, max_iter=1000)
```

---

### 2. Decision Tree

**Type**: Tree-based Classification
**Use Case**: Non-linear relationships, feature importance
**Pros**: Easy to visualize, handles non-linear data
**Cons**: Prone to overfitting, unstable

**Parameters**:
```python
DecisionTreeClassifier(random_state=42, max_depth=10)
```

---

### 3. Random Forest

**Type**: Ensemble (Bagging)
**Use Case**: High accuracy, feature importance
**Pros**: Reduces overfitting, handles non-linear data well
**Cons**: Slower training, less interpretable

**Parameters**:
```python
RandomForestClassifier(n_estimators=100, random_state=42)
```

---

### 4. K-Nearest Neighbors (KNN)

**Type**: Instance-based
**Use Case**: Small datasets, local patterns
**Pros**: No training phase, simple concept
**Cons**: Slow prediction, sensitive to feature scaling

**Parameters**:
```python
KNeighborsClassifier(n_neighbors=5)
```

---

### 5. Support Vector Machine (SVM)

**Type**: Kernel-based
**Use Case**: High-dimensional data, clear margin
**Pros**: Effective in high dimensions, memory efficient
**Cons**: Slow training on large datasets

**Parameters**:
```python
SVC(kernel='rbf', probability=True, random_state=42)
```

---

### 6. Naive Bayes

**Type**: Probabilistic
**Use Case**: Fast predictions, text classification
**Pros**: Fast, works well with small data
**Cons**: Assumes feature independence

**Parameters**:
```python
GaussianNB()
```

---

### 7. XGBoost

**Type**: Ensemble (Boosting)
**Use Case**: Competition-winning model, high accuracy
**Pros**: State-of-the-art performance, handles missing data
**Cons**: Requires careful tuning, can overfit

**Parameters**:
```python
XGBClassifier(n_estimators=100, random_state=42, 
              eval_metric='logloss')
```

---

## Metrics Explanation

### Accuracy
- **Formula**: (TP + TN) / (TP + TN + FP + FN)
- **Range**: 0-1 (higher is better)
- **Use**: Overall correctness
- **Limitation**: Misleading with imbalanced data

### Precision
- **Formula**: TP / (TP + FP)
- **Range**: 0-1 (higher is better)
- **Use**: How many predicted positives are actually positive
- **When to use**: When false positives are costly

### Recall (Sensitivity)
- **Formula**: TP / (TP + FN)
- **Range**: 0-1 (higher is better)
- **Use**: How many actual positives were identified
- **When to use**: When false negatives are costly

### F1-Score
- **Formula**: 2 × (Precision × Recall) / (Precision + Recall)
- **Range**: 0-1 (higher is better)
- **Use**: Balance between precision and recall
- **When to use**: Imbalanced datasets

### ROC-AUC Score
- **Range**: 0-1 (higher is better, 0.5 = random)
- **Use**: Overall model discrimination ability
- **Interpretation**: Probability that model ranks random positive higher than random negative

---

## Best Practices

### Data Preprocessing
1. Always check for missing values
2. Handle outliers appropriately
3. Scale features before using distance-based algorithms (KNN, SVM)
4. Use stratified split for imbalanced datasets
5. Save preprocessing pipeline for production use

### Model Training
1. Use cross-validation for robust evaluation
2. Set random_state for reproducibility
3. Compare multiple models before selection
4. Monitor both training and testing performance
5. Save all models for future comparison

### Hyperparameter Tuning
1. Use RandomizedSearchCV for large parameter spaces
2. Use GridSearchCV for final refinement
3. Be careful of overfitting to validation set
4. Consider computational cost vs. performance gain

### Model Evaluation
1. Use multiple metrics (don't rely on accuracy alone)
2. Analyze confusion matrix for error types
3. Plot ROC and PR curves for threshold selection
4. Compare with baseline model
5. Consider business metrics, not just ML metrics

### Production Deployment
1. Version control models and data
2. Monitor model performance over time
3. Implement A/B testing
4. Set up alerts for performance degradation
5. Plan for model retraining

---

## Deployment Guide

### Local Deployment

1. **Run Streamlit App**:
```bash
streamlit run app.py
```

2. **Custom Port**:
```bash
streamlit run app.py --server.port 8080
```

3. **Headless Mode**:
```bash
streamlit run app.py --server.headless true
```

### Cloud Deployment Options

#### 1. Streamlit Cloud
```bash
# Push to GitHub
git add .
git commit -m "Deploy to Streamlit Cloud"
git push origin main

# Go to share.streamlit.io
# Connect GitHub repository
# Deploy
```

#### 2. Heroku
```bash
# Create Procfile
echo "web: streamlit run app.py --server.port $PORT" > Procfile

# Deploy
heroku create ml-dashboard
git push heroku main
```

#### 3. AWS EC2
```bash
# SSH to EC2
ssh -i key.pem ubuntu@ec2-instance

# Install dependencies
sudo apt-get update
pip install -r requirements.txt

# Run with nohup
nohup streamlit run app.py --server.port 8501 &
```

#### 4. Docker
```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 8501
CMD ["streamlit", "run", "app.py"]
```

```bash
docker build -t ml-dashboard .
docker run -p 8501:8501 ml-dashboard
```

### REST API Deployment

Create `api.py` for Flask/FastAPI:

```python
from flask import Flask, request, jsonify
from src.prediction import PredictionSystem

app = Flask(__name__)
predictor = PredictionSystem()

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    result = predictor.predict(data)
    return jsonify(result)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
```

---

## Troubleshooting

### Common Issues

**Issue**: Models not loading
**Solution**: Run `run_complete_pipeline.py` first

**Issue**: Low accuracy
**Solution**: Perform hyperparameter tuning

**Issue**: Memory errors
**Solution**: Reduce dataset size or use batch processing

**Issue**: Slow predictions
**Solution**: Use simpler models or model compression

---

## Performance Optimization

### Speed Improvements
1. Use `n_jobs=-1` for parallel processing
2. Reduce dataset size during development
3. Use RandomizedSearchCV instead of GridSearchCV
4. Cache preprocessed data
5. Use model serialization (pickle/joblib)

### Memory Optimization
1. Use batch processing for large datasets
2. Delete intermediate variables
3. Use sparse matrices where applicable
4. Stream data instead of loading all at once

---

**End of Documentation**
