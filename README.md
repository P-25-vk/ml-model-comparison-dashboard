# 🤖 Machine Learning Model Comparison & Evaluation Dashboard

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3.2-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.29.0-red)
![License](https://img.shields.io/badge/License-MIT-green)

A **production-ready** Machine Learning platform for comparing multiple ML algorithms, evaluating performance, and making real-time predictions. Built for **placement interviews**, **GitHub portfolios**, and **resume projects**.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Models Implemented](#models-implemented)
- [Evaluation Metrics](#evaluation-metrics)
- [Screenshots](#screenshots)
- [Future Enhancements](#future-enhancements)
- [Contributing](#contributing)
- [License](#license)

---

## 🎯 Overview

This project demonstrates a **complete end-to-end machine learning pipeline** including:

- **Data Generation**: Realistic customer purchase prediction dataset (5000+ samples)
- **Data Preprocessing**: Comprehensive cleaning, encoding, and scaling
- **Model Training**: 7 different ML algorithms trained and compared
- **Model Evaluation**: Industry-standard metrics (Accuracy, Precision, Recall, F1, ROC-AUC)
- **Hyperparameter Tuning**: GridSearchCV and RandomizedSearchCV optimization
- **Cross-Validation**: K-Fold and Stratified K-Fold validation
- **Prediction System**: Real-time customer purchase predictions
- **Interactive Dashboard**: Professional Streamlit web interface


**Target Use Case**: Customer purchase prediction for e-commerce/retail businesses.

---

## ✨ Features

### Core Features
- ✅ **7 ML Algorithms**: Logistic Regression, Decision Tree, Random Forest, KNN, SVM, Naive Bayes, XGBoost
- ✅ **Comprehensive Metrics**: Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix
- ✅ **Cross-Validation**: 5-Fold Stratified K-Fold validation
- ✅ **Hyperparameter Tuning**: GridSearchCV & RandomizedSearchCV for optimal performance
- ✅ **Real-time Predictions**: Interactive prediction system with probability scores
- ✅ **Model Persistence**: Save and load trained models using pickle
- ✅ **Beautiful Visualizations**: 10+ charts including ROC curves, confusion matrices, feature importance

### Advanced Features
- 📊 **Interactive Dashboard**: Streamlit-based professional UI
- 📈 **Model Leaderboard**: Automatic ranking by multiple metrics
- 🎯 **Feature Engineering**: Automated preprocessing pipeline
- 💾 **Report Generation**: Downloadable CSV reports
- 🔍 **Data Analysis**: Comprehensive EDA with statistical summaries
- ⚡ **Fast Training**: Parallel processing for model training

---

## 🛠️ Tech Stack

### Backend
- **Python 3.8+**

### Libraries
- **Data Processing**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn, Plotly
- **Machine Learning**: Scikit-learn, XGBoost
- **Web Framework**: Streamlit

### Models
1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. K-Nearest Neighbors (KNN)
5. Support Vector Machine (SVM)
6. Gaussian Naive Bayes
7. XGBoost Classifier

---

## 📁 Project Structure

```
ml-model-comparison-dashboard/
│
├── data/                          # Dataset storage
│   └── customer_data.csv
│
├── models/                        # Trained models
│   ├── best_model.pkl
│   ├── logistic_regression.pkl
│   ├── decision_tree.pkl
│   ├── random_forest.pkl
│   ├── knn.pkl
│   ├── svm.pkl
│   ├── naive_bayes.pkl
│   ├── xgboost.pkl
│   └── preprocessor.pkl
│
├── graphs/                        # Visualization outputs
│   ├── target_distribution.png
│   ├── age_distribution.png
│   ├── income_distribution.png
│   ├── correlation_heatmap.png
│   ├── feature_importance.png
│   ├── roc_curves.png
│   ├── precision_recall_curves.png
│   ├── confusion_matrices.png
│   ├── model_comparison.png
│   └── cv_scores.png
│
├── reports/                       # Evaluation reports
│   ├── training_results.csv
│   ├── evaluation_report.csv
│   └── tuning_results.csv
│
├── src/                           # Source code modules
│   ├── data_generator.py         # Dataset generation
│   ├── preprocessing.py          # Data preprocessing
│   ├── model_training.py         # Model training
│   ├── evaluation.py             # Model evaluation
│   ├── hyperparameter_tuning.py  # Hyperparameter optimization
│   ├── prediction.py             # Prediction system
│   └── visualization.py          # Data visualization
│
├── app.py                         # Streamlit dashboard
├── requirements.txt               # Dependencies
├── README.md                      # Documentation
├── .gitignore                     # Git ignore file
└── LICENSE                        # MIT License
```

---

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Steps

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/ml-model-comparison-dashboard.git
cd ml-model-comparison-dashboard
```

2. **Create virtual environment (recommended)**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

---

## 💻 Usage

### Command Line Execution

#### 1. Generate Dataset
```bash
cd src
python data_generator.py
```

#### 2. Preprocess Data
```bash
python preprocessing.py
```

#### 3. Train Models
```bash
python model_training.py
```

#### 4. Evaluate Models
```bash
python evaluation.py
```

#### 5. Hyperparameter Tuning
```bash
python hyperparameter_tuning.py
```

#### 6. Make Predictions
```bash
python prediction.py
```

### Streamlit Dashboard

**Launch the interactive dashboard:**
```bash
streamlit run app.py
```

The dashboard will open in your browser at `http://localhost:8501`

### Dashboard Pages

1. **🏠 Home**: Project overview and features
2. **📊 Dataset Analysis**: Generate and explore data
3. **🎯 Model Training**: Train all 7 ML models
4. **📊 Model Comparison**: Compare performance metrics
5. **⚙️ Hyperparameter Tuning**: Optimize model parameters
6. **🔮 Prediction System**: Make real-time predictions

---

## 🎯 Models Implemented

| Model | Algorithm Type | Key Parameters |
|-------|----------------|----------------|
| **Logistic Regression** | Linear | max_iter=1000 |
| **Decision Tree** | Tree-based | max_depth=10 |
| **Random Forest** | Ensemble | n_estimators=100 |
| **KNN** | Instance-based | n_neighbors=5 |
| **SVM** | Kernel-based | kernel='rbf' |
| **Naive Bayes** | Probabilistic | - |
| **XGBoost** | Gradient Boosting | n_estimators=100 |

---

## 📊 Evaluation Metrics

The project evaluates models using multiple metrics:

### Classification Metrics
- **Accuracy**: Overall correctness
- **Precision**: True positive rate
- **Recall**: Sensitivity
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under ROC curve

### Validation Techniques
- **K-Fold Cross-Validation**: 5-fold stratified
- **Train-Test Split**: 80-20 ratio
- **Confusion Matrix**: True/False positives and negatives

### Hyperparameter Tuning
- **GridSearchCV**: Exhaustive search
- **RandomizedSearchCV**: Random sampling (faster)

---

## 📸 Screenshots

### Dashboard Home
![Dashboard Home](screenshots/home.png)

### Model Comparison
![Model Comparison](screenshots/comparison.png)

### Prediction System
![Prediction System](screenshots/prediction.png)

*Note: Screenshots will be added after running the application*

---

## 🔮 Future Enhancements

### Planned Features
- [ ] Deep Learning models (Neural Networks)
- [ ] SHAP values for model explainability
- [ ] Real-time data streaming
- [ ] A/B testing framework
- [ ] Docker containerization
- [ ] REST API deployment
- [ ] Model monitoring dashboard
- [ ] Automated retraining pipeline
- [ ] Multi-class classification support
- [ ] Time series forecasting

### Advanced ML Techniques
- [ ] Ensemble methods (Stacking, Voting)
- [ ] AutoML integration
- [ ] Feature selection optimization
- [ ] Class imbalance handling (SMOTE)
- [ ] Model interpretability (LIME)

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👨‍💻 Author

**Your Name**
- GitHub: [@yourusername](https://github.com/yourusername)
- LinkedIn: [Your LinkedIn](https://linkedin.com/in/yourprofile)
- Email: your.email@example.com

---

## 🙏 Acknowledgments

- Scikit-learn documentation
- XGBoost documentation
- Streamlit community
- Kaggle datasets and competitions

---

## 📞 Support

For questions or support:
- Open an issue on GitHub
- Email: your.email@example.com

---

## ⭐ Star This Repository

If you find this project helpful, please consider giving it a ⭐ on GitHub!

---

**Built with ❤️ for Machine Learning Engineers**
