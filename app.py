"""
ML Model Comparison Dashboard
==============================
Production-ready Streamlit dashboard for ML model comparison and evaluation.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import sys
import pickle
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append('src')

# Import custom modules
try:
    from data_generator import DataGenerator
    from preprocessing import DataPreprocessor
    from model_training import ModelTrainer
    from evaluation import ModelEvaluator
    from hyperparameter_tuning import HyperparameterTuner
    from prediction import PredictionSystem
    from visualization import DataVisualizer
except ImportError as e:
    st.error(f"Error importing modules: {e}")

# Page configuration
st.set_page_config(
    page_title="ML Model Comparison Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #1E88E5;
        text-align: center;
        font-weight: bold;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #424242;
        margin-top: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #1E88E5;
    }
    .success-box {
        background-color: #d4edda;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #28a745;
    }
    .info-box {
        background-color: #d1ecf1;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #17a2b8;
    }
    .warning-box {
        background-color: #fff3cd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #ffc107;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'data_generated' not in st.session_state:
    st.session_state.data_generated = False
if 'models_trained' not in st.session_state:
    st.session_state.models_trained = False
if 'df' not in st.session_state:
    st.session_state.df = None
if 'trainer' not in st.session_state:
    st.session_state.trainer = None
if 'evaluator' not in st.session_state:
    st.session_state.evaluator = None


def home_page():
    """Display home page."""
    st.markdown('<h1 class="main-header">🤖 ML Model Comparison Dashboard</h1>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
    <h2>Welcome to the Machine Learning Model Comparison Platform</h2>
    <p>This professional dashboard allows you to:</p>
    <ul>
        <li>🎯 Train multiple ML algorithms</li>
        <li>📊 Compare model performance</li>
        <li>🔍 Evaluate using industry-standard metrics</li>
        <li>⚙️ Perform hyperparameter tuning</li>
        <li>🎯 Make real-time predictions</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        ### 🎯 Models Supported
        - Logistic Regression
        - Decision Tree
        - Random Forest
        - K-Nearest Neighbors
        - Support Vector Machine
        - Naive Bayes
        - XGBoost
        """)
    
    with col2:
        st.markdown("""
        ### 📊 Metrics Used
        - Accuracy
        - Precision
        - Recall
        - F1-Score
        - ROC-AUC Score
        - Confusion Matrix
        """)
    
    with col3:
        st.markdown("""
        ### ⚙️ Features
        - Cross-Validation
        - Hyperparameter Tuning
        - Feature Importance
        - Model Persistence
        - Real-time Predictions
        - Report Generation
        """)
    
    st.markdown("---")
    
    # Project info
    st.markdown("### 📌 Project Information")
    
    info_col1, info_col2 = st.columns(2)
    
    with info_col1:
        st.info("**Dataset**: Customer Purchase Prediction (5000+ samples)")
        st.info("**Target**: Binary Classification (Purchase/No Purchase)")
    
    with info_col2:
        st.success("**Best For**: Placement Interviews, GitHub Portfolio")
        st.success("**Level**: Production-Ready, Resume-Worthy")
    
    st.markdown("---")
    
    st.markdown("""
    <div class="warning-box">
    <h3>🚀 Getting Started</h3>
    <p>1. Navigate to <b>Dataset Analysis</b> to generate and explore data</p>
    <p>2. Go to <b>Model Training</b> to train all models</p>
    <p>3. Check <b>Model Comparison</b> for performance analysis</p>
    <p>4. Use <b>Prediction System</b> for real-time predictions</p>
    </div>
    """, unsafe_allow_html=True)


def dataset_analysis_page():
    """Dataset analysis and visualization page."""
    st.markdown('<h1 class="main-header">📊 Dataset Analysis</h1>', 
                unsafe_allow_html=True)
    
    # Generate data button
    if st.button("🎲 Generate Dataset", type="primary"):
        with st.spinner("Generating dataset..."):
            generator = DataGenerator(n_samples=5000, random_state=42)
            df = generator.generate_dataset()
            generator.save_dataset(df)
            st.session_state.df = df
            st.session_state.data_generated = True
            st.success("✓ Dataset generated successfully!")
    
    if st.session_state.data_generated and st.session_state.df is not None:
        df = st.session_state.df
        
        # Dataset Overview
        st.markdown("### 📋 Dataset Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Samples", df.shape[0])
        col2.metric("Total Features", df.shape[1] - 1)
        col3.metric("Purchase Rate", f"{(df['Purchased'].sum() / len(df) * 100):.2f}%")
        col4.metric("Missing Values", df.isnull().sum().sum())
        
        st.markdown("---")
        
        # Show data
        st.markdown("### 📝 Sample Data")
        st.dataframe(df.head(20), use_container_width=True)
        
        st.markdown("---")
        
        # Statistical Summary
        st.markdown("### 📊 Statistical Summary")
        st.dataframe(df.describe(), use_container_width=True)
        
        st.markdown("---")
        
        # Visualizations
        st.markdown("### 📈 Data Visualizations")
        
        viz_col1, viz_col2 = st.columns(2)
        
        with viz_col1:
            # Target distribution
            st.markdown("#### Target Distribution")
            fig, ax = plt.subplots(figsize=(8, 6))
            target_counts = df['Purchased'].value_counts()
            ax.bar(['No Purchase', 'Purchase'], target_counts.values, 
                   color=['#FF6B6B', '#4ECDC4'])
            ax.set_ylabel('Count')
            ax.set_title('Target Variable Distribution')
            for i, v in enumerate(target_counts.values):
                ax.text(i, v + 50, str(v), ha='center', fontweight='bold')
            st.pyplot(fig)
        
        with viz_col2:
            # Age distribution
            st.markdown("#### Age Distribution")
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.hist(df['Age'], bins=30, color='#6C5CE7', edgecolor='black')
            ax.set_xlabel('Age')
            ax.set_ylabel('Frequency')
            ax.set_title('Age Distribution')
            st.pyplot(fig)
        
        # Correlation heatmap
        st.markdown("#### 🔥 Correlation Heatmap")
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        corr_matrix = df[numerical_cols].corr()
        
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                   center=0, square=True, ax=ax)
        ax.set_title('Feature Correlation Matrix')
        st.pyplot(fig)
        
        # Download dataset
        st.markdown("---")
        st.markdown("### 💾 Download Dataset")
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download CSV",
            data=csv,
            file_name=f'customer_data_{datetime.now().strftime("%Y%m%d")}.csv',
            mime='text/csv'
        )
    
    else:
        st.info("Click 'Generate Dataset' to begin analysis")


def model_training_page():
    """Model training page."""
    st.markdown('<h1 class="main-header">🎯 Model Training</h1>', 
                unsafe_allow_html=True)
    
    if not st.session_state.data_generated:
        st.warning("⚠️ Please generate dataset first in Dataset Analysis page")
        return
    
    if st.button("🚀 Train All Models", type="primary"):
        with st.spinner("Training models... This may take a few minutes."):
            # Preprocess data
            preprocessor = DataPreprocessor()
            data = preprocessor.preprocess_pipeline()
            
            X_train = data['X_train']
            X_test = data['X_test']
            y_train = data['y_train']
            y_test = data['y_test']
            
            # Train models
            trainer = ModelTrainer(random_state=42)
            trainer.train_all_models(X_train, y_train, X_test, y_test)
            
            # Cross-validation
            trainer.perform_cross_validation(X_train, y_train, cv=5)
            
            # Evaluate models
            evaluator = ModelEvaluator()
            evaluator.evaluate_all_models(trainer.trained_models, X_test, y_test)
            
            # Save to session state
            st.session_state.trainer = trainer
            st.session_state.evaluator = evaluator
            st.session_state.X_test = X_test
            st.session_state.y_test = y_test
            st.session_state.models_trained = True
            
            # Save models
            trainer.save_all_models()
            
            st.success("✓ All models trained successfully!")
    
    if st.session_state.models_trained:
        trainer = st.session_state.trainer
        
        st.markdown("---")
        st.markdown("### 📊 Training Results")
        
        # Training summary
        summary_df = trainer.get_training_summary()
        st.dataframe(summary_df, use_container_width=True)
        
        st.markdown("---")
        st.markdown("### 🏆 Best Models")
        
        col1, col2, col3 = st.columns(3)
        
        best_acc_name, _, best_acc_score = trainer.get_best_model('test_accuracy')
        col1.success(f"**Best Accuracy**\n\n{best_acc_name}\n\n{best_acc_score:.4f}")
        
        best_cv_name, _, best_cv_score = trainer.get_best_model('cv_score')
        col2.success(f"**Best CV Score**\n\n{best_cv_name}\n\n{best_cv_score:.4f}")
        
        best_train_name, _, best_train_score = trainer.get_best_model('train_accuracy')
        col3.success(f"**Best Training**\n\n{best_train_name}\n\n{best_train_score:.4f}")
        
        # Cross-validation results
        st.markdown("---")
        st.markdown("### 📈 Cross-Validation Scores")
        
        cv_data = []
        for model_name, cv_result in trainer.cv_results.items():
            cv_data.append({
                'Model': model_name,
                'Mean Score': cv_result['mean_score'],
                'Std Dev': cv_result['std_score'],
                'Min Score': cv_result['min_score'],
                'Max Score': cv_result['max_score']
            })
        
        cv_df = pd.DataFrame(cv_data).sort_values('Mean Score', ascending=False)
        st.dataframe(cv_df, use_container_width=True)
    
    else:
        st.info("Click 'Train All Models' to start training")


def model_comparison_page():
    """Model comparison page."""
    st.markdown('<h1 class="main-header">📊 Model Comparison</h1>', 
                unsafe_allow_html=True)
    
    if not st.session_state.models_trained:
        st.warning("⚠️ Please train models first in Model Training page")
        return
    
    evaluator = st.session_state.evaluator
    
    # Evaluation summary
    st.markdown("### 📊 Evaluation Metrics")
    summary_df = evaluator.get_evaluation_summary()
    st.dataframe(summary_df, use_container_width=True)
    
    st.markdown("---")
    
    # Model comparison chart
    st.markdown("### 📈 Performance Comparison")
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    models = summary_df['Model'].tolist()
    
    fig = go.Figure()
    
    for metric in metrics:
        fig.add_trace(go.Bar(
            name=metric,
            x=models,
            y=summary_df[metric].tolist(),
        ))
    
    fig.update_layout(
        title='Model Performance Comparison',
        xaxis_title='Models',
        yaxis_title='Score',
        barmode='group',
        height=500
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Confusion matrices
    st.markdown("### 📊 Confusion Matrices")
    
    selected_models = st.multiselect(
        "Select models to view confusion matrices:",
        options=list(evaluator.confusion_matrices.keys()),
        default=list(evaluator.confusion_matrices.keys())[:3]
    )
    
    if selected_models:
        cols = st.columns(min(3, len(selected_models)))
        
        for idx, model_name in enumerate(selected_models[:6]):
            with cols[idx % 3]:
                cm = evaluator.confusion_matrices[model_name]
                fig, ax = plt.subplots(figsize=(5, 4))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
                ax.set_title(f'{model_name}')
                ax.set_xlabel('Predicted')
                ax.set_ylabel('Actual')
                st.pyplot(fig)
    
    st.markdown("---")
    
    # Best model recommendation
    st.markdown("### 🏆 Best Model Recommendation")
    
    recommendation = evaluator.get_best_model_recommendation()
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class="success-box">
        <h4>Best Accuracy</h4>
        <h3>{recommendation['best_accuracy']['model']}</h3>
        <h2>{recommendation['best_accuracy']['score']:.4f}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="success-box">
        <h4>Best F1-Score</h4>
        <h3>{recommendation['best_f1']['model']}</h3>
        <h2>{recommendation['best_f1']['score']:.4f}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="success-box">
        <h4>Best ROC-AUC</h4>
        <h3>{recommendation['best_roc_auc']['model']}</h3>
        <h2>{recommendation['best_roc_auc']['score']:.4f}</h2>
        </div>
        """, unsafe_allow_html=True)


def hyperparameter_tuning_page():
    """Hyperparameter tuning page."""
    st.markdown('<h1 class="main-header">⚙️ Hyperparameter Tuning</h1>', 
                unsafe_allow_html=True)
    
    if not st.session_state.data_generated:
        st.warning("⚠️ Please generate dataset first in Dataset Analysis page")
        return
    
    st.markdown("""
    <div class="info-box">
    <p>Hyperparameter tuning optimizes model performance by finding the best parameter combinations.</p>
    <p>This process uses <b>RandomizedSearchCV</b> for efficient parameter search.</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Tuning options
    st.markdown("### 🎯 Select Models to Tune")
    
    col1, col2, col3 = st.columns(3)
    
    tune_rf = col1.checkbox("Random Forest", value=True)
    tune_svm = col2.checkbox("SVM", value=True)
    tune_xgb = col3.checkbox("XGBoost", value=True)
    
    if st.button("🚀 Start Tuning", type="primary"):
        with st.spinner("Tuning hyperparameters... This may take several minutes."):
            # Load preprocessed data
            preprocessor = DataPreprocessor()
            data = preprocessor.preprocess_pipeline()
            
            X_train = data['X_train']
            y_train = data['y_train']
            
            # Initialize tuner
            tuner = HyperparameterTuner(cv=5, random_state=42)
            
            # Tune selected models
            if tune_rf:
                tuner.tune_random_forest(X_train, y_train, method='random')
            
            if tune_svm:
                tuner.tune_svm(X_train, y_train, method='random')
            
            if tune_xgb:
                tuner.tune_xgboost(X_train, y_train, method='random')
            
            st.session_state.tuner = tuner
            st.success("✓ Hyperparameter tuning completed!")
    
    if 'tuner' in st.session_state:
        tuner = st.session_state.tuner
        
        st.markdown("---")
        st.markdown("### 📊 Tuning Results")
        
        summary_df = tuner.get_tuning_summary()
        st.dataframe(summary_df, use_container_width=True)
        
        st.markdown("---")
        st.markdown("### 🔍 Best Parameters")
        
        for model_name, results in tuner.tuning_results.items():
            with st.expander(f"📋 {model_name} - Best Parameters"):
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("Best CV Score", f"{results['best_score']:.4f}")
                    st.metric("Tuning Time", f"{results['tuning_time']:.2f}s")
                
                with col2:
                    st.json(results['best_params'])


def prediction_page():
    """Prediction system page."""
    st.markdown('<h1 class="main-header">🎯 Prediction System</h1>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
    <p>Enter customer information to predict purchase probability.</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Input form
    st.markdown("### 📝 Customer Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.slider("Age", 18, 75, 35)
        gender = st.selectbox("Gender", ["Male", "Female"])
        income = st.number_input("Annual Income ($)", 20000, 200000, 60000, step=1000)
        education = st.selectbox("Education", ["High School", "Bachelor", "Master", "PhD"])
        occupation = st.selectbox("Occupation", 
                                 ["Student", "Employee", "Self-Employed", 
                                  "Business", "Professional", "Retired"])
        marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
    
    with col2:
        monthly_spending = st.number_input("Monthly Spending ($)", 100, 8000, 2000, step=100)
        product_interest = st.slider("Product Interest Score (1-10)", 1.0, 10.0, 5.0, 0.1)
        website_visits = st.number_input("Website Visits (per month)", 1, 50, 10)
        previous_purchases = st.number_input("Previous Purchases", 0, 20, 3)
        customer_segment = st.selectbox("Customer Segment", 
                                       ["Budget", "Standard", "Premium", "VIP"])
    
    if st.button("🔮 Make Prediction", type="primary"):
        try:
            # Prepare input
            input_data = {
                'Age': age,
                'Gender': gender,
                'Income': income,
                'Education': education,
                'Occupation': occupation,
                'MaritalStatus': marital_status,
                'MonthlySpending': monthly_spending,
                'ProductInterestScore': product_interest,
                'WebsiteVisits': website_visits,
                'PreviousPurchases': previous_purchases,
                'CustomerSegment': customer_segment
            }
            
            # Make prediction
            predictor = PredictionSystem()
            result = predictor.predict(input_data)
            
            st.markdown("---")
            st.markdown("### 🎯 Prediction Result")
            
            if result['prediction'] == 1:
                st.markdown(f"""
                <div class="success-box">
                <h2>✅ {result['result']}</h2>
                <h3>Purchase Probability: {result['probability']:.2%}</h3>
                <h3>Confidence: {result['confidence']:.2%}</h3>
                <p><b>Recommendation:</b> {result['recommendation']}</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="warning-box">
                <h2>❌ {result['result']}</h2>
                <h3>Purchase Probability: {result['probability']:.2%}</h3>
                <h3>Confidence: {result['confidence']:.2%}</h3>
                <p><b>Recommendation:</b> {result['recommendation']}</p>
                </div>
                """, unsafe_allow_html=True)
        
        except Exception as e:
            st.error(f"Error making prediction: {e}")
            st.info("Please ensure models are trained first")


# Main app
def main():
    """Main application."""
    
    # Sidebar navigation
    st.sidebar.title("🚀 Navigation")
    
    page = st.sidebar.radio(
        "Select Page",
        ["🏠 Home", "📊 Dataset Analysis", "🎯 Model Training", 
         "📊 Model Comparison", "⚙️ Hyperparameter Tuning", "🔮 Prediction System"]
    )
    
    st.sidebar.markdown("---")
    
    # Project info in sidebar
    st.sidebar.markdown("### 📌 Project Info")
    st.sidebar.info("""
    **ML Model Comparison Dashboard**
    
    A production-ready machine learning platform for customer purchase prediction.
    
    **Features:**
    - 7 ML algorithms
    - Cross-validation
    - Hyperparameter tuning
    - Real-time predictions
    - Interactive visualizations
    """)
    
    st.sidebar.markdown("---")
    
    # Status indicators
    st.sidebar.markdown("### 📊 Status")
    
    if st.session_state.data_generated:
        st.sidebar.success("✓ Dataset Generated")
    else:
        st.sidebar.warning("⏳ Dataset Not Generated")
    
    if st.session_state.models_trained:
        st.sidebar.success("✓ Models Trained")
    else:
        st.sidebar.warning("⏳ Models Not Trained")
    
    st.sidebar.markdown("---")
    
    st.sidebar.markdown("""
    <div style='text-align: center;'>
    <p><b>Built with ❤️ for ML Engineers</b></p>
    <p>© 2026 ML Dashboard</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Route to pages
    if page == "🏠 Home":
        home_page()
    elif page == "📊 Dataset Analysis":
        dataset_analysis_page()
    elif page == "🎯 Model Training":
        model_training_page()
    elif page == "📊 Model Comparison":
        model_comparison_page()
    elif page == "⚙️ Hyperparameter Tuning":
        hyperparameter_tuning_page()
    elif page == "🔮 Prediction System":
        prediction_page()


if __name__ == "__main__":
    main()
