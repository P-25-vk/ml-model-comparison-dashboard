"""
Model Training Module
=====================
Train multiple ML algorithms and compare their performance.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
import pickle
import time
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class ModelTrainer:
    """Train and manage multiple ML models."""
    
    def __init__(self, random_state=42):
        """
        Initialize ModelTrainer.
        
        Args:
            random_state (int): Random seed
        """
        self.random_state = random_state
        self.models = {}
        self.trained_models = {}
        self.training_results = []
        self.cv_results = {}
        
    def initialize_models(self):
        """Initialize all ML models with default parameters."""
        print("\nInitializing models...")
        
        self.models = {
            'Logistic Regression': LogisticRegression(
                random_state=self.random_state,
                max_iter=1000
            ),
            'Decision Tree': DecisionTreeClassifier(
                random_state=self.random_state,
                max_depth=10
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=100,
                random_state=self.random_state,
                n_jobs=-1
            ),
            'KNN': KNeighborsClassifier(
                n_neighbors=5
            ),
            'SVM': SVC(
                kernel='rbf',
                probability=True,
                random_state=self.random_state
            ),
            'Naive Bayes': GaussianNB(),
            'XGBoost': XGBClassifier(
                n_estimators=100,
                random_state=self.random_state,
                eval_metric='logloss',
                use_label_encoder=False
            )
        }
        
        print(f"✓ Initialized {len(self.models)} models:")
        for name in self.models.keys():
            print(f"  • {name}")
    
    def train_model(self, model_name, model, X_train, y_train, X_test, y_test):
        """
        Train a single model and record metrics.
        
        Args:
            model_name (str): Name of the model
            model: ML model instance
            X_train: Training features
            y_train: Training target
            X_test: Testing features
            y_test: Testing target
            
        Returns:
            dict: Training results
        """
        print(f"\nTraining {model_name}...")
        
        start_time = time.time()
        
        # Train model
        model.fit(X_train, y_train)
        
        # Calculate training time
        training_time = time.time() - start_time
        
        # Make predictions
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        # Calculate accuracies
        train_accuracy = (y_pred_train == y_train).mean()
        test_accuracy = (y_pred_test == y_test).mean()
        
        # Store trained model
        self.trained_models[model_name] = model
        
        result = {
            'model_name': model_name,
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'training_time': training_time,
            'model': model
        }
        
        print(f"  ✓ Training Accuracy: {train_accuracy:.4f}")
        print(f"  ✓ Testing Accuracy: {test_accuracy:.4f}")
        print(f"  ✓ Training Time: {training_time:.2f}s")
        
        return result
    
    def train_all_models(self, X_train, y_train, X_test, y_test):
        """
        Train all initialized models.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_test: Testing features
            y_test: Testing target
            
        Returns:
            list: Training results for all models
        """
        print("\n" + "=" * 60)
        print("TRAINING ALL MODELS")
        print("=" * 60)
        
        self.initialize_models()
        self.training_results = []
        
        for model_name, model in self.models.items():
            result = self.train_model(
                model_name, model, X_train, y_train, X_test, y_test
            )
            self.training_results.append(result)
        
        print("\n" + "=" * 60)
        print("✓ ALL MODELS TRAINED")
        print("=" * 60)
        
        return self.training_results
    
    def perform_cross_validation(self, X_train, y_train, cv=5):
        """
        Perform k-fold cross-validation on all models.
        
        Args:
            X_train: Training features
            y_train: Training target
            cv (int): Number of folds
            
        Returns:
            dict: Cross-validation results
        """
        print("\n" + "=" * 60)
        print(f"PERFORMING {cv}-FOLD CROSS-VALIDATION")
        print("=" * 60)
        
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=self.random_state)
        
        for model_name, model in self.models.items():
            print(f"\nCross-validating {model_name}...")
            
            cv_scores = cross_val_score(
                model, X_train, y_train, cv=skf, scoring='accuracy'
            )
            
            self.cv_results[model_name] = {
                'scores': cv_scores,
                'mean_score': cv_scores.mean(),
                'std_score': cv_scores.std(),
                'min_score': cv_scores.min(),
                'max_score': cv_scores.max()
            }
            
            print(f"  Fold Scores: {cv_scores}")
            print(f"  Mean Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        print("\n" + "=" * 60)
        print("✓ CROSS-VALIDATION COMPLETED")
        print("=" * 60)
        
        return self.cv_results
    
    def get_training_summary(self):
        """
        Get summary of training results.
        
        Returns:
            pd.DataFrame: Training summary
        """
        summary_data = []
        
        for result in self.training_results:
            model_name = result['model_name']
            cv_result = self.cv_results.get(model_name, {})
            
            summary_data.append({
                'Model': model_name,
                'Train Accuracy': result['train_accuracy'],
                'Test Accuracy': result['test_accuracy'],
                'CV Mean Score': cv_result.get('mean_score', 0),
                'CV Std': cv_result.get('std_score', 0),
                'Training Time (s)': result['training_time']
            })
        
        df = pd.DataFrame(summary_data)
        df = df.sort_values('Test Accuracy', ascending=False)
        
        return df
    
    def get_best_model(self, metric='test_accuracy'):
        """
        Get the best performing model.
        
        Args:
            metric (str): Metric to use for selection
            
        Returns:
            tuple: (model_name, model, score)
        """
        if metric == 'test_accuracy':
            best_result = max(self.training_results, key=lambda x: x['test_accuracy'])
            score = best_result['test_accuracy']
        elif metric == 'cv_score':
            best_model_name = max(self.cv_results, key=lambda x: self.cv_results[x]['mean_score'])
            score = self.cv_results[best_model_name]['mean_score']
            best_result = {'model_name': best_model_name, 'model': self.models[best_model_name]}
        else:
            best_result = max(self.training_results, key=lambda x: x['train_accuracy'])
            score = best_result['train_accuracy']
        
        return best_result['model_name'], best_result['model'], score
    
    def save_model(self, model, model_name, filename=None):
        """
        Save trained model to file.
        
        Args:
            model: Trained model
            model_name (str): Name of the model
            filename (str): Output filename
        """
        if filename is None:
            filename = f"models/{model_name.lower().replace(' ', '_')}.pkl"
        
        with open(filename, 'wb') as f:
            pickle.dump(model, f)
        
        print(f"✓ Model saved: {filename}")
    
    def save_all_models(self):
        """Save all trained models."""
        print("\nSaving all trained models...")
        
        for model_name, model in self.trained_models.items():
            self.save_model(model, model_name)
        
        print("✓ All models saved")
    
    def load_model(self, filename):
        """
        Load trained model from file.
        
        Args:
            filename (str): Model filename
            
        Returns:
            model: Loaded model
        """
        with open(filename, 'rb') as f:
            model = pickle.load(f)
        
        print(f"✓ Model loaded: {filename}")
        return model
    
    def save_training_results(self, filename='reports/training_results.csv'):
        """
        Save training results to CSV.
        
        Args:
            filename (str): Output filename
        """
        df = self.get_training_summary()
        df.to_csv(filename, index=False)
        print(f"✓ Training results saved: {filename}")
    
    def display_results(self):
        """Display comprehensive training results."""
        print("\n" + "=" * 60)
        print("TRAINING RESULTS SUMMARY")
        print("=" * 60)
        
        summary_df = self.get_training_summary()
        print(summary_df.to_string(index=False))
        
        print("\n" + "=" * 60)
        print("BEST MODELS")
        print("=" * 60)
        
        # Best by test accuracy
        best_name, best_model, best_score = self.get_best_model('test_accuracy')
        print(f"\nBest Test Accuracy: {best_name}")
        print(f"  Score: {best_score:.4f}")
        
        # Best by cross-validation
        best_cv_name, best_cv_model, best_cv_score = self.get_best_model('cv_score')
        print(f"\nBest Cross-Validation Score: {best_cv_name}")
        print(f"  Score: {best_cv_score:.4f}")


def main():
    """Main function for model training."""
    from preprocessing import DataPreprocessor
    
    print("=" * 60)
    print("MACHINE LEARNING MODEL TRAINING")
    print("=" * 60)
    
    # Load and preprocess data
    preprocessor = DataPreprocessor()
    data = preprocessor.preprocess_pipeline()
    
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    
    # Initialize trainer
    trainer = ModelTrainer(random_state=42)
    
    # Train all models
    trainer.train_all_models(X_train, y_train, X_test, y_test)
    
    # Perform cross-validation
    trainer.perform_cross_validation(X_train, y_train, cv=5)
    
    # Display results
    trainer.display_results()
    
    # Save models
    trainer.save_all_models()
    
    # Save results
    trainer.save_training_results()
    
    # Save best model separately
    best_name, best_model, best_score = trainer.get_best_model('test_accuracy')
    trainer.save_model(best_model, 'best_model', 'models/best_model.pkl')
    
    print("\n" + "=" * 60)
    print("✓ MODEL TRAINING COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
