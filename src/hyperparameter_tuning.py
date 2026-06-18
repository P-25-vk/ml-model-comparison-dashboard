"""
Hyperparameter Tuning Module
=============================
Optimize model performance using GridSearchCV and RandomizedSearchCV.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
import time
import warnings
warnings.filterwarnings('ignore')


class HyperparameterTuner:
    """Hyperparameter tuning for ML models."""
    
    def __init__(self, cv=5, random_state=42, n_jobs=-1):
        """
        Initialize HyperparameterTuner.
        
        Args:
            cv (int): Number of cross-validation folds
            random_state (int): Random seed
            n_jobs (int): Number of parallel jobs
        """
        self.cv = cv
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.tuning_results = {}
        
    def tune_random_forest(self, X_train, y_train, method='grid'):
        """
        Tune Random Forest hyperparameters.
        
        Args:
            X_train: Training features
            y_train: Training target
            method (str): 'grid' or 'random'
            
        Returns:
            dict: Tuning results
        """
        print("\n" + "=" * 60)
        print("TUNING RANDOM FOREST")
        print("=" * 60)
        
        # Define parameter grid
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [5, 10, 15, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2'],
            'bootstrap': [True, False]
        }
        
        # Random search parameter distributions
        param_dist = {
            'n_estimators': [50, 100, 150, 200, 250],
            'max_depth': [5, 10, 15, 20, 25, None],
            'min_samples_split': [2, 5, 10, 15],
            'min_samples_leaf': [1, 2, 4, 6],
            'max_features': ['sqrt', 'log2', None],
            'bootstrap': [True, False]
        }
        
        # Initialize model
        rf = RandomForestClassifier(random_state=self.random_state)
        
        # Perform tuning
        start_time = time.time()
        
        if method == 'grid':
            print("Using GridSearchCV...")
            search = GridSearchCV(
                rf, param_grid, cv=self.cv, scoring='accuracy',
                n_jobs=self.n_jobs, verbose=1
            )
        else:
            print("Using RandomizedSearchCV...")
            search = RandomizedSearchCV(
                rf, param_dist, n_iter=50, cv=self.cv, scoring='accuracy',
                n_jobs=self.n_jobs, random_state=self.random_state, verbose=1
            )
        
        search.fit(X_train, y_train)
        
        tuning_time = time.time() - start_time
        
        # Store results
        results = {
            'model_name': 'Random Forest',
            'method': method,
            'best_params': search.best_params_,
            'best_score': search.best_score_,
            'best_estimator': search.best_estimator_,
            'cv_results': search.cv_results_,
            'tuning_time': tuning_time
        }
        
        self.tuning_results['Random Forest'] = results
        
        print(f"\n✓ Best Parameters: {search.best_params_}")
        print(f"✓ Best CV Score: {search.best_score_:.4f}")
        print(f"✓ Tuning Time: {tuning_time:.2f}s")
        
        return results
    
    def tune_svm(self, X_train, y_train, method='grid'):
        """
        Tune SVM hyperparameters.
        
        Args:
            X_train: Training features
            y_train: Training target
            method (str): 'grid' or 'random'
            
        Returns:
            dict: Tuning results
        """
        print("\n" + "=" * 60)
        print("TUNING SVM")
        print("=" * 60)
        
        # Define parameter grid
        param_grid = {
            'C': [0.1, 1, 10, 100],
            'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
            'kernel': ['rbf', 'poly', 'sigmoid']
        }
        
        # Random search parameter distributions
        param_dist = {
            'C': [0.01, 0.1, 1, 10, 100, 1000],
            'gamma': ['scale', 'auto', 0.0001, 0.001, 0.01, 0.1, 1],
            'kernel': ['rbf', 'poly', 'sigmoid']
        }
        
        # Initialize model
        svm = SVC(probability=True, random_state=self.random_state)
        
        # Perform tuning
        start_time = time.time()
        
        if method == 'grid':
            print("Using GridSearchCV...")
            search = GridSearchCV(
                svm, param_grid, cv=self.cv, scoring='accuracy',
                n_jobs=self.n_jobs, verbose=1
            )
        else:
            print("Using RandomizedSearchCV...")
            search = RandomizedSearchCV(
                svm, param_dist, n_iter=30, cv=self.cv, scoring='accuracy',
                n_jobs=self.n_jobs, random_state=self.random_state, verbose=1
            )
        
        search.fit(X_train, y_train)
        
        tuning_time = time.time() - start_time
        
        # Store results
        results = {
            'model_name': 'SVM',
            'method': method,
            'best_params': search.best_params_,
            'best_score': search.best_score_,
            'best_estimator': search.best_estimator_,
            'cv_results': search.cv_results_,
            'tuning_time': tuning_time
        }
        
        self.tuning_results['SVM'] = results
        
        print(f"\n✓ Best Parameters: {search.best_params_}")
        print(f"✓ Best CV Score: {search.best_score_:.4f}")
        print(f"✓ Tuning Time: {tuning_time:.2f}s")
        
        return results
    
    def tune_xgboost(self, X_train, y_train, method='grid'):
        """
        Tune XGBoost hyperparameters.
        
        Args:
            X_train: Training features
            y_train: Training target
            method (str): 'grid' or 'random'
            
        Returns:
            dict: Tuning results
        """
        print("\n" + "=" * 60)
        print("TUNING XGBOOST")
        print("=" * 60)
        
        # Define parameter grid
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [3, 5, 7, 9],
            'learning_rate': [0.01, 0.1, 0.3],
            'subsample': [0.7, 0.8, 0.9, 1.0],
            'colsample_bytree': [0.7, 0.8, 0.9, 1.0]
        }
        
        # Random search parameter distributions
        param_dist = {
            'n_estimators': [50, 100, 150, 200, 250],
            'max_depth': [3, 5, 7, 9, 11],
            'learning_rate': [0.01, 0.05, 0.1, 0.2, 0.3],
            'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
            'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
            'gamma': [0, 0.1, 0.2, 0.3, 0.4]
        }
        
        # Initialize model
        xgb = XGBClassifier(
            random_state=self.random_state,
            eval_metric='logloss',
            use_label_encoder=False
        )
        
        # Perform tuning
        start_time = time.time()
        
        if method == 'grid':
            print("Using GridSearchCV...")
            search = GridSearchCV(
                xgb, param_grid, cv=self.cv, scoring='accuracy',
                n_jobs=self.n_jobs, verbose=1
            )
        else:
            print("Using RandomizedSearchCV...")
            search = RandomizedSearchCV(
                xgb, param_dist, n_iter=50, cv=self.cv, scoring='accuracy',
                n_jobs=self.n_jobs, random_state=self.random_state, verbose=1
            )
        
        search.fit(X_train, y_train)
        
        tuning_time = time.time() - start_time
        
        # Store results
        results = {
            'model_name': 'XGBoost',
            'method': method,
            'best_params': search.best_params_,
            'best_score': search.best_score_,
            'best_estimator': search.best_estimator_,
            'cv_results': search.cv_results_,
            'tuning_time': tuning_time
        }
        
        self.tuning_results['XGBoost'] = results
        
        print(f"\n✓ Best Parameters: {search.best_params_}")
        print(f"✓ Best CV Score: {search.best_score_:.4f}")
        print(f"✓ Tuning Time: {tuning_time:.2f}s")
        
        return results
    
    def tune_all_models(self, X_train, y_train, method='random'):
        """
        Tune all supported models.
        
        Args:
            X_train: Training features
            y_train: Training target
            method (str): 'grid' or 'random'
            
        Returns:
            dict: All tuning results
        """
        print("\n" + "=" * 60)
        print(f"HYPERPARAMETER TUNING - {method.upper()} SEARCH")
        print("=" * 60)
        
        # Tune Random Forest
        self.tune_random_forest(X_train, y_train, method)
        
        # Tune SVM
        self.tune_svm(X_train, y_train, method)
        
        # Tune XGBoost
        self.tune_xgboost(X_train, y_train, method)
        
        print("\n" + "=" * 60)
        print("✓ ALL MODELS TUNED")
        print("=" * 60)
        
        return self.tuning_results
    
    def get_tuning_summary(self):
        """
        Get summary of tuning results.
        
        Returns:
            pd.DataFrame: Tuning summary
        """
        summary_data = []
        
        for model_name, results in self.tuning_results.items():
            summary_data.append({
                'Model': model_name,
                'Method': results['method'],
                'Best CV Score': results['best_score'],
                'Tuning Time (s)': results['tuning_time'],
                'Best Parameters': str(results['best_params'])
            })
        
        df = pd.DataFrame(summary_data)
        df = df.sort_values('Best CV Score', ascending=False)
        
        return df
    
    def display_tuning_results(self):
        """Display comprehensive tuning results."""
        print("\n" + "=" * 60)
        print("HYPERPARAMETER TUNING SUMMARY")
        print("=" * 60)
        
        summary_df = self.get_tuning_summary()
        print(summary_df.to_string(index=False))
        
        print("\n" + "=" * 60)
        print("DETAILED RESULTS")
        print("=" * 60)
        
        for model_name, results in self.tuning_results.items():
            print(f"\n{model_name}:")
            print("-" * 60)
            print(f"Method: {results['method']}")
            print(f"Best Score: {results['best_score']:.4f}")
            print(f"Tuning Time: {results['tuning_time']:.2f}s")
            print(f"Best Parameters:")
            for param, value in results['best_params'].items():
                print(f"  {param}: {value}")
    
    def save_tuning_results(self, filename='reports/tuning_results.csv'):
        """
        Save tuning results to CSV.
        
        Args:
            filename (str): Output filename
        """
        summary_df = self.get_tuning_summary()
        summary_df.to_csv(filename, index=False)
        print(f"✓ Tuning results saved: {filename}")
    
    def get_best_tuned_models(self):
        """
        Get dictionary of best tuned models.
        
        Returns:
            dict: Best tuned models
        """
        best_models = {}
        
        for model_name, results in self.tuning_results.items():
            best_models[model_name] = results['best_estimator']
        
        return best_models


def main():
    """Main function for hyperparameter tuning."""
    from preprocessing import DataPreprocessor
    
    print("=" * 60)
    print("HYPERPARAMETER TUNING")
    print("=" * 60)
    
    # Load and preprocess data
    preprocessor = DataPreprocessor()
    data = preprocessor.preprocess_pipeline()
    
    X_train = data['X_train']
    y_train = data['y_train']
    
    # Initialize tuner
    tuner = HyperparameterTuner(cv=5, random_state=42)
    
    # Tune all models using RandomizedSearchCV (faster)
    tuner.tune_all_models(X_train, y_train, method='random')
    
    # Display results
    tuner.display_tuning_results()
    
    # Save results
    tuner.save_tuning_results()
    
    print("\n" + "=" * 60)
    print("✓ HYPERPARAMETER TUNING COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
