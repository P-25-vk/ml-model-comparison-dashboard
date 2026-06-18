"""
Data Preprocessing Module
==========================
Handles data cleaning, encoding, scaling, and feature engineering.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.feature_selection import SelectKBest, chi2, f_classif
import pickle
import os


class DataPreprocessor:
    """Comprehensive data preprocessing pipeline."""
    
    def __init__(self, test_size=0.2, random_state=42):
        """
        Initialize DataPreprocessor.
        
        Args:
            test_size (float): Proportion of test set
            random_state (int): Random seed
        """
        self.test_size = test_size
        self.random_state = random_state
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.feature_selector = None
        self.feature_names = None
        
    def load_data(self, filepath='data/customer_data.csv'):
        """
        Load dataset from CSV file.
        
        Args:
            filepath (str): Path to data file
            
        Returns:
            pd.DataFrame: Loaded dataset
        """
        print(f"Loading data from {filepath}...")
        df = pd.read_csv(filepath)
        print(f"✓ Data loaded: {df.shape}")
        return df
    
    def analyze_data(self, df):
        """
        Perform comprehensive data analysis.
        
        Args:
            df (pd.DataFrame): Dataset to analyze
        """
        print("\n" + "=" * 60)
        print("DATA ANALYSIS")
        print("=" * 60)
        
        # Basic info
        print(f"\n1. Dataset Shape: {df.shape}")
        print(f"   Rows: {df.shape[0]}")
        print(f"   Columns: {df.shape[1]}")
        
        # Missing values
        print(f"\n2. Missing Values:")
        missing = df.isnull().sum()
        if missing.sum() == 0:
            print("   ✓ No missing values found")
        else:
            print(missing[missing > 0])
        
        # Duplicates
        duplicates = df.duplicated().sum()
        print(f"\n3. Duplicate Rows: {duplicates}")
        if duplicates == 0:
            print("   ✓ No duplicates found")
        
        # Data types
        print(f"\n4. Data Types:")
        print(df.dtypes)
        
        # Target distribution
        print(f"\n5. Target Distribution:")
        target_counts = df['Purchased'].value_counts()
        print(f"   Class 0 (No Purchase): {target_counts[0]} ({target_counts[0]/len(df)*100:.2f}%)")
        print(f"   Class 1 (Purchase): {target_counts[1]} ({target_counts[1]/len(df)*100:.2f}%)")
        
        # Statistical summary
        print(f"\n6. Statistical Summary:")
        print(df.describe())
        
        return {
            'shape': df.shape,
            'missing_values': missing.sum(),
            'duplicates': duplicates,
            'target_distribution': target_counts.to_dict()
        }
    
    def handle_missing_values(self, df):
        """
        Handle missing values in dataset.
        
        Args:
            df (pd.DataFrame): Dataset
            
        Returns:
            pd.DataFrame: Dataset with handled missing values
        """
        print("\nHandling missing values...")
        
        # Numerical columns: fill with median
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        for col in numerical_cols:
            if df[col].isnull().sum() > 0:
                df[col].fillna(df[col].median(), inplace=True)
                print(f"  ✓ Filled {col} with median")
        
        # Categorical columns: fill with mode
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if df[col].isnull().sum() > 0:
                df[col].fillna(df[col].mode()[0], inplace=True)
                print(f"  ✓ Filled {col} with mode")
        
        print("✓ Missing values handled")
        return df
    
    def remove_duplicates(self, df):
        """
        Remove duplicate rows.
        
        Args:
            df (pd.DataFrame): Dataset
            
        Returns:
            pd.DataFrame: Dataset without duplicates
        """
        before = len(df)
        df = df.drop_duplicates()
        after = len(df)
        removed = before - after
        
        if removed > 0:
            print(f"✓ Removed {removed} duplicate rows")
        else:
            print("✓ No duplicates to remove")
        
        return df
    
    def encode_categorical_features(self, df, method='label'):
        """
        Encode categorical features.
        
        Args:
            df (pd.DataFrame): Dataset
            method (str): 'label' or 'onehot'
            
        Returns:
            pd.DataFrame: Dataset with encoded features
        """
        print(f"\nEncoding categorical features using {method} encoding...")
        
        categorical_cols = ['Gender', 'Education', 'Occupation', 
                          'MaritalStatus', 'CustomerSegment']
        
        if method == 'label':
            for col in categorical_cols:
                if col in df.columns:
                    le = LabelEncoder()
                    df[col] = le.fit_transform(df[col])
                    self.label_encoders[col] = le
                    print(f"  ✓ Label encoded: {col}")
        
        elif method == 'onehot':
            # One-hot encoding for selected features
            df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
            print(f"  ✓ One-hot encoded {len(categorical_cols)} columns")
        
        print("✓ Categorical encoding completed")
        return df
    
    def scale_features(self, X_train, X_test):
        """
        Scale numerical features using StandardScaler.
        
        Args:
            X_train: Training features
            X_test: Testing features
            
        Returns:
            tuple: Scaled training and testing features
        """
        print("\nScaling features...")
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print("✓ Features scaled using StandardScaler")
        return X_train_scaled, X_test_scaled
    
    def select_features(self, X_train, y_train, k=10, method='f_classif'):
        """
        Select top k features using statistical tests.
        
        Args:
            X_train: Training features
            y_train: Training target
            k (int): Number of features to select
            method (str): Selection method
            
        Returns:
            SelectKBest: Feature selector
        """
        print(f"\nSelecting top {k} features using {method}...")
        
        if method == 'f_classif':
            selector = SelectKBest(f_classif, k=min(k, X_train.shape[1]))
        else:
            selector = SelectKBest(chi2, k=min(k, X_train.shape[1]))
        
        selector.fit(X_train, y_train)
        self.feature_selector = selector
        
        # Get feature scores
        scores = selector.scores_
        selected_features = selector.get_support(indices=True)
        
        print(f"✓ Selected {len(selected_features)} features")
        
        return selector, scores
    
    def split_data(self, df, target_col='Purchased'):
        """
        Split data into train and test sets.
        
        Args:
            df (pd.DataFrame): Dataset
            target_col (str): Target column name
            
        Returns:
            tuple: X_train, X_test, y_train, y_test
        """
        print("\nSplitting data into train and test sets...")
        
        X = df.drop(target_col, axis=1)
        y = df[target_col]
        
        self.feature_names = X.columns.tolist()
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )
        
        print(f"✓ Training set: {X_train.shape}")
        print(f"✓ Testing set: {X_test.shape}")
        print(f"✓ Train target distribution: {y_train.value_counts().to_dict()}")
        print(f"✓ Test target distribution: {y_test.value_counts().to_dict()}")
        
        return X_train, X_test, y_train, y_test
    
    def preprocess_pipeline(self, filepath='data/customer_data.csv', 
                           encoding_method='label', apply_scaling=True):
        """
        Complete preprocessing pipeline.
        
        Args:
            filepath (str): Path to data file
            encoding_method (str): Encoding method
            apply_scaling (bool): Whether to scale features
            
        Returns:
            dict: Preprocessed data and metadata
        """
        print("\n" + "=" * 60)
        print("DATA PREPROCESSING PIPELINE")
        print("=" * 60)
        
        # Load data
        df = self.load_data(filepath)
        
        # Analyze data
        analysis = self.analyze_data(df)
        
        # Handle missing values
        df = self.handle_missing_values(df)
        
        # Remove duplicates
        df = self.remove_duplicates(df)
        
        # Encode categorical features
        df = self.encode_categorical_features(df, method=encoding_method)
        
        # Split data
        X_train, X_test, y_train, y_test = self.split_data(df)
        
        # Scale features
        if apply_scaling:
            X_train_scaled, X_test_scaled = self.scale_features(X_train, X_test)
            X_train = pd.DataFrame(X_train_scaled, columns=self.feature_names)
            X_test = pd.DataFrame(X_test_scaled, columns=self.feature_names)
        
        print("\n" + "=" * 60)
        print("✓ PREPROCESSING COMPLETED")
        print("=" * 60)
        
        return {
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
            'feature_names': self.feature_names,
            'analysis': analysis,
            'preprocessor': self
        }
    
    def save_preprocessor(self, filename='models/preprocessor.pkl'):
        """
        Save preprocessor objects.
        
        Args:
            filename (str): Output filename
        """
        preprocessor_data = {
            'label_encoders': self.label_encoders,
            'scaler': self.scaler,
            'feature_names': self.feature_names
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(preprocessor_data, f)
        
        print(f"✓ Preprocessor saved to {filename}")
    
    def load_preprocessor(self, filename='models/preprocessor.pkl'):
        """
        Load preprocessor objects.
        
        Args:
            filename (str): Input filename
        """
        with open(filename, 'rb') as f:
            preprocessor_data = pickle.load(f)
        
        self.label_encoders = preprocessor_data['label_encoders']
        self.scaler = preprocessor_data['scaler']
        self.feature_names = preprocessor_data['feature_names']
        
        print(f"✓ Preprocessor loaded from {filename}")


def main():
    """Main function for preprocessing."""
    # Initialize preprocessor
    preprocessor = DataPreprocessor(test_size=0.2, random_state=42)
    
    # Run preprocessing pipeline
    data = preprocessor.preprocess_pipeline(
        filepath='data/customer_data.csv',
        encoding_method='label',
        apply_scaling=True
    )
    
    # Save preprocessor
    preprocessor.save_preprocessor()
    
    return data


if __name__ == "__main__":
    main()
