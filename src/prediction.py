"""
Prediction Module
=================
Real-time prediction system for customer purchase probability.
"""

import pandas as pd
import numpy as np
import pickle
import warnings
warnings.filterwarnings('ignore')


class PredictionSystem:
    """Real-time prediction system."""
    
    def __init__(self, model_path='models/best_model.pkl', 
                 preprocessor_path='models/preprocessor.pkl'):
        """
        Initialize PredictionSystem.
        
        Args:
            model_path (str): Path to trained model
            preprocessor_path (str): Path to preprocessor
        """
        self.model_path = model_path
        self.preprocessor_path = preprocessor_path
        self.model = None
        self.preprocessor = None
        
    def load_model(self):
        """Load trained model."""
        try:
            with open(self.model_path, 'rb') as f:
                self.model = pickle.load(f)
            print(f"✓ Model loaded: {self.model_path}")
            return True
        except Exception as e:
            print(f"✗ Error loading model: {e}")
            return False
    
    def load_preprocessor(self):
        """Load preprocessor."""
        try:
            with open(self.preprocessor_path, 'rb') as f:
                self.preprocessor = pickle.load(f)
            print(f"✓ Preprocessor loaded: {self.preprocessor_path}")
            return True
        except Exception as e:
            print(f"✗ Error loading preprocessor: {e}")
            return False
    
    def preprocess_input(self, input_data):
        """
        Preprocess input data for prediction.
        
        Args:
            input_data (dict): Input features
            
        Returns:
            np.array: Preprocessed features
        """
        # Create DataFrame from input
        df = pd.DataFrame([input_data])
        
        # Apply label encoding if preprocessor available
        if self.preprocessor:
            label_encoders = self.preprocessor['label_encoders']
            
            for col, encoder in label_encoders.items():
                if col in df.columns:
                    try:
                        df[col] = encoder.transform(df[col])
                    except:
                        # Handle unseen labels
                        df[col] = 0
            
            # Apply scaling
            scaler = self.preprocessor['scaler']
            feature_names = self.preprocessor['feature_names']
            
            # Ensure all features are present
            for feature in feature_names:
                if feature not in df.columns:
                    df[feature] = 0
            
            # Select and order features
            df = df[feature_names]
            
            # Scale features
            df_scaled = scaler.transform(df)
            
            return df_scaled
        else:
            return df.values
    
    def predict(self, input_data):
        """
        Make prediction for input data.
        
        Args:
            input_data (dict): Input features
            
        Returns:
            dict: Prediction results
        """
        if self.model is None:
            self.load_model()
        
        if self.preprocessor is None:
            self.load_preprocessor()
        
        # Preprocess input
        X = self.preprocess_input(input_data)
        
        # Make prediction
        prediction = self.model.predict(X)[0]
        
        # Get prediction probability
        try:
            prediction_proba = self.model.predict_proba(X)[0]
            probability = prediction_proba[1]  # Probability of purchase
            confidence = max(prediction_proba)
        except:
            probability = None
            confidence = None
        
        # Interpret result
        if prediction == 1:
            result = "Likely to Purchase"
            recommendation = "High priority customer. Recommended for targeted marketing."
        else:
            result = "Not Likely to Purchase"
            recommendation = "Low priority. Consider nurturing strategies."
        
        return {
            'prediction': int(prediction),
            'result': result,
            'probability': probability,
            'confidence': confidence,
            'recommendation': recommendation
        }
    
    def predict_batch(self, input_df):
        """
        Make predictions for batch of data.
        
        Args:
            input_df (pd.DataFrame): Input features
            
        Returns:
            pd.DataFrame: Predictions with probabilities
        """
        if self.model is None:
            self.load_model()
        
        if self.preprocessor is None:
            self.load_preprocessor()
        
        predictions = []
        
        for idx, row in input_df.iterrows():
            input_data = row.to_dict()
            pred_result = self.predict(input_data)
            predictions.append(pred_result)
        
        result_df = pd.DataFrame(predictions)
        result_df = pd.concat([input_df.reset_index(drop=True), result_df], axis=1)
        
        return result_df
    
    def explain_prediction(self, input_data, feature_importance=None):
        """
        Explain prediction with feature importance.
        
        Args:
            input_data (dict): Input features
            feature_importance (dict): Feature importance scores
            
        Returns:
            dict: Explanation
        """
        prediction_result = self.predict(input_data)
        
        explanation = {
            'prediction': prediction_result,
            'input_features': input_data,
            'key_factors': []
        }
        
        # If feature importance available, identify key factors
        if feature_importance:
            sorted_features = sorted(
                feature_importance.items(), 
                key=lambda x: x[1], 
                reverse=True
            )
            
            top_features = sorted_features[:5]
            
            for feature, importance in top_features:
                if feature in input_data:
                    explanation['key_factors'].append({
                        'feature': feature,
                        'value': input_data[feature],
                        'importance': importance
                    })
        
        return explanation
    
    def get_feature_ranges(self):
        """
        Get expected feature ranges for input validation.
        
        Returns:
            dict: Feature ranges
        """
        return {
            'Age': {'min': 18, 'max': 75, 'type': 'int'},
            'Gender': {'values': ['Male', 'Female'], 'type': 'categorical'},
            'Income': {'min': 20000, 'max': 200000, 'type': 'float'},
            'Education': {'values': ['High School', 'Bachelor', 'Master', 'PhD'], 
                         'type': 'categorical'},
            'Occupation': {'values': ['Student', 'Employee', 'Self-Employed', 
                                     'Business', 'Professional', 'Retired'], 
                          'type': 'categorical'},
            'MaritalStatus': {'values': ['Single', 'Married', 'Divorced'], 
                            'type': 'categorical'},
            'MonthlySpending': {'min': 100, 'max': 8000, 'type': 'float'},
            'ProductInterestScore': {'min': 1, 'max': 10, 'type': 'float'},
            'WebsiteVisits': {'min': 1, 'max': 50, 'type': 'int'},
            'PreviousPurchases': {'min': 0, 'max': 20, 'type': 'int'},
            'CustomerSegment': {'values': ['Budget', 'Standard', 'Premium', 'VIP'], 
                               'type': 'categorical'}
        }
    
    def validate_input(self, input_data):
        """
        Validate input data.
        
        Args:
            input_data (dict): Input features
            
        Returns:
            tuple: (is_valid, error_messages)
        """
        feature_ranges = self.get_feature_ranges()
        errors = []
        
        for feature, value in input_data.items():
            if feature not in feature_ranges:
                continue
            
            feature_spec = feature_ranges[feature]
            
            if feature_spec['type'] in ['int', 'float']:
                if value < feature_spec['min'] or value > feature_spec['max']:
                    errors.append(
                        f"{feature} must be between {feature_spec['min']} "
                        f"and {feature_spec['max']}"
                    )
            elif feature_spec['type'] == 'categorical':
                if value not in feature_spec['values']:
                    errors.append(
                        f"{feature} must be one of {feature_spec['values']}"
                    )
        
        return len(errors) == 0, errors


def main():
    """Main function for prediction system testing."""
    print("=" * 60)
    print("PREDICTION SYSTEM TEST")
    print("=" * 60)
    
    # Initialize prediction system
    predictor = PredictionSystem()
    
    # Test case 1: High probability customer
    print("\n" + "=" * 60)
    print("TEST CASE 1: High Value Customer")
    print("=" * 60)
    
    test_input_1 = {
        'Age': 35,
        'Gender': 'Male',
        'Income': 95000,
        'Education': 'Master',
        'Occupation': 'Professional',
        'MaritalStatus': 'Married',
        'MonthlySpending': 4500,
        'ProductInterestScore': 8.5,
        'WebsiteVisits': 25,
        'PreviousPurchases': 12,
        'CustomerSegment': 'Premium'
    }
    
    result_1 = predictor.predict(test_input_1)
    
    print("\nInput Features:")
    for key, value in test_input_1.items():
        print(f"  {key}: {value}")
    
    print("\nPrediction Results:")
    print(f"  Prediction: {result_1['result']}")
    if result_1['probability']:
        print(f"  Purchase Probability: {result_1['probability']:.2%}")
        print(f"  Confidence: {result_1['confidence']:.2%}")
    print(f"  Recommendation: {result_1['recommendation']}")
    
    # Test case 2: Low probability customer
    print("\n" + "=" * 60)
    print("TEST CASE 2: Budget Customer")
    print("=" * 60)
    
    test_input_2 = {
        'Age': 22,
        'Gender': 'Female',
        'Income': 28000,
        'Education': 'High School',
        'Occupation': 'Student',
        'MaritalStatus': 'Single',
        'MonthlySpending': 450,
        'ProductInterestScore': 3.2,
        'WebsiteVisits': 5,
        'PreviousPurchases': 1,
        'CustomerSegment': 'Budget'
    }
    
    result_2 = predictor.predict(test_input_2)
    
    print("\nInput Features:")
    for key, value in test_input_2.items():
        print(f"  {key}: {value}")
    
    print("\nPrediction Results:")
    print(f"  Prediction: {result_2['result']}")
    if result_2['probability']:
        print(f"  Purchase Probability: {result_2['probability']:.2%}")
        print(f"  Confidence: {result_2['confidence']:.2%}")
    print(f"  Recommendation: {result_2['recommendation']}")
    
    print("\n" + "=" * 60)
    print("✓ PREDICTION SYSTEM TEST COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
