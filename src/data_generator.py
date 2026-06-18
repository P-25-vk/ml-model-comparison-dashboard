"""
Data Generator Module
=====================
Generates realistic customer purchase prediction dataset with 5000+ samples.
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os

class DataGenerator:
    """Generate realistic customer purchase prediction dataset."""
    
    def __init__(self, n_samples=5000, random_state=42):
        """
        Initialize DataGenerator.
        
        Args:
            n_samples (int): Number of samples to generate
            random_state (int): Random seed for reproducibility
        """
        self.n_samples = n_samples
        self.random_state = random_state
        np.random.seed(random_state)
    
    def generate_dataset(self):
        """
        Generate complete dataset with realistic correlations.
        
        Returns:
            pd.DataFrame: Generated dataset
        """
        print(f"Generating {self.n_samples} samples...")
        
        # Age: 18-75 years (normal distribution centered around 40)
        age = np.random.normal(40, 15, self.n_samples).astype(int)
        age = np.clip(age, 18, 75)
        
        # Gender: Male/Female
        gender = np.random.choice(['Male', 'Female'], self.n_samples, p=[0.52, 0.48])
        
        # Income: $20k-$200k (correlated with age and education)
        base_income = np.random.gamma(2, 20000, self.n_samples)
        income = base_income + (age - 18) * 1000
        income = np.clip(income, 20000, 200000)
        
        # Education: High correlation with income
        education_levels = ['High School', 'Bachelor', 'Master', 'PhD']
        education_probs = self._get_education_probs(income)
        education = [np.random.choice(education_levels, p=prob) 
                     for prob in education_probs]
        
        # Occupation
        occupations = ['Student', 'Employee', 'Self-Employed', 'Business', 
                      'Professional', 'Retired']
        occupation = self._get_occupation(age, education)
        
        # Marital Status
        marital_status = self._get_marital_status(age)
        
        # Monthly Spending: Correlated with income
        monthly_spending = income * np.random.uniform(0.15, 0.4, self.n_samples) / 12
        monthly_spending = np.clip(monthly_spending, 100, 8000)
        
        # Product Interest Score: 1-10
        product_interest = np.random.beta(2, 2, self.n_samples) * 9 + 1
        
        # Website Visits: Correlated with product interest
        website_visits = (product_interest * np.random.uniform(2, 5, self.n_samples)).astype(int)
        website_visits = np.clip(website_visits, 1, 50)
        
        # Previous Purchases: Correlated with website visits and spending
        previous_purchases = (monthly_spending / 500 * 
                            np.random.uniform(0.5, 2, self.n_samples)).astype(int)
        previous_purchases = np.clip(previous_purchases, 0, 20)
        
        # Customer Segment
        customer_segment = self._get_customer_segment(income, monthly_spending)
        
        # Target Variable: Purchased (0 or 1)
        # Higher probability based on: income, spending, interest, visits, previous purchases
        purchase_probability = self._calculate_purchase_probability(
            income, monthly_spending, product_interest, 
            website_visits, previous_purchases, age
        )
        purchased = (np.random.random(self.n_samples) < purchase_probability).astype(int)
        
        # Create DataFrame
        df = pd.DataFrame({
            'Age': age,
            'Gender': gender,
            'Income': income.round(2),
            'Education': education,
            'Occupation': occupation,
            'MaritalStatus': marital_status,
            'MonthlySpending': monthly_spending.round(2),
            'ProductInterestScore': product_interest.round(2),
            'WebsiteVisits': website_visits,
            'PreviousPurchases': previous_purchases,
            'CustomerSegment': customer_segment,
            'Purchased': purchased
        })
        
        print(f"✓ Dataset generated successfully with {len(df)} samples")
        print(f"✓ Purchase rate: {(purchased.sum() / len(purchased) * 100):.2f}%")
        
        return df
    
    def _get_education_probs(self, income):
        """Calculate education probabilities based on income."""
        probs = []
        for inc in income:
            if inc < 40000:
                probs.append([0.60, 0.30, 0.08, 0.02])
            elif inc < 70000:
                probs.append([0.25, 0.50, 0.20, 0.05])
            elif inc < 120000:
                probs.append([0.10, 0.35, 0.45, 0.10])
            else:
                probs.append([0.05, 0.20, 0.50, 0.25])
        return probs
    
    def _get_occupation(self, age, education):
        """Determine occupation based on age and education."""
        occupation = []
        for a, e in zip(age, education):
            if a < 25:
                occupation.append(np.random.choice(['Student', 'Employee'], p=[0.7, 0.3]))
            elif a < 35:
                occupation.append(np.random.choice(['Employee', 'Self-Employed', 'Professional'], 
                                                   p=[0.6, 0.2, 0.2]))
            elif a < 50:
                occupation.append(np.random.choice(['Employee', 'Self-Employed', 'Business', 'Professional'], 
                                                   p=[0.4, 0.3, 0.15, 0.15]))
            elif a < 65:
                occupation.append(np.random.choice(['Employee', 'Business', 'Professional', 'Self-Employed'], 
                                                   p=[0.35, 0.30, 0.20, 0.15]))
            else:
                occupation.append(np.random.choice(['Retired', 'Business', 'Self-Employed'], 
                                                   p=[0.70, 0.15, 0.15]))
        return occupation
    
    def _get_marital_status(self, age):
        """Determine marital status based on age."""
        marital = []
        for a in age:
            if a < 25:
                marital.append(np.random.choice(['Single', 'Married'], p=[0.85, 0.15]))
            elif a < 35:
                marital.append(np.random.choice(['Single', 'Married'], p=[0.40, 0.60]))
            elif a < 50:
                marital.append(np.random.choice(['Married', 'Single', 'Divorced'], 
                                               p=[0.70, 0.20, 0.10]))
            else:
                marital.append(np.random.choice(['Married', 'Divorced', 'Single'], 
                                               p=[0.60, 0.25, 0.15]))
        return marital
    
    def _get_customer_segment(self, income, spending):
        """Classify customers into segments."""
        segments = []
        for inc, spend in zip(income, spending):
            if inc < 40000 and spend < 1000:
                segments.append('Budget')
            elif inc < 70000 and spend < 2500:
                segments.append('Standard')
            elif inc < 120000 and spend < 5000:
                segments.append('Premium')
            else:
                segments.append('VIP')
        return segments
    
    def _calculate_purchase_probability(self, income, spending, interest, 
                                       visits, previous, age):
        """Calculate purchase probability based on multiple factors."""
        # Normalize features
        income_norm = (income - income.min()) / (income.max() - income.min())
        spending_norm = (spending - spending.min()) / (spending.max() - spending.min())
        interest_norm = (interest - interest.min()) / (interest.max() - interest.min())
        visits_norm = (visits - visits.min()) / (visits.max() - visits.min())
        previous_norm = (previous - previous.min()) / (previous.max() - previous.min() + 1e-10)
        
        # Age factor (peak purchasing power around 35-50)
        age_factor = 1 - np.abs(age - 42.5) / 57.5
        
        # Weighted combination
        probability = (
            0.15 * income_norm +
            0.25 * spending_norm +
            0.20 * interest_norm +
            0.15 * visits_norm +
            0.15 * previous_norm +
            0.10 * age_factor
        )
        
        # Add some randomness
        probability = probability * np.random.uniform(0.8, 1.2, len(probability))
        probability = np.clip(probability, 0.05, 0.95)
        
        return probability
    
    def save_dataset(self, df, filename='customer_data.csv'):
        """
        Save dataset to CSV file.
        
        Args:
            df (pd.DataFrame): Dataset to save
            filename (str): Output filename
        """
        filepath = os.path.join('data', filename)
        df.to_csv(filepath, index=False)
        print(f"✓ Dataset saved to {filepath}")
        return filepath


def main():
    """Main function to generate and save dataset."""
    print("=" * 60)
    print("CUSTOMER PURCHASE PREDICTION DATASET GENERATOR")
    print("=" * 60)
    
    # Generate dataset
    generator = DataGenerator(n_samples=5000, random_state=42)
    df = generator.generate_dataset()
    
    # Display basic info
    print("\n" + "=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)
    print(f"Shape: {df.shape}")
    print(f"\nFirst 5 rows:")
    print(df.head())
    print(f"\nData Types:")
    print(df.dtypes)
    
    # Save dataset
    generator.save_dataset(df)
    
    print("\n" + "=" * 60)
    print("✓ DATA GENERATION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
