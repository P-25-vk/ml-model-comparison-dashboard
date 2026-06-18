"""
Visualization Module
====================
Generate comprehensive visualizations for data analysis and model performance.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)


class DataVisualizer:
    """Comprehensive data visualization."""
    
    def __init__(self, save_dir='graphs'):
        """
        Initialize DataVisualizer.
        
        Args:
            save_dir (str): Directory to save plots
        """
        self.save_dir = save_dir
    
    def plot_target_distribution(self, df, save_path='graphs/target_distribution.png'):
        """
        Plot target variable distribution.
        
        Args:
            df (pd.DataFrame): Dataset
            save_path (str): Path to save plot
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Count plot
        target_counts = df['Purchased'].value_counts()
        axes[0].bar(target_counts.index, target_counts.values, 
                   color=['#FF6B6B', '#4ECDC4'], alpha=0.8)
        axes[0].set_xlabel('Purchased', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Count', fontsize=12, fontweight='bold')
        axes[0].set_title('Target Distribution - Count', fontsize=14, fontweight='bold')
        axes[0].set_xticks([0, 1])
        axes[0].set_xticklabels(['No Purchase', 'Purchase'])
        
        # Add value labels
        for i, v in enumerate(target_counts.values):
            axes[0].text(i, v + 50, str(v), ha='center', fontweight='bold')
        
        # Pie chart
        colors = ['#FF6B6B', '#4ECDC4']
        axes[1].pie(target_counts.values, labels=['No Purchase', 'Purchase'], 
                   autopct='%1.1f%%', colors=colors, startangle=90)
        axes[1].set_title('Target Distribution - Percentage', 
                         fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Target distribution plot saved: {save_path}")
    
    def plot_age_distribution(self, df, save_path='graphs/age_distribution.png'):
        """
        Plot age distribution.
        
        Args:
            df (pd.DataFrame): Dataset
            save_path (str): Path to save plot
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Histogram
        axes[0].hist(df['Age'], bins=30, color='#6C5CE7', alpha=0.7, edgecolor='black')
        axes[0].set_xlabel('Age', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Frequency', fontsize=12, fontweight='bold')
        axes[0].set_title('Age Distribution', fontsize=14, fontweight='bold')
        axes[0].axvline(df['Age'].mean(), color='red', linestyle='--', 
                       linewidth=2, label=f'Mean: {df["Age"].mean():.1f}')
        axes[0].legend()
        
        # Box plot by target
        purchase_data = [df[df['Purchased'] == 0]['Age'], 
                        df[df['Purchased'] == 1]['Age']]
        bp = axes[1].boxplot(purchase_data, labels=['No Purchase', 'Purchase'],
                            patch_artist=True)
        
        colors = ['#FF6B6B', '#4ECDC4']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        axes[1].set_ylabel('Age', fontsize=12, fontweight='bold')
        axes[1].set_title('Age Distribution by Purchase', 
                         fontsize=14, fontweight='bold')
        axes[1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Age distribution plot saved: {save_path}")
    
    def plot_income_distribution(self, df, save_path='graphs/income_distribution.png'):
        """
        Plot income distribution.
        
        Args:
            df (pd.DataFrame): Dataset
            save_path (str): Path to save plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Histogram
        axes[0, 0].hist(df['Income'], bins=40, color='#00B894', 
                       alpha=0.7, edgecolor='black')
        axes[0, 0].set_xlabel('Income', fontsize=12, fontweight='bold')
        axes[0, 0].set_ylabel('Frequency', fontsize=12, fontweight='bold')
        axes[0, 0].set_title('Income Distribution', fontsize=14, fontweight='bold')
        
        # Box plot by target
        purchase_data = [df[df['Purchased'] == 0]['Income'], 
                        df[df['Purchased'] == 1]['Income']]
        bp = axes[0, 1].boxplot(purchase_data, labels=['No Purchase', 'Purchase'],
                               patch_artist=True)
        colors = ['#FF6B6B', '#4ECDC4']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        axes[0, 1].set_ylabel('Income', fontsize=12, fontweight='bold')
        axes[0, 1].set_title('Income by Purchase', fontsize=14, fontweight='bold')
        
        # Violin plot by education
        education_order = ['High School', 'Bachelor', 'Master', 'PhD']
        if 'Education' in df.columns:
            # For encoded data
            if df['Education'].dtype in [np.int32, np.int64]:
                axes[1, 0].scatter(df['Education'], df['Income'], 
                                  alpha=0.5, color='#6C5CE7')
                axes[1, 0].set_xlabel('Education (Encoded)', 
                                     fontsize=12, fontweight='bold')
            else:
                for edu in education_order:
                    if edu in df['Education'].values:
                        data = df[df['Education'] == edu]['Income']
                        axes[1, 0].violinplot([data], positions=[education_order.index(edu)],
                                             showmeans=True, showmedians=True)
                axes[1, 0].set_xticks(range(len(education_order)))
                axes[1, 0].set_xticklabels(education_order, rotation=45)
        
        axes[1, 0].set_ylabel('Income', fontsize=12, fontweight='bold')
        axes[1, 0].set_title('Income by Education', fontsize=14, fontweight='bold')
        
        # Scatter: Income vs MonthlySpending
        scatter = axes[1, 1].scatter(df['Income'], df['MonthlySpending'], 
                                    c=df['Purchased'], cmap='RdYlGn', 
                                    alpha=0.6, s=30)
        axes[1, 1].set_xlabel('Income', fontsize=12, fontweight='bold')
        axes[1, 1].set_ylabel('Monthly Spending', fontsize=12, fontweight='bold')
        axes[1, 1].set_title('Income vs Monthly Spending', 
                            fontsize=14, fontweight='bold')
        plt.colorbar(scatter, ax=axes[1, 1], label='Purchased')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Income distribution plot saved: {save_path}")
    
    def plot_correlation_heatmap(self, df, save_path='graphs/correlation_heatmap.png'):
        """
        Plot correlation heatmap.
        
        Args:
            df (pd.DataFrame): Dataset
            save_path (str): Path to save plot
        """
        # Select numerical columns
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        corr_matrix = df[numerical_cols].corr()
        
        plt.figure(figsize=(14, 12))
        
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        
        sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', 
                   cmap='coolwarm', center=0, square=True,
                   linewidths=1, cbar_kws={'label': 'Correlation'})
        
        plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Correlation heatmap saved: {save_path}")
    
    def plot_feature_importance(self, feature_importance, 
                               save_path='graphs/feature_importance.png'):
        """
        Plot feature importance.
        
        Args:
            feature_importance (dict): Feature importance scores
            save_path (str): Path to save plot
        """
        # Sort features by importance
        sorted_features = sorted(feature_importance.items(), 
                               key=lambda x: x[1], reverse=True)
        
        features = [f[0] for f in sorted_features[:15]]  # Top 15
        importances = [f[1] for f in sorted_features[:15]]
        
        plt.figure(figsize=(12, 8))
        
        colors = plt.cm.viridis(np.linspace(0, 1, len(features)))
        bars = plt.barh(features, importances, color=colors, alpha=0.8)
        
        plt.xlabel('Importance Score', fontsize=12, fontweight='bold')
        plt.ylabel('Features', fontsize=12, fontweight='bold')
        plt.title('Top 15 Feature Importance', fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        
        # Add value labels
        for bar in bars:
            width = bar.get_width()
            plt.text(width, bar.get_y() + bar.get_height()/2, 
                    f'{width:.4f}', ha='left', va='center', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Feature importance plot saved: {save_path}")
    
    def plot_cross_validation_scores(self, cv_results, 
                                     save_path='graphs/cv_scores.png'):
        """
        Plot cross-validation scores.
        
        Args:
            cv_results (dict): Cross-validation results
            save_path (str): Path to save plot
        """
        models = list(cv_results.keys())
        mean_scores = [cv_results[m]['mean_score'] for m in models]
        std_scores = [cv_results[m]['std_score'] for m in models]
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Bar plot with error bars
        colors = plt.cm.Set3(np.linspace(0, 1, len(models)))
        bars = axes[0].bar(models, mean_scores, yerr=std_scores, 
                          capsize=5, color=colors, alpha=0.8, 
                          edgecolor='black', linewidth=1.5)
        
        axes[0].set_xlabel('Models', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('CV Score', fontsize=12, fontweight='bold')
        axes[0].set_title('Cross-Validation Scores (Mean ± Std)', 
                         fontsize=14, fontweight='bold')
        axes[0].tick_params(axis='x', rotation=45)
        axes[0].grid(axis='y', alpha=0.3)
        axes[0].set_ylim([0, 1.1])
        
        # Add value labels
        for bar, score in zip(bars, mean_scores):
            height = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width()/2., height,
                        f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # Box plot of fold scores
        fold_scores = [cv_results[m]['scores'] for m in models]
        bp = axes[1].boxplot(fold_scores, labels=models, patch_artist=True)
        
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.8)
        
        axes[1].set_xlabel('Models', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('CV Score', fontsize=12, fontweight='bold')
        axes[1].set_title('Cross-Validation Score Distribution', 
                         fontsize=14, fontweight='bold')
        axes[1].tick_params(axis='x', rotation=45)
        axes[1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ CV scores plot saved: {save_path}")
    
    def create_interactive_dashboard(self, df, save_path='graphs/interactive_dashboard.html'):
        """
        Create interactive Plotly dashboard.
        
        Args:
            df (pd.DataFrame): Dataset
            save_path (str): Path to save HTML file
        """
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Age Distribution', 'Income by Purchase Status',
                          'Website Visits vs Purchases', 'Customer Segments'),
            specs=[[{'type': 'histogram'}, {'type': 'box'}],
                   [{'type': 'scatter'}, {'type': 'bar'}]]
        )
        
        # Age histogram
        fig.add_trace(
            go.Histogram(x=df['Age'], name='Age', marker_color='#6C5CE7'),
            row=1, col=1
        )
        
        # Income box plot
        for purchase in [0, 1]:
            fig.add_trace(
                go.Box(y=df[df['Purchased'] == purchase]['Income'],
                      name=f'Purchase: {purchase}',
                      marker_color='#FF6B6B' if purchase == 0 else '#4ECDC4'),
                row=1, col=2
            )
        
        # Website visits scatter
        fig.add_trace(
            go.Scatter(x=df['WebsiteVisits'], y=df['PreviousPurchases'],
                      mode='markers', name='Customers',
                      marker=dict(color=df['Purchased'], 
                                colorscale='RdYlGn', size=5)),
            row=2, col=1
        )
        
        # Customer segments (if not encoded)
        if df['CustomerSegment'].dtype == 'object':
            segment_counts = df['CustomerSegment'].value_counts()
            fig.add_trace(
                go.Bar(x=segment_counts.index, y=segment_counts.values,
                      name='Segments', marker_color='#00B894'),
                row=2, col=2
            )
        
        fig.update_layout(height=800, showlegend=True,
                         title_text="Customer Data Interactive Dashboard")
        
        fig.write_html(save_path)
        
        print(f"✓ Interactive dashboard saved: {save_path}")
    
    def generate_all_visualizations(self, df, cv_results=None, 
                                   feature_importance=None):
        """
        Generate all visualizations.
        
        Args:
            df (pd.DataFrame): Dataset
            cv_results (dict): Cross-validation results
            feature_importance (dict): Feature importance scores
        """
        print("\n" + "=" * 60)
        print("GENERATING VISUALIZATIONS")
        print("=" * 60)
        
        self.plot_target_distribution(df)
        self.plot_age_distribution(df)
        self.plot_income_distribution(df)
        self.plot_correlation_heatmap(df)
        
        if feature_importance:
            self.plot_feature_importance(feature_importance)
        
        if cv_results:
            self.plot_cross_validation_scores(cv_results)
        
        # self.create_interactive_dashboard(df)
        
        print("\n" + "=" * 60)
        print("✓ ALL VISUALIZATIONS GENERATED")
        print("=" * 60)


def main():
    """Main function for visualization."""
    from data_generator import DataGenerator
    
    print("=" * 60)
    print("DATA VISUALIZATION")
    print("=" * 60)
    
    # Generate data
    generator = DataGenerator(n_samples=5000)
    df = generator.generate_dataset()
    
    # Create visualizer
    visualizer = DataVisualizer()
    
    # Generate sample feature importance
    feature_importance = {
        'Income': 0.18,
        'MonthlySpending': 0.22,
        'ProductInterestScore': 0.15,
        'WebsiteVisits': 0.12,
        'PreviousPurchases': 0.14,
        'Age': 0.08,
        'CustomerSegment': 0.11
    }
    
    # Generate visualizations
    visualizer.generate_all_visualizations(df, feature_importance=feature_importance)
    
    print("\n" + "=" * 60)
    print("✓ VISUALIZATION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
