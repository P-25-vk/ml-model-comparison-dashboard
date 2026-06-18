"""
Model Evaluation Module
========================
Comprehensive model evaluation with multiple metrics and visualizations.
"""

import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve, auc
)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


class ModelEvaluator:
    """Comprehensive model evaluation and comparison."""
    
    def __init__(self):
        """Initialize ModelEvaluator."""
        self.evaluation_results = {}
        self.confusion_matrices = {}
        
    def evaluate_model(self, model, model_name, X_test, y_test):
        """
        Evaluate a single model with comprehensive metrics.
        
        Args:
            model: Trained model
            model_name (str): Name of the model
            X_test: Testing features
            y_test: Testing target
            
        Returns:
            dict: Evaluation metrics
        """
        print(f"\nEvaluating {model_name}...")
        
        # Predictions
        y_pred = model.predict(X_test)
        
        # Probability predictions (if available)
        try:
            y_pred_proba = model.predict_proba(X_test)[:, 1]
        except:
            y_pred_proba = None
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='binary')
        recall = recall_score(y_test, y_pred, average='binary')
        f1 = f1_score(y_test, y_pred, average='binary')
        
        # ROC-AUC (if probability predictions available)
        if y_pred_proba is not None:
            roc_auc = roc_auc_score(y_test, y_pred_proba)
        else:
            roc_auc = None
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        
        # Store results
        results = {
            'model_name': model_name,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'confusion_matrix': cm,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'classification_report': classification_report(y_test, y_pred)
        }
        
        self.evaluation_results[model_name] = results
        self.confusion_matrices[model_name] = cm
        
        print(f"  ✓ Accuracy: {accuracy:.4f}")
        print(f"  ✓ Precision: {precision:.4f}")
        print(f"  ✓ Recall: {recall:.4f}")
        print(f"  ✓ F1-Score: {f1:.4f}")
        if roc_auc:
            print(f"  ✓ ROC-AUC: {roc_auc:.4f}")
        
        return results
    
    def evaluate_all_models(self, trained_models, X_test, y_test):
        """
        Evaluate all trained models.
        
        Args:
            trained_models (dict): Dictionary of trained models
            X_test: Testing features
            y_test: Testing target
            
        Returns:
            dict: Evaluation results for all models
        """
        print("\n" + "=" * 60)
        print("EVALUATING ALL MODELS")
        print("=" * 60)
        
        for model_name, model in trained_models.items():
            self.evaluate_model(model, model_name, X_test, y_test)
        
        print("\n" + "=" * 60)
        print("✓ EVALUATION COMPLETED")
        print("=" * 60)
        
        return self.evaluation_results
    
    def get_evaluation_summary(self):
        """
        Get summary DataFrame of all evaluation metrics.
        
        Returns:
            pd.DataFrame: Evaluation summary
        """
        summary_data = []
        
        for model_name, results in self.evaluation_results.items():
            summary_data.append({
                'Model': model_name,
                'Accuracy': results['accuracy'],
                'Precision': results['precision'],
                'Recall': results['recall'],
                'F1-Score': results['f1_score'],
                'ROC-AUC': results['roc_auc'] if results['roc_auc'] else 0
            })
        
        df = pd.DataFrame(summary_data)
        df = df.sort_values('Accuracy', ascending=False)
        
        return df
    
    def display_classification_reports(self):
        """Display detailed classification reports for all models."""
        print("\n" + "=" * 60)
        print("CLASSIFICATION REPORTS")
        print("=" * 60)
        
        for model_name, results in self.evaluation_results.items():
            print(f"\n{model_name}:")
            print("-" * 60)
            print(results['classification_report'])
    
    def plot_confusion_matrices(self, save_path='graphs/confusion_matrices.png'):
        """
        Plot confusion matrices for all models.
        
        Args:
            save_path (str): Path to save the plot
        """
        n_models = len(self.confusion_matrices)
        
        if n_models == 0:
            print("No models to plot")
            return
        
        # Calculate grid dimensions
        n_cols = 3
        n_rows = (n_models + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
        axes = axes.flatten() if n_models > 1 else [axes]
        
        for idx, (model_name, cm) in enumerate(self.confusion_matrices.items()):
            ax = axes[idx]
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                       cbar_kws={'label': 'Count'})
            ax.set_title(f'{model_name}\nConfusion Matrix', fontsize=12, fontweight='bold')
            ax.set_xlabel('Predicted Label')
            ax.set_ylabel('True Label')
        
        # Hide unused subplots
        for idx in range(n_models, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Confusion matrices saved: {save_path}")
    
    def plot_roc_curves(self, X_test, y_test, trained_models, 
                       save_path='graphs/roc_curves.png'):
        """
        Plot ROC curves for all models.
        
        Args:
            X_test: Testing features
            y_test: Testing target
            trained_models (dict): Dictionary of trained models
            save_path (str): Path to save the plot
        """
        plt.figure(figsize=(12, 8))
        
        for model_name, model in trained_models.items():
            try:
                y_pred_proba = model.predict_proba(X_test)[:, 1]
                fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
                roc_auc = auc(fpr, tpr)
                
                plt.plot(fpr, tpr, linewidth=2, 
                        label=f'{model_name} (AUC = {roc_auc:.3f})')
            except:
                continue
        
        plt.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
        plt.legend(loc='lower right', fontsize=10)
        plt.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ ROC curves saved: {save_path}")
    
    def plot_precision_recall_curves(self, X_test, y_test, trained_models,
                                     save_path='graphs/precision_recall_curves.png'):
        """
        Plot Precision-Recall curves for all models.
        
        Args:
            X_test: Testing features
            y_test: Testing target
            trained_models (dict): Dictionary of trained models
            save_path (str): Path to save the plot
        """
        plt.figure(figsize=(12, 8))
        
        for model_name, model in trained_models.items():
            try:
                y_pred_proba = model.predict_proba(X_test)[:, 1]
                precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
                pr_auc = auc(recall, precision)
                
                plt.plot(recall, precision, linewidth=2,
                        label=f'{model_name} (AUC = {pr_auc:.3f})')
            except:
                continue
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title('Precision-Recall Curves - Model Comparison', 
                 fontsize=14, fontweight='bold')
        plt.legend(loc='lower left', fontsize=10)
        plt.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Precision-Recall curves saved: {save_path}")
    
    def plot_model_comparison(self, save_path='graphs/model_comparison.png'):
        """
        Plot comprehensive model comparison chart.
        
        Args:
            save_path (str): Path to save the plot
        """
        summary_df = self.get_evaluation_summary()
        
        # Prepare data for plotting
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
        models = summary_df['Model'].tolist()
        
        fig, ax = plt.subplots(figsize=(14, 8))
        
        x = np.arange(len(models))
        width = 0.15
        
        for idx, metric in enumerate(metrics):
            values = summary_df[metric].tolist()
            ax.bar(x + idx * width, values, width, label=metric)
        
        ax.set_xlabel('Models', fontsize=12, fontweight='bold')
        ax.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x + width * 2)
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.legend(loc='lower right', fontsize=10)
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([0, 1.1])
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Model comparison chart saved: {save_path}")
    
    def save_evaluation_report(self, filename='reports/evaluation_report.csv'):
        """
        Save evaluation report to CSV.
        
        Args:
            filename (str): Output filename
        """
        summary_df = self.get_evaluation_summary()
        summary_df.to_csv(filename, index=False)
        print(f"✓ Evaluation report saved: {filename}")
    
    def get_best_model_recommendation(self):
        """
        Get best model recommendation based on multiple metrics.
        
        Returns:
            dict: Recommendation details
        """
        summary_df = self.get_evaluation_summary()
        
        best_accuracy_model = summary_df.loc[summary_df['Accuracy'].idxmax(), 'Model']
        best_f1_model = summary_df.loc[summary_df['F1-Score'].idxmax(), 'Model']
        best_roc_model = summary_df.loc[summary_df['ROC-AUC'].idxmax(), 'Model']
        
        recommendation = {
            'best_accuracy': {
                'model': best_accuracy_model,
                'score': summary_df.loc[summary_df['Accuracy'].idxmax(), 'Accuracy']
            },
            'best_f1': {
                'model': best_f1_model,
                'score': summary_df.loc[summary_df['F1-Score'].idxmax(), 'F1-Score']
            },
            'best_roc_auc': {
                'model': best_roc_model,
                'score': summary_df.loc[summary_df['ROC-AUC'].idxmax(), 'ROC-AUC']
            }
        }
        
        return recommendation


def main():
    """Main function for model evaluation."""
    from preprocessing import DataPreprocessor
    from model_training import ModelTrainer
    
    print("=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)
    
    # Load and preprocess data
    preprocessor = DataPreprocessor()
    data = preprocessor.preprocess_pipeline()
    
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    
    # Train models
    trainer = ModelTrainer(random_state=42)
    trainer.train_all_models(X_train, y_train, X_test, y_test)
    
    # Evaluate models
    evaluator = ModelEvaluator()
    evaluator.evaluate_all_models(trainer.trained_models, X_test, y_test)
    
    # Display results
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    summary_df = evaluator.get_evaluation_summary()
    print(summary_df.to_string(index=False))
    
    # Display classification reports
    evaluator.display_classification_reports()
    
    # Generate visualizations
    print("\n" + "=" * 60)
    print("GENERATING VISUALIZATIONS")
    print("=" * 60)
    
    evaluator.plot_confusion_matrices()
    evaluator.plot_roc_curves(X_test, y_test, trainer.trained_models)
    evaluator.plot_precision_recall_curves(X_test, y_test, trainer.trained_models)
    evaluator.plot_model_comparison()
    
    # Save report
    evaluator.save_evaluation_report()
    
    # Best model recommendation
    print("\n" + "=" * 60)
    print("BEST MODEL RECOMMENDATION")
    print("=" * 60)
    recommendation = evaluator.get_best_model_recommendation()
    print(f"\nBest Accuracy: {recommendation['best_accuracy']['model']} "
          f"({recommendation['best_accuracy']['score']:.4f})")
    print(f"Best F1-Score: {recommendation['best_f1']['model']} "
          f"({recommendation['best_f1']['score']:.4f})")
    print(f"Best ROC-AUC: {recommendation['best_roc_auc']['model']} "
          f"({recommendation['best_roc_auc']['score']:.4f})")
    
    print("\n" + "=" * 60)
    print("✓ EVALUATION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
