"""
Complete ML Pipeline Runner
============================
Run the entire machine learning pipeline from data generation to model evaluation.
"""

import sys
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append('src')

from data_generator import DataGenerator
from preprocessing import DataPreprocessor
from model_training import ModelTrainer
from evaluation import ModelEvaluator
from hyperparameter_tuning import HyperparameterTuner
from visualization import DataVisualizer


def print_header(text):
    """Print formatted header."""
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70 + "\n")


def run_complete_pipeline():
    """Run complete ML pipeline."""
    
    start_time = datetime.now()
    
    print_header("🤖 MACHINE LEARNING MODEL COMPARISON PIPELINE")
    print(f"Started at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Step 1: Generate Dataset
    print_header("STEP 1: DATA GENERATION")
    generator = DataGenerator(n_samples=5000, random_state=42)
    df = generator.generate_dataset()
    generator.save_dataset(df)
    
    # Step 2: Data Visualization (before preprocessing)
    print_header("STEP 2: DATA VISUALIZATION")
    visualizer = DataVisualizer()
    visualizer.plot_target_distribution(df)
    visualizer.plot_age_distribution(df)
    visualizer.plot_income_distribution(df)
    visualizer.plot_correlation_heatmap(df)
    
    # Step 3: Data Preprocessing
    print_header("STEP 3: DATA PREPROCESSING")
    preprocessor = DataPreprocessor(test_size=0.2, random_state=42)
    data = preprocessor.preprocess_pipeline()
    preprocessor.save_preprocessor()
    
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    
    # Step 4: Model Training
    print_header("STEP 4: MODEL TRAINING")
    trainer = ModelTrainer(random_state=42)
    trainer.train_all_models(X_train, y_train, X_test, y_test)
    trainer.save_all_models()
    trainer.save_training_results()
    
    # Step 5: Cross-Validation
    print_header("STEP 5: CROSS-VALIDATION")
    cv_results = trainer.perform_cross_validation(X_train, y_train, cv=5)
    
    # Visualize CV results
    visualizer.plot_cross_validation_scores(cv_results)
    
    # Step 6: Model Evaluation
    print_header("STEP 6: MODEL EVALUATION")
    evaluator = ModelEvaluator()
    evaluator.evaluate_all_models(trainer.trained_models, X_test, y_test)
    evaluator.save_evaluation_report()
    
    # Step 7: Generate Evaluation Visualizations
    print_header("STEP 7: EVALUATION VISUALIZATIONS")
    evaluator.plot_confusion_matrices()
    evaluator.plot_roc_curves(X_test, y_test, trainer.trained_models)
    evaluator.plot_precision_recall_curves(X_test, y_test, trainer.trained_models)
    evaluator.plot_model_comparison()
    
    # Step 8: Feature Importance (Random Forest)
    print_header("STEP 8: FEATURE IMPORTANCE")
    rf_model = trainer.trained_models['Random Forest']
    feature_importance = dict(zip(data['feature_names'], 
                                  rf_model.feature_importances_))
    visualizer.plot_feature_importance(feature_importance)
    
    # Step 9: Hyperparameter Tuning (Optional - takes time)
    print_header("STEP 9: HYPERPARAMETER TUNING (OPTIONAL)")
    
    tune_models = input("Do you want to perform hyperparameter tuning? (y/n): ").strip().lower()
    
    if tune_models == 'y':
        tuner = HyperparameterTuner(cv=5, random_state=42)
        tuner.tune_all_models(X_train, y_train, method='random')
        tuner.save_tuning_results()
        tuner.display_tuning_results()
    else:
        print("Skipping hyperparameter tuning...")
    
    # Step 10: Best Model Selection
    print_header("STEP 10: BEST MODEL SELECTION")
    
    best_name, best_model, best_score = trainer.get_best_model('test_accuracy')
    print(f"\n🏆 BEST MODEL: {best_name}")
    print(f"   Test Accuracy: {best_score:.4f}")
    
    # Save best model separately
    trainer.save_model(best_model, 'best_model', 'models/best_model.pkl')
    
    # Display recommendations
    recommendation = evaluator.get_best_model_recommendation()
    print(f"\n📊 MODEL RECOMMENDATIONS:")
    print(f"   Best Accuracy: {recommendation['best_accuracy']['model']} "
          f"({recommendation['best_accuracy']['score']:.4f})")
    print(f"   Best F1-Score: {recommendation['best_f1']['model']} "
          f"({recommendation['best_f1']['score']:.4f})")
    print(f"   Best ROC-AUC: {recommendation['best_roc_auc']['model']} "
          f"({recommendation['best_roc_auc']['score']:.4f})")
    
    # Final Summary
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    
    print_header("✅ PIPELINE COMPLETED SUCCESSFULLY")
    print(f"Started:  {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Finished: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Duration: {duration:.2f} seconds ({duration/60:.2f} minutes)")
    
    print("\n📁 Generated Files:")
    print("   ✓ data/customer_data.csv")
    print("   ✓ models/best_model.pkl (and 7 other models)")
    print("   ✓ models/preprocessor.pkl")
    print("   ✓ graphs/*.png (10+ visualizations)")
    print("   ✓ reports/*.csv (evaluation reports)")
    
    print("\n🚀 Next Steps:")
    print("   1. Run 'streamlit run app.py' to launch the dashboard")
    print("   2. Explore visualizations in the 'graphs/' directory")
    print("   3. Check evaluation reports in the 'reports/' directory")
    print("   4. Use models for predictions via the dashboard or API")
    
    print("\n" + "=" * 70)


if __name__ == "__main__":
    try:
        run_complete_pipeline()
    except KeyboardInterrupt:
        print("\n\n⚠️  Pipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Error occurred: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
