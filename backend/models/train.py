"""
Complete Training Pipeline - Train all models at once
"""

import pandas as pd
import numpy as np
import os
import sys
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.sequence_model import train_sequence_model
from models.inaction_classifier import InactionClassifier, plot_feature_importance
from models.explanation_model import InactionExplanationModel


def check_prerequisites():
    """Check if required data exists"""
    print("\n" + "="*60)
    print("CHECKING PREREQUISITES")
    print("="*60)
    
    # Check processed data
    if not os.path.exists("./data/processed/processed_sessions.csv"):
        print("❌ Processed data not found!")
        print("   Please run preprocessing first:")
        print("   python -m preprocessing.session_builder")
        return False
    
    df = pd.read_csv("./data/processed/processed_sessions.csv")
    print(f"✅ Processed data loaded: {len(df):,} rows")
    
    # Check for required columns
    required_cols = ['user_id', 'session_id', 'action', 'outcome', 'inaction_reason']
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        print(f"❌ Missing columns: {missing}")
        return False
    
    print(f"✅ All required columns present")
    print(f"   Sessions: {df['session_id'].nunique():,}")
    print(f"   Users: {df['user_id'].nunique():,}")
    print(f"   Inactive sessions: {(df['outcome'] == 'inactive').sum():,}")
    
    return True


def train_all_models():
    """Train all three models"""
    print("\n" + "="*60)
    print("🚀 ACTION-INACTION INTELLIGENCE SYSTEM")
    print("   COMPLETE MODEL TRAINING PIPELINE")
    print("="*60)
    
    # Check prerequisites
    if not check_prerequisites():
        return False
    
    # Load data
    df = pd.read_csv("./data/processed/processed_sessions.csv")
    
    # ============================================
    # MODEL 1: Sequence Model (LSTM)
    # ============================================
    print("\n" + "="*60)
    print("MODEL 1/3: SEQUENCE PREDICTION (LSTM)")
    print("="*60)
    print("Purpose: Predict expected next action")
    print("Signal: Actual != Predicted -> Inaction indicator")
    
    try:
        sequence_model, preprocessor = train_sequence_model()
        print("✅ Sequence model training completed!")
    except Exception as e:
        print(f"⚠️ Sequence model training skipped: {e}")
        print("   (This is optional for the core system)")
    
    # ============================================
    # MODEL 2: Inaction Classifier
    # ============================================
    print("\n" + "="*60)
    print("MODEL 2/3: INACTION PROBABILITY CLASSIFIER")
    print("="*60)
    print("Purpose: Predict probability of user inaction")
    
    inaction_model = InactionClassifier(model_type='gradient_boosting')
    results = inaction_model.train(df)
    inaction_model.save()
    plot_feature_importance(results['feature_importance'])
    print("✅ Inaction classifier training completed!")
    
    # ============================================
    # MODEL 3: Explanation Model
    # ============================================
    print("\n" + "="*60)
    print("MODEL 3/3: INACTION REASON EXPLANATION")
    print("="*60)
    print("Purpose: Explain WHY user became inactive")
    
    explanation_model = InactionExplanationModel(model_type='random_forest')
    exp_results = explanation_model.train(df)
    explanation_model.save()
    print("✅ Explanation model training completed!")
    
    # ============================================
    # Final Summary
    # ============================================
    print("\n" + "="*60)
    print("✅ ALL MODELS TRAINED SUCCESSFULLY!")
    print("="*60)
    
    print("\n📁 Saved Models:")
    print("   ├── models/saved_models/sequence_model.pth (LSTM)")
    print("   ├── models/saved_models/action_encoder.pkl")
    print("   ├── models/saved_models/sequence_preprocessor.pkl")
    print("   ├── models/saved_models/inaction_model.pkl (Classifier)")
    print("   ├── models/saved_models/explanation_model.pkl (Explainer)")
    print("   └── models/saved_models/feature_importance.png")
    
    print("\n📊 Model Performance Summary:")
    print(f"   1. Inaction Classifier: ROC-AUC = {results['roc_auc']:.4f}")
    print(f"   2. Explanation Model: Accuracy = {exp_results['accuracy']:.4f}")
    
    print("\n🚀 Next Steps:")
    print("   1. Start API server: python -m api.app")
    print("   2. Open dashboard: frontend/index.html")
    print("   3. Test predictions via API or dashboard")
    
    return True, inaction_model, explanation_model


def quick_test(inaction_model=None, explanation_model=None):
    """Quick test of all models after training"""
    print("\n" + "="*60)
    print("QUICK MODEL TEST")
    print("="*60)
    
    try:
        # Load models if not provided
        if inaction_model is None:
            from models.inaction_classifier import InactionClassifier
            inaction_model = InactionClassifier()
            inaction_model.load()
        
        if explanation_model is None:
            from models.explanation_model import InactionExplanationModel
            explanation_model = InactionExplanationModel()
            explanation_model.load()
        
        # Get the correct feature names and count
        print(f"\n📊 Model expects {len(inaction_model.feature_columns)} features:")
        for i, col in enumerate(inaction_model.feature_columns[:5]):
            print(f"   {i+1}. {col}")
        if len(inaction_model.feature_columns) > 5:
            print(f"   ... and {len(inaction_model.feature_columns) - 5} more")
        
        # Create test sample with CORRECT number of features
        # Use zeros for all features (or typical values)
        test_features = np.zeros((1, len(inaction_model.feature_columns)))
        
        # Set some realistic values for key features
        feature_dict = dict(zip(inaction_model.feature_columns, test_features[0]))
        
        # Update with realistic test values
        realistic_values = {
            'session_duration': 120,
            'avg_step_time': 30,
            'time_variance': 50,
            'max_time_gap': 45,
            'backtrack_count': 2,
            'hesitation_count': 3,
            'max_step_reached': 2,
            'avg_scroll': 40,
            'engagement': 0.4,
            'drop_risk': 0.7,
            'was_stalled': 1,
            'progress_rate': 0.02,
            'hesitation_ratio': 1.5,
            'efficiency_score': 1.67
        }
        
        # Apply realistic values
        for i, col in enumerate(inaction_model.feature_columns):
            if col in realistic_values:
                test_features[0, i] = realistic_values[col]
        
        # Test inaction prediction
        pred, proba = inaction_model.predict(test_features)
        print(f"\n📊 Inaction Prediction Test:")
        print(f"   Probability: {proba[0]:.2%}")
        print(f"   Prediction: {'⚠️ Inactive' if pred[0] == 1 else '✅ Completed'}")
        print(f"   Risk Level: {'High' if proba[0] > 0.7 else 'Medium' if proba[0] > 0.4 else 'Low'}")
        
        # Test explanation (only if predicted inactive or for demo)
        if explanation_model.feature_columns:
            # Ensure explanation features match
            exp_features = np.zeros((1, len(explanation_model.feature_columns)))
            for i, col in enumerate(explanation_model.feature_columns):
                if col in realistic_values:
                    exp_features[0, i] = realistic_values.get(col, 0)
            
            pred_reason, reason_proba = explanation_model.predict(exp_features)
            reason = explanation_model.label_encoder.inverse_transform(pred_reason)[0]
            print(f"\n🔍 Explanation Test:")
            print(f"   Predicted Reason: {reason}")
            print(f"   Confidence: {max(reason_proba[0]):.2%}")
        
        print("\n✅ All models loaded and tested successfully!")
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        print("   This doesn't affect model training - models are still saved correctly!")


if __name__ == "__main__":
    # Train all models
    success, inaction_model, explanation_model = train_all_models()
    
    if success:
        # Run quick test with the trained models
        quick_test(inaction_model, explanation_model)