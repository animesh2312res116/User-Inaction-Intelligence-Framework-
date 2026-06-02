"""
Inaction Probability Model - Binary classifier for predicting user inaction
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, roc_curve
from sklearn.preprocessing import StandardScaler
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Any  # ADD THIS LINE
import warnings
warnings.filterwarnings('ignore')

class InactionClassifier:
    """
    Predicts probability that a user will become inactive
    """
    
    def __init__(self, model_type: str = 'gradient_boosting'):
        """
        Args:
            model_type: 'random_forest' or 'gradient_boosting'
        """
        self.model_type = model_type
        self.scaler = StandardScaler()
        self.feature_columns: Optional[List[str]] = None
        self.model = None
        
        if model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                class_weight='balanced'
            )
        else:
            self.model = GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=42
            )
    
    def extract_session_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract session-level features for inaction prediction
        """
        # Aggregate per session
        agg_dict = {
            'time_spent': ['sum', 'mean', 'std'],
            'time_gap': ['mean', 'max'],
            'is_repeated_step': 'sum',
            'hesitation_score': 'sum',
            'step_number': 'max'
        }
        
        # Add optional columns if they exist
        if 'scroll_depth' in df.columns:
            agg_dict['scroll_depth'] = ['mean']
        if 'engagement_score' in df.columns:
            agg_dict['engagement_score'] = ['mean']
        if 'drop_risk' in df.columns:
            agg_dict['drop_risk'] = ['mean']
        if 'stalled' in df.columns:
            agg_dict['stalled'] = ['max']
        
        session_features = df.groupby('session_id').agg(agg_dict).reset_index()
        
        # Flatten column names
        session_features.columns = ['session_id'] + [
            f"{col[0]}_{col[1]}" if col[1] else col[0] 
            for col in session_features.columns[1:]
        ]
        
        # Create feature DataFrame
        features = pd.DataFrame()
        features['session_duration'] = session_features['time_spent_sum']
        features['avg_step_time'] = session_features['time_spent_mean']
        features['time_variance'] = session_features['time_spent_std'].fillna(0)
        features['max_time_gap'] = session_features['time_gap_max']
        features['backtrack_count'] = session_features['is_repeated_step_sum']
        features['hesitation_count'] = session_features['hesitation_score_sum']
        features['max_step_reached'] = session_features['step_number_max']
        
        # Add optional features
        if 'scroll_depth_mean' in session_features.columns:
            features['avg_scroll'] = session_features['scroll_depth_mean']
        else:
            features['avg_scroll'] = 50
        
        if 'engagement_score_mean' in session_features.columns:
            features['engagement'] = session_features['engagement_score_mean']
        else:
            features['engagement'] = 0.5
        
        if 'drop_risk_mean' in session_features.columns:
            features['drop_risk'] = session_features['drop_risk_mean']
        else:
            features['drop_risk'] = 0.5
        
        if 'stalled_max' in session_features.columns:
            features['was_stalled'] = session_features['stalled_max']
        else:
            features['was_stalled'] = 0
        
        # Derived features
        features['progress_rate'] = features['max_step_reached'] / (features['session_duration'] + 1)
        features['hesitation_ratio'] = features['hesitation_count'] / (features['max_step_reached'] + 1)
        features['efficiency_score'] = features['max_step_reached'] / (features['session_duration'] + 1) * 100
        
        # Get target labels
        session_outcomes = df.groupby('session_id')['outcome'].first()
        features['target'] = session_outcomes.map({'inactive': 1, 'completed': 0}).values
        
        self.feature_columns = [c for c in features.columns if c != 'target']
        
        return features
    
    def train(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Train the inaction classifier"""
        print("\n" + "="*60)
        print("INACTION CLASSIFIER TRAINING")
        print("="*60)
        
        # Extract features
        print("\n📊 Extracting session features...")
        features_df = self.extract_session_features(df)
        print(f"   Created {len(features_df)} session-level samples")
        print(f"   Features: {len(self.feature_columns) if self.feature_columns else 0}")
        
        # Prepare X and y
        X = features_df[self.feature_columns]
        y = features_df['target']
        
        # Handle missing values
        X = X.fillna(0)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"\n📊 Training samples: {len(X_train)}")
        print(f"   Validation samples: {len(X_val)}")
        print(f"   Class balance: {y.sum()/len(y):.2%} inactive")
        
        # Train model
        print(f"\n🚀 Training {self.model_type} classifier...")
        self.model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_val)
        y_pred_proba = self.model.predict_proba(X_val)[:, 1]
        
        results: Dict[str, Any] = {
            'classification_report': classification_report(y_val, y_pred),
            'roc_auc': roc_auc_score(y_val, y_pred_proba),
            'confusion_matrix': confusion_matrix(y_val, y_pred),
            'feature_importance': dict(zip(self.feature_columns, self.model.feature_importances_))
        }
        
        print(f"\n✅ Training complete!")
        print(f"   ROC-AUC Score: {results['roc_auc']:.4f}")
        
        print("\n📋 Classification Report:")
        print(results['classification_report'])
        
        return results
    
    def predict(self, features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Predict inaction probability"""
        features_scaled = self.scaler.transform(features)
        proba = self.model.predict_proba(features_scaled)[:, 1]
        prediction = self.model.predict(features_scaled)
        return prediction, proba
    
    def predict_single(self, **kwargs) -> Dict[str, Any]:
        """Predict for a single session with named features"""
        if not self.feature_columns:
            return {'error': 'Model not trained or loaded'}
        
        # Create feature array with correct order
        feature_values = []
        for col in self.feature_columns:
            feature_values.append(kwargs.get(col, 0))
        
        features = np.array([feature_values])
        pred, proba = self.predict(features)
        
        return {
            'inaction_probability': float(proba[0]),
            'prediction': 'inactive' if pred[0] == 1 else 'completed',
            'risk_level': 'High' if proba[0] > 0.7 else 'Medium' if proba[0] > 0.4 else 'Low'
        }
    
    def save(self, filepath: str = "./models/saved_models/inaction_model.pkl"):
        """Save model and scaler"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'model_type': self.model_type,
            'feature_columns': self.feature_columns
        }, filepath)
        print(f"\n💾 Model saved to {filepath}")
    
    def load(self, filepath: str = "./models/saved_models/inaction_model.pkl"):
        """Load saved model"""
        saved = joblib.load(filepath)
        self.model = saved['model']
        self.scaler = saved['scaler']
        self.model_type = saved['model_type']
        self.feature_columns = saved['feature_columns']
        print(f"✅ Model loaded from {filepath}")


def plot_feature_importance(feature_importance: Dict[str, float], top_n: int = 10):
    """Plot top N feature importances"""
    sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:top_n]
    
    plt.figure(figsize=(10, 6))
    features, importance = zip(*sorted_features)
    plt.barh(features, importance)
    plt.xlabel('Importance')
    plt.title(f'Top {top_n} Feature Importances for Inaction Prediction')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('./models/saved_models/feature_importance.png', dpi=100)
    plt.show()
    print(f"\n📊 Feature importance plot saved to ./models/saved_models/feature_importance.png")


if __name__ == "__main__":
    # Load processed data
    df = pd.read_csv("./data/processed/processed_sessions.csv")
    
    # Train classifier
    classifier = InactionClassifier(model_type='gradient_boosting')
    results = classifier.train(df)
    
    # Save model
    classifier.save()
    
    # Plot feature importance
    plot_feature_importance(results['feature_importance'])
    
    # Print top features
    print("\n📊 Top 10 Most Important Features:")
    importance = sorted(results['feature_importance'].items(), key=lambda x: x[1], reverse=True)[:10]
    for i, (feature, imp) in enumerate(importance, 1):
        print(f"   {i:2}. {feature}: {imp:.4f}")