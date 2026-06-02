"""
Explanation Model - Multi-class classifier for inaction reasons
Predicts WHY user became inactive
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Any  # ADD THIS LINE
import warnings
warnings.filterwarnings('ignore')

class InactionExplanationModel:
    """
    Predicts the reason for user inaction
    Classes: ui_friction, cognitive_overload, confusion, trust_issue, low_intent, technical_glitch
    """
    
    def __init__(self, model_type: str = 'random_forest'):
        self.model_type = model_type
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_columns: Optional[List[str]] = None
        self.classes: Optional[List[str]] = None
        self.model = None
        
        if model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                class_weight='balanced'
            )
        else:
            self.model = LogisticRegression(max_iter=500, random_state=42)
    
    def extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract features for reason classification (only inactive sessions)"""
        
        # Filter only inactive sessions
        inactive_df = df[df['outcome'] == 'inactive'].copy()
        
        if len(inactive_df) == 0:
            print("⚠️ No inactive sessions found!")
            return pd.DataFrame()
        
        print(f"   Analyzing {len(inactive_df)} inactive sessions")
        
        # Aggregate features per session
        agg_dict = {
            'time_spent': ['sum', 'mean', 'std'],
            'time_gap': ['mean', 'max'],
            'is_repeated_step': 'sum',
            'hesitation_score': 'sum',
            'step_number': 'max'
        }
        
        # Add optional columns if they exist
        if 'scroll_depth' in inactive_df.columns:
            agg_dict['scroll_depth'] = ['mean']
        if 'engagement_score' in inactive_df.columns:
            agg_dict['engagement_score'] = ['mean']
        if 'drop_risk' in inactive_df.columns:
            agg_dict['drop_risk'] = ['mean']
        if 'stalled' in inactive_df.columns:
            agg_dict['stalled'] = ['max']
        
        session_features = inactive_df.groupby('session_id').agg(agg_dict).reset_index()
        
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
        features['drop_step'] = session_features['step_number_max']  # Which step they dropped at
        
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
        
        # Get target labels (inaction reason)
        session_reasons = inactive_df.groupby('session_id')['inaction_reason'].first()
        features['reason'] = session_reasons.values
        
        # Remove 'none' if present (should be no 'none' in inactive sessions)
        features = features[features['reason'] != 'none']
        
        self.feature_columns = [c for c in features.columns if c != 'reason']
        
        return features
    
    def train(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Train the explanation model"""
        print("\n" + "="*60)
        print("EXPLANATION MODEL TRAINING")
        print("="*60)
        
        # Extract features for inactive sessions
        print("\n📊 Extracting features for explanation...")
        features_df = self.extract_features(df)
        
        if len(features_df) == 0:
            print("❌ No data for training explanation model!")
            return {}
        
        print(f"   Total samples: {len(features_df)}")
        print(f"   Features: {len(self.feature_columns) if self.feature_columns else 0}")
        
        # Prepare X and y
        X = features_df[self.feature_columns]
        y = self.label_encoder.fit_transform(features_df['reason'])
        self.classes = self.label_encoder.classes_.tolist()
        
        print(f"\n📋 Target classes: {self.classes}")
        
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
        
        # Train model
        print(f"\n🚀 Training {self.model_type} classifier...")
        self.model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_val)
        y_pred_proba = self.model.predict_proba(X_val)
        
        results: Dict[str, Any] = {
            'accuracy': accuracy_score(y_val, y_pred),
            'classification_report': classification_report(y_val, y_pred, target_names=self.classes),
            'confusion_matrix': confusion_matrix(y_val, y_pred),
            'f1_macro': f1_score(y_val, y_pred, average='macro')
        }
        
        print(f"\n✅ Training complete!")
        print(f"   Accuracy: {results['accuracy']:.4f}")
        print(f"   Macro F1 Score: {results['f1_macro']:.4f}")
        
        print("\n📋 Classification Report:")
        print(results['classification_report'])
        
        return results
    
    def predict(self, features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Predict inaction reason"""
        features_scaled = self.scaler.transform(features)
        prediction = self.model.predict(features_scaled)
        proba = self.model.predict_proba(features_scaled)
        return prediction, proba
    
    def predict_single(self, **kwargs) -> Dict[str, Any]:
        """Predict reason for a single session"""
        if not self.feature_columns:
            return {'error': 'Model not trained or loaded'}
        
        feature_values = [kwargs.get(col, 0) for col in self.feature_columns]
        features = np.array([feature_values])
        
        pred, proba = self.predict(features)
        reason = self.label_encoder.inverse_transform(pred)[0]
        confidence = float(max(proba[0]))
        
        return {
            'reason': reason,
            'confidence': confidence,
            'all_probabilities': dict(zip(self.classes, proba[0].tolist())) if self.classes else {}
        }
    
    def save(self, filepath: str = "./models/saved_models/explanation_model.pkl"):
        """Save model and preprocessors"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'model_type': self.model_type,
            'feature_columns': self.feature_columns,
            'classes': self.classes
        }, filepath)
        print(f"\n💾 Explanation model saved to {filepath}")
    
    def load(self, filepath: str = "./models/saved_models/explanation_model.pkl"):
        """Load saved model"""
        saved = joblib.load(filepath)
        self.model = saved['model']
        self.scaler = saved['scaler']
        self.label_encoder = saved['label_encoder']
        self.model_type = saved['model_type']
        self.feature_columns = saved['feature_columns']
        self.classes = saved['classes']
        print(f"✅ Explanation model loaded from {filepath}")


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, 
                         classes: List[str], save_path: str = None):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix - Inaction Reason Classification')
    
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        print(f"📊 Confusion matrix saved to {save_path}")
    
    plt.show()


if __name__ == "__main__":
    # Load processed data
    df = pd.read_csv("./data/processed/processed_sessions.csv")
    
    # Train explanation model
    explainer = InactionExplanationModel(model_type='random_forest')
    results = explainer.train(df)
    
    # Save model
    explainer.save()
    
    print("\n📊 Inaction Reason Distribution (Training Data):")
    inactive_df = df[df['outcome'] == 'inactive']
    reason_counts = inactive_df['inaction_reason'].value_counts()
    for reason, count in reason_counts.items():
        print(f"   {reason}: {count} ({count/len(inactive_df)*100:.1f}%)")