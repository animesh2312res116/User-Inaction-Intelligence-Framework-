"""
Confusion Matrix Visualizations for Model Evaluation
Shows classification performance for inaction and explanation models
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import joblib
import warnings
warnings.filterwarnings('ignore')

class ConfusionMatrixPlotter:
    """
    Plot confusion matrices for model evaluation
    """
    
    def __init__(self):
        self.colors = {
            'inaction': ['#4CAF50', '#F44336'],
            'explanation': sns.color_palette("Blues", as_cmap=True),
            'heatmap_cmap': 'YlOrRd'
        }
    
    def plot_inaction_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray, 
                                        save_path: str = None):
        """
        Plot confusion matrix for inaction classifier (binary)
        
        Args:
            y_true: True labels (0=completed, 1=inactive)
            y_pred: Predicted labels
            save_path: Path to save the figure
        """
        # Calculate confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Plot heatmap
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   xticklabels=['Completed', 'Inactive'],
                   yticklabels=['Completed', 'Inactive'],
                   annot_kws={'size': 14, 'weight': 'bold'})
        
        # Add labels and title
        ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
        ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
        ax.set_title('Confusion Matrix - Inaction Classifier', 
                    fontsize=14, fontweight='bold', pad=20)
        
        # Add metrics text
        tn, fp, fn, tp = cm.ravel()
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        metrics_text = f'Accuracy: {accuracy:.3f}\nPrecision: {precision:.3f}\nRecall: {recall:.3f}\nF1-Score: {f1:.3f}'
        ax.text(1.15, 0.95, metrics_text, transform=ax.transAxes, 
               fontsize=10, verticalalignment='top', 
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
            print(f"✅ Inaction confusion matrix saved to {save_path}")
        
        plt.show()
        return fig
    
    def plot_explanation_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray,
                                          class_names: list, save_path: str = None,
                                          normalize: bool = False):
        """
        Plot confusion matrix for explanation model (multi-class)
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            class_names: List of class names
            save_path: Path to save the figure
            normalize: If True, normalize by row (show percentages)
        """
        # Calculate confusion matrix
        if normalize:
            cm = confusion_matrix(y_true, y_pred, normalize='true')
            fmt = '.2f'
            title_suffix = " (Normalized)"
        else:
            cm = confusion_matrix(y_true, y_pred)
            fmt = 'd'
            title_suffix = ""
        
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Plot heatmap
        sns.heatmap(cm, annot=True, fmt=fmt, cmap='YlOrRd', ax=ax,
                   xticklabels=class_names, yticklabels=class_names,
                   annot_kws={'size': 10})
        
        # Add labels and title
        ax.set_xlabel('Predicted Reason', fontsize=12, fontweight='bold')
        ax.set_ylabel('True Reason', fontsize=12, fontweight='bold')
        ax.set_title(f'Confusion Matrix - Explanation Model{title_suffix}', 
                    fontsize=14, fontweight='bold', pad=20)
        
        # Rotate x-axis labels for better readability
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
        plt.setp(ax.get_yticklabels(), rotation=0)
        
        # Calculate overall accuracy
        if not normalize:
            accuracy = np.trace(cm) / np.sum(cm)
            ax.text(1.15, 0.95, f'Overall Accuracy: {accuracy:.3f}', 
                   transform=ax.transAxes, fontsize=11, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
            print(f"✅ Explanation confusion matrix saved to {save_path}")
        
        plt.show()
        return fig
    
    def plot_multi_class_metrics(self, y_true: np.ndarray, y_pred: np.ndarray,
                                  class_names: list, save_path: str = None):
        """
        Plot per-class metrics (precision, recall, f1-score)
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            class_names: List of class names
            save_path: Path to save the figure
        """
        from sklearn.metrics import precision_recall_fscore_support
        
        # Calculate metrics per class
        precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Set up bar positions
        x = np.arange(len(class_names))
        width = 0.25
        
        # Plot bars
        bars1 = ax.bar(x - width, precision, width, label='Precision', color='#4CAF50', alpha=0.8)
        bars2 = ax.bar(x, recall, width, label='Recall', color='#2196F3', alpha=0.8)
        bars3 = ax.bar(x + width, f1, width, label='F1-Score', color='#FF9800', alpha=0.8)
        
        # Add labels and title
        ax.set_xlabel('Inaction Reason', fontsize=12, fontweight='bold')
        ax.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax.set_title('Per-Class Performance Metrics - Explanation Model', 
                    fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(class_names, rotation=45, ha='right')
        ax.legend(loc='lower right')
        ax.set_ylim(0, 1.1)
        
        # Add value labels on bars
        for bars in [bars1, bars2, bars3]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                       f'{height:.2f}', ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
            print(f"✅ Per-class metrics plot saved to {save_path}")
        
        plt.show()
        return fig
    
    def plot_comparison_matrices(self, y_true_inaction: np.ndarray, y_pred_inaction: np.ndarray,
                                  y_true_explanation: np.ndarray, y_pred_explanation: np.ndarray,
                                  explanation_classes: list, save_path: str = None):
        """
        Plot both confusion matrices side by side
        
        Args:
            y_true_inaction: True labels for inaction model
            y_pred_inaction: Predicted labels for inaction model
            y_true_explanation: True labels for explanation model
            y_pred_explanation: Predicted labels for explanation model
            explanation_classes: Class names for explanation model
            save_path: Path to save the figure
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
        
        # Plot inaction confusion matrix
        cm_inaction = confusion_matrix(y_true_inaction, y_pred_inaction)
        sns.heatmap(cm_inaction, annot=True, fmt='d', cmap='Blues', ax=ax1,
                   xticklabels=['Completed', 'Inactive'],
                   yticklabels=['Completed', 'Inactive'],
                   annot_kws={'size': 12})
        ax1.set_xlabel('Predicted', fontsize=11, fontweight='bold')
        ax1.set_ylabel('True', fontsize=11, fontweight='bold')
        ax1.set_title('Inaction Classifier', fontsize=12, fontweight='bold')
        
        # Calculate and add accuracy for inaction
        acc_inaction = np.trace(cm_inaction) / np.sum(cm_inaction)
        ax1.text(0.5, -0.15, f'Accuracy: {acc_inaction:.3f}', 
                transform=ax1.transAxes, ha='center', fontsize=11)
        
        # Plot explanation confusion matrix (normalized)
        cm_explanation = confusion_matrix(y_true_explanation, y_pred_explanation, normalize='true')
        sns.heatmap(cm_explanation, annot=True, fmt='.2f', cmap='YlOrRd', ax=ax2,
                   xticklabels=explanation_classes, yticklabels=explanation_classes,
                   annot_kws={'size': 9})
        ax2.set_xlabel('Predicted', fontsize=11, fontweight='bold')
        ax2.set_ylabel('True', fontsize=11, fontweight='bold')
        ax2.set_title('Explanation Model (Normalized)', fontsize=12, fontweight='bold')
        plt.setp(ax2.get_xticklabels(), rotation=45, ha='right')
        
        # Calculate and add accuracy for explanation
        acc_explanation = np.trace(confusion_matrix(y_true_explanation, y_pred_explanation)) / len(y_true_explanation)
        ax2.text(0.5, -0.15, f'Accuracy: {acc_explanation:.3f}', 
                transform=ax2.transAxes, ha='center', fontsize=11)
        
        plt.suptitle('Model Performance Comparison', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
            print(f"✅ Comparison plot saved to {save_path}")
        
        plt.show()
        return fig


def plot_confusion_matrices(inaction_model_path: str = "./models/saved_models/inaction_model.pkl",
                            explanation_model_path: str = "./models/saved_models/explanation_model.pkl",
                            data_path: str = "./data/processed/processed_sessions.csv",
                            output_dir: str = "./visualizations/output"):
    """
    Convenience function to plot confusion matrices from saved models
    
    Args:
        inaction_model_path: Path to inaction model
        explanation_model_path: Path to explanation model
        data_path: Path to processed data
        output_dir: Directory to save outputs
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    print("="*60)
    print("CONFUSION MATRIX VISUALIZATION")
    print("="*60)
    
    # Load data
    df = pd.read_csv(data_path)
    
    # Load models
    inaction_data = joblib.load(inaction_model_path)
    explanation_data = joblib.load(explanation_model_path)
    
    # Get predictions for demonstration (using training data)
    from sklearn.model_selection import train_test_split
    
    # For inaction model
    features_df = extract_features_for_inaction(df)
    X = features_df.drop('target', axis=1).fillna(0)
    y = features_df['target']
    X_scaled = inaction_data['scaler'].transform(X)
    y_pred_inaction = inaction_data['model'].predict(X_scaled)
    
    # For explanation model
    inactive_df = df[df['outcome'] == 'inactive']
    exp_features = extract_features_for_explanation(inactive_df)
    if len(exp_features) > 0:
        X_exp = exp_features.drop('reason', axis=1).fillna(0)
        y_exp = exp_features['reason']
        X_exp_scaled = explanation_data['scaler'].transform(X_exp)
        y_pred_explanation = explanation_data['model'].predict(X_exp_scaled)
        y_exp_encoded = explanation_data['label_encoder'].transform(y_exp)
    else:
        y_exp_encoded = np.array([])
        y_pred_explanation = np.array([])
    
    # Create plots
    plotter = ConfusionMatrixPlotter()
    
    # Plot inaction confusion matrix
    plotter.plot_inaction_confusion_matrix(y.values, y_pred_inaction, 
                                           save_path=f"{output_dir}/inaction_confusion_matrix.png")
    
    # Plot explanation confusion matrix if data available
    if len(y_exp_encoded) > 0:
        plotter.plot_explanation_confusion_matrix(y_exp_encoded, y_pred_explanation,
                                                  explanation_data['classes'],
                                                  save_path=f"{output_dir}/explanation_confusion_matrix.png")
        
        plotter.plot_multi_class_metrics(y_exp_encoded, y_pred_explanation,
                                         explanation_data['classes'],
                                         save_path=f"{output_dir}/per_class_metrics.png")
    
    print(f"\n✅ All confusion matrices saved to {output_dir}/")


def extract_features_for_inaction(df):
    """Helper function to extract features for inaction model"""
    session_features = df.groupby('session_id').agg({
        'time_spent': ['sum', 'mean', 'std'],
        'time_gap': ['mean', 'max'],
        'is_repeated_step': 'sum',
        'hesitation_score': 'sum',
        'step_number': 'max'
    }).reset_index()
    
    session_features.columns = ['session_id'] + [f"{col[0]}_{col[1]}" for col in session_features.columns[1:]]
    
    features = pd.DataFrame()
    features['session_duration'] = session_features['time_spent_sum']
    features['avg_step_time'] = session_features['time_spent_mean']
    features['time_variance'] = session_features['time_spent_std'].fillna(0)
    features['max_time_gap'] = session_features['time_gap_max']
    features['backtrack_count'] = session_features['is_repeated_step_sum']
    features['hesitation_count'] = session_features['hesitation_score_sum']
    features['max_step_reached'] = session_features['step_number_max']
    features['avg_scroll'] = 50
    features['engagement'] = 0.5
    features['drop_risk'] = 0.5
    features['was_stalled'] = 0
    features['progress_rate'] = features['max_step_reached'] / (features['session_duration'] + 1)
    features['hesitation_ratio'] = features['hesitation_count'] / (features['max_step_reached'] + 1)
    features['efficiency_score'] = features['max_step_reached'] / (features['session_duration'] + 1) * 100
    
    session_outcomes = df.groupby('session_id')['outcome'].first()
    features['target'] = session_outcomes.map({'inactive': 1, 'completed': 0}).values
    
    return features


def extract_features_for_explanation(df):
    """Helper function to extract features for explanation model"""
    if len(df) == 0:
        return pd.DataFrame()
    
    session_features = df.groupby('session_id').agg({
        'time_spent': ['sum', 'mean', 'std'],
        'time_gap': ['mean', 'max'],
        'is_repeated_step': 'sum',
        'hesitation_score': 'sum',
        'step_number': 'max'
    }).reset_index()
    
    session_features.columns = ['session_id'] + [f"{col[0]}_{col[1]}" for col in session_features.columns[1:]]
    
    features = pd.DataFrame()
    features['session_duration'] = session_features['time_spent_sum']
    features['avg_step_time'] = session_features['time_spent_mean']
    features['time_variance'] = session_features['time_spent_std'].fillna(0)
    features['max_time_gap'] = session_features['time_gap_max']
    features['backtrack_count'] = session_features['is_repeated_step_sum']
    features['hesitation_count'] = session_features['hesitation_score_sum']
    features['drop_step'] = session_features['step_number_max']
    features['avg_scroll'] = 50
    features['engagement'] = 0.5
    features['drop_risk'] = 0.5
    features['was_stalled'] = 0
    
    session_reasons = df.groupby('session_id')['inaction_reason'].first()
    features['reason'] = session_reasons.values
    
    return features


if __name__ == "__main__":
    try:
        plot_confusion_matrices()
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please train models first by running: python -m models.train")
    except Exception as e:
        print(f"Error: {e}")