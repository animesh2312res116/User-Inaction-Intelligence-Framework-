"""
Feature Importance Visualization
Shows which features most influence the inaction prediction model
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

class FeatureImportancePlotter:
    """
    Visualize feature importance from trained models
    """
    
    def __init__(self):
        self.colors = {
            'positive': '#4CAF50',
            'negative': '#F44336',
            'neutral': '#2196F3',
            'gradient': 'viridis'
        }
    
    def plot_feature_importance(self, feature_importance: Dict[str, float], 
                                top_n: int = 15, save_path: str = None,
                                title: str = "Feature Importance - Inaction Prediction"):
        """
        Plot horizontal bar chart of feature importances
        
        Args:
            feature_importance: Dictionary mapping feature names to importance scores
            top_n: Number of top features to display
            save_path: Path to save the figure
            title: Chart title
        """
        # Sort features by importance
        sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:top_n]
        features, importance = zip(*sorted_features)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Create horizontal bar chart with gradient colors
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(features)))
        bars = ax.barh(range(len(features)), importance, color=colors)
        
        # Add value labels
        for i, (bar, imp) in enumerate(zip(bars, importance)):
            ax.text(imp + 0.01, bar.get_y() + bar.get_height()/2, 
                   f'{imp:.4f}', va='center', fontsize=9)
        
        # Customize chart
        ax.set_yticks(range(len(features)))
        ax.set_yticklabels(features, fontsize=10)
        ax.set_xlabel('Importance Score', fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        ax.invert_yaxis()
        ax.grid(axis='x', alpha=0.3)
        
        # Add cumulative importance line
        cumulative = np.cumsum(importance) / np.sum(importance)
        ax2 = ax.twiny()
        ax2.plot(cumulative, range(len(features)), 'r--', alpha=0.5, linewidth=2)
        ax2.set_xlabel('Cumulative Importance', fontsize=10, color='red')
        ax2.tick_params(axis='x', colors='red')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
            print(f"✅ Feature importance plot saved to {save_path}")
        
        plt.show()
        return fig
    
    def plot_feature_importance_comparison(self, importance_dicts: Dict[str, Dict[str, float]],
                                           top_n: int = 10, save_path: str = None):
        """
        Compare feature importance across multiple models
        
        Args:
            importance_dicts: Dictionary mapping model names to their feature importance dicts
            top_n: Number of top features to display
            save_path: Path to save the figure
        """
        # Get union of top features from all models
        all_features = set()
        for imp_dict in importance_dicts.values():
            top_features = sorted(imp_dict.items(), key=lambda x: x[1], reverse=True)[:top_n]
            all_features.update([f for f, _ in top_features])
        
        features_list = list(all_features)[:top_n * 2]  # Limit total features
        
        # Create dataframe for comparison
        comparison_df = pd.DataFrame(index=features_list)
        for model_name, imp_dict in importance_dicts.items():
            comparison_df[model_name] = [imp_dict.get(f, 0) for f in features_list]
        
        # Plot grouped bar chart
        fig, ax = plt.subplots(figsize=(14, 10))
        
        # Create grouped bar chart
        x = np.arange(len(features_list))
        width = 0.8 / len(importance_dicts)
        
        for i, (model_name, _) in enumerate(importance_dicts.items()):
            offset = (i - len(importance_dicts)/2 + 0.5) * width
            bars = ax.barh(x + offset, comparison_df[model_name].values, width, 
                          label=model_name, alpha=0.8)
        
        # Customize chart
        ax.set_yticks(x)
        ax.set_yticklabels(features_list, fontsize=9)
        ax.set_xlabel('Importance Score', fontsize=12, fontweight='bold')
        ax.set_title('Feature Importance Comparison Across Models', 
                    fontsize=14, fontweight='bold', pad=20)
        ax.legend(loc='lower right')
        ax.invert_yaxis()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
            print(f"✅ Feature importance comparison saved to {save_path}")
        
        plt.show()
        return fig
    
    def plot_shap_summary(self, model, X_test: pd.DataFrame, feature_names: List[str],
                          save_path: str = None):
        """
        Create SHAP summary plot (requires shap library)
        
        Args:
            model: Trained model
            X_test: Test features
            feature_names: List of feature names
            save_path: Path to save the figure
        """
        try:
            import shap
            
            # Create explainer
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_test)
            
            # Create summary plot
            fig, ax = plt.subplots(figsize=(12, 8))
            shap.summary_plot(shap_values, X_test, feature_names=feature_names, show=False)
            
            plt.title('SHAP Feature Importance Summary', fontsize=14, fontweight='bold')
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
                print(f"✅ SHAP summary plot saved to {save_path}")
            
            plt.show()
            return fig
            
        except ImportError:
            print("SHAP library not installed. Install with: pip install shap")
            return None
        except Exception as e:
            print(f"Error creating SHAP plot: {e}")
            return None
    
    def plot_cumulative_importance(self, feature_importance: Dict[str, float],
                                   save_path: str = None):
        """
        Plot cumulative importance to determine optimal number of features
        
        Args:
            feature_importance: Dictionary mapping feature names to importance scores
            save_path: Path to save the figure
        """
        # Sort and calculate cumulative
        sorted_importance = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        features = [f for f, _ in sorted_importance]
        importance = [i for _, i in sorted_importance]
        cumulative = np.cumsum(importance) / np.sum(importance)
        
        # Create figure
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Plot 1: Cumulative importance
        ax1.plot(range(1, len(cumulative) + 1), cumulative, 'bo-', linewidth=2, markersize=8)
        ax1.axhline(y=0.8, color='r', linestyle='--', alpha=0.7, label='80% threshold')
        ax1.axhline(y=0.9, color='g', linestyle='--', alpha=0.7, label='90% threshold')
        ax1.set_xlabel('Number of Features', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Cumulative Importance', fontsize=12, fontweight='bold')
        ax1.set_title('Cumulative Feature Importance', fontsize=12, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Find optimal number of features
        n_80 = np.argmax(cumulative >= 0.8) + 1
        n_90 = np.argmax(cumulative >= 0.9) + 1
        ax1.axvline(x=n_80, color='r', linestyle=':', alpha=0.5)
        ax1.axvline(x=n_90, color='g', linestyle=':', alpha=0.5)
        
        # Plot 2: Feature count vs variance explained
        ax2.bar(range(1, len(cumulative) + 1), cumulative, color='steelblue', alpha=0.7)
        ax2.set_xlabel('Number of Features', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Variance Explained', fontsize=12, fontweight='bold')
        ax2.set_title('Feature Selection Guide', fontsize=12, fontweight='bold')
        
        # Add annotations
        ax2.annotate(f'{n_80} features → 80%', xy=(n_80, 0.8), xytext=(n_80+2, 0.7),
                    arrowprops=dict(arrowstyle='->', color='red'), fontsize=10)
        ax2.annotate(f'{n_90} features → 90%', xy=(n_90, 0.9), xytext=(n_90+2, 0.85),
                    arrowprops=dict(arrowstyle='->', color='green'), fontsize=10)
        
        plt.suptitle('Feature Importance Analysis', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
            print(f"✅ Cumulative importance plot saved to {save_path}")
        
        plt.show()
        
        print(f"\n📊 Feature Selection Recommendations:")
        print(f"   For 80% variance: use top {n_80} features")
        print(f"   For 90% variance: use top {n_90} features")
        
        return n_80, n_90


def plot_all_feature_importances(model_path: str = "./models/saved_models/inaction_model.pkl",
                                  output_dir: str = "./visualizations/output"):
    """
    Convenience function to plot all feature importance visualizations
    
    Args:
        model_path: Path to the saved model
        output_dir: Directory to save outputs
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    print("="*60)
    print("FEATURE IMPORTANCE VISUALIZATION")
    print("="*60)
    
    # Load model
    model_data = joblib.load(model_path)
    feature_importance = model_data['model'].feature_importances_
    feature_names = model_data['feature_columns']
    
    # Create importance dictionary
    importance_dict = dict(zip(feature_names, feature_importance))
    
    # Create plotter
    plotter = FeatureImportancePlotter()
    
    # Plot 1: Main feature importance
    plotter.plot_feature_importance(importance_dict, top_n=15,
                                    save_path=f"{output_dir}/feature_importance.png")
    
    # Plot 2: Cumulative importance
    plotter.plot_cumulative_importance(importance_dict,
                                       save_path=f"{output_dir}/cumulative_importance.png")
    
    # Print top features
    print("\n📊 Top 10 Most Important Features:")
    sorted_importance = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
    for i, (feature, imp) in enumerate(sorted_importance[:10], 1):
        print(f"   {i:2}. {feature}: {imp:.4f} ({imp*100:.2f}%)")
    
    # Calculate cumulative
    cumulative = np.cumsum([imp for _, imp in sorted_importance])
    total = cumulative[-1]
    print(f"\n   Top 5 features account for: {cumulative[4]/total*100:.1f}% of importance")
    print(f"   Top 10 features account for: {cumulative[9]/total*100:.1f}% of importance")
    
    print(f"\n✅ All feature importance plots saved to {output_dir}/")
    
    return importance_dict


if __name__ == "__main__":
    try:
        plot_all_feature_importances()
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please train the inaction model first by running: python -m models.inaction_classifier")
    except Exception as e:
        print(f"Error: {e}")