"""
Run all visualizations at once
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def run_all_visualizations():
    """Execute all visualization modules"""
    
    print("="*60)
    print("RUNNING ALL VISUALIZATIONS")
    print("="*60)
    
    # Create output directory
    output_dir = "./visualizations/output"
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Funnel Heatmap
    print("\n📊 1. Generating Funnel Heatmap...")
    try:
        from visualizations.funnel_heatmap import create_funnel_heatmap
        create_funnel_heatmap(output_dir=output_dir)
    except Exception as e:
        print(f"   Error: {e}")
    
    # 2. Confusion Matrix
    print("\n📈 2. Generating Confusion Matrices...")
    try:
        from visualizations.confusion_matrix import plot_confusion_matrices
        plot_confusion_matrices(output_dir=output_dir)
    except Exception as e:
        print(f"   Error: {e}")
    
    # 3. Feature Importance
    print("\n🔍 3. Generating Feature Importance...")
    try:
        from visualizations.feature_importance import plot_all_feature_importances
        plot_all_feature_importances(output_dir=output_dir)
    except Exception as e:
        print(f"   Error: {e}")
    
    print("\n" + "="*60)
    print(f"✅ All visualizations saved to {output_dir}/")
    print("="*60)

if __name__ == "__main__":
    run_all_visualizations()