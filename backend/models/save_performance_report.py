"""
Save model performance metrics to file
"""

import json
import pandas as pd
import joblib
from datetime import datetime

def generate_performance_report():
    """Generate and save performance report"""
    
    report = {
        'timestamp': datetime.now().isoformat(),
        'models': {}
    }
    
    # Load inaction model metrics
    try:
        inaction_data = joblib.load("./models/saved_models/inaction_model.pkl")
        report['models']['inaction_classifier'] = {
            'type': inaction_data['model_type'],
            'features': len(inaction_data['feature_columns']),
            'feature_list': inaction_data['feature_columns']
        }
        print("✅ Inaction model metrics recorded")
    except Exception as e:
        print(f"⚠️ Could not load inaction model: {e}")
    
    # Load explanation model metrics
    try:
        explanation_data = joblib.load("./models/saved_models/explanation_model.pkl")
        report['models']['explanation_model'] = {
            'type': explanation_data['model_type'],
            'classes': explanation_data['classes'],
            'features': len(explanation_data['feature_columns'])
        }
        print("✅ Explanation model metrics recorded")
    except Exception as e:
        print(f"⚠️ Could not load explanation model: {e}")
    
    # Save report
    with open("./models/saved_models/performance_report.json", 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"\n📊 Performance report saved to ./models/saved_models/performance_report.json")
    
    return report

if __name__ == "__main__":
    generate_performance_report()