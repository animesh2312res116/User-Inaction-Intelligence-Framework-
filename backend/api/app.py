"""
Flask API for Action-Inaction Intelligence System
Provides endpoints for inaction prediction and analysis
"""

import sys
import os
import json
from datetime import datetime, timedelta
from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for frontend

# Global variables for loaded models
inaction_model = None
explanation_model = None
sequence_model = None
model_data = None
data_cache = None

# Model paths
MODEL_DIR = "./models/saved_models"
INACTION_MODEL_PATH = f"{MODEL_DIR}/inaction_model.pkl"
EXPLANATION_MODEL_PATH = f"{MODEL_DIR}/explanation_model.pkl"
SEQUENCE_MODEL_PATH = f"{MODEL_DIR}/sequence_model.pth"
PROCESSED_DATA_PATH = "./data/processed/processed_sessions.csv"


def load_models():
    """Load all trained models"""
    global inaction_model, explanation_model, model_data, data_cache
    
    print("="*60)
    print("LOADING MODELS")
    print("="*60)
    
    try:
        # Load inaction model
        if os.path.exists(INACTION_MODEL_PATH):
            model_data = joblib.load(INACTION_MODEL_PATH)
            inaction_model = model_data['model']
            print(f"✅ Inaction model loaded from {INACTION_MODEL_PATH}")
            print(f"   Model type: {model_data.get('model_type', 'unknown')}")
            print(f"   Features: {len(model_data.get('feature_columns', []))}")
        else:
            print(f"❌ Inaction model not found at {INACTION_MODEL_PATH}")
            print("   Please train models first: python -m models.train")
    
    except Exception as e:
        print(f"❌ Error loading inaction model: {e}")
    
    try:
        # Load explanation model
        if os.path.exists(EXPLANATION_MODEL_PATH):
            explanation_data = joblib.load(EXPLANATION_MODEL_PATH)
            explanation_model = explanation_data['model']
            print(f"✅ Explanation model loaded from {EXPLANATION_MODEL_PATH}")
            print(f"   Classes: {explanation_data.get('classes', [])}")
        else:
            print(f"❌ Explanation model not found at {EXPLANATION_MODEL_PATH}")
    
    except Exception as e:
        print(f"❌ Error loading explanation model: {e}")
    
    try:
        # Load processed data for statistics
        if os.path.exists(PROCESSED_DATA_PATH):
            data_cache = pd.read_csv(PROCESSED_DATA_PATH)
            print(f"✅ Data cache loaded: {len(data_cache):,} rows")
        else:
            print(f"⚠️ Processed data not found at {PROCESSED_DATA_PATH}")
    
    except Exception as e:
        print(f"⚠️ Error loading data cache: {e}")
    
    print("="*60)


def prepare_features_for_prediction(data):
    """
    Prepare features for inaction prediction
    
    Args:
        data: Dictionary with input parameters
    
    Returns:
        pandas DataFrame of features
    """
    if model_data is None:
        return None
    
    feature_columns = model_data.get('feature_columns', [])
    
    # Default values for missing features
    defaults = {
        'session_duration': 60,
        'avg_step_time': 15,
        'time_variance': 30,
        'max_time_gap': 20,
        'backtrack_count': 0,
        'hesitation_count': 1,
        'max_step_reached': 2,
        'avg_scroll': 50,
        'engagement': 0.5,
        'drop_risk': 0.5,
        'was_stalled': 0,
        'progress_rate': 0.05,
        'hesitation_ratio': 0.5,
        'efficiency_score': 2.0
    }
    
    # Prepare features in correct order
    features_dict = {}
    for col in feature_columns:
        value = data.get(col, defaults.get(col, 0))
        features_dict[col] = [float(value)]
    
    return pd.DataFrame(features_dict)


def get_recommendation(reason, probability):
    """
    Generate actionable recommendation based on prediction
    
    Args:
        reason: Predicted inaction reason
        probability: Inaction probability score
    
    Returns:
        Recommendation string
    """
    recommendations = {
        'ui_friction': {
            'title': 'Simplify User Interface',
            'action': 'Reduce form fields, improve button visibility, add clear labels',
            'priority': 'High' if probability > 0.7 else 'Medium'
        },
        'cognitive_overload': {
            'title': 'Reduce Cognitive Load',
            'action': 'Break down steps, add progress indicators, simplify choices',
            'priority': 'High' if probability > 0.7 else 'Medium'
        },
        'confusion': {
            'title': 'Improve User Guidance',
            'action': 'Add tooltips, improve instructions, use guided walkthrough',
            'priority': 'High' if probability > 0.7 else 'Medium'
        },
        'trust_issue': {
            'title': 'Build User Trust',
            'action': 'Add trust badges, show security certifications, display privacy policy',
            'priority': 'High' if probability > 0.6 else 'Medium'
        },
        'low_intent': {
            'title': 'Increase User Motivation',
            'action': 'Add retargeting campaigns, improve onboarding value proposition',
            'priority': 'Medium'
        },
        'technical_glitch': {
            'title': 'Fix Technical Issues',
            'action': 'Check page load times, fix broken links, optimize performance',
            'priority': 'High' if probability > 0.7 else 'Medium'
        }
    }
    
    rec = recommendations.get(reason, {
        'title': 'Monitor User Behavior',
        'action': 'Continue monitoring and A/B test improvements',
        'priority': 'Low'
    })
    
    return f"{rec['title']}: {rec['action']} (Priority: {rec['priority']})"


def get_risk_level(probability):
    """Get risk level based on probability score"""
    if probability > 0.7:
        return "High", "🔴 High Risk - Immediate intervention needed"
    elif probability > 0.4:
        return "Medium", "🟡 Medium Risk - Monitor closely"
    else:
        return "Low", "🟢 Low Risk - User likely to convert"


# ============================================
# API ENDPOINTS
# ============================================

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'models_loaded': inaction_model is not None,
        'data_loaded': data_cache is not None
    })


@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict inaction probability and reason
    
    Expected JSON body:
    {
        "session_id": "optional_session_id",
        "time_gap": 30,
        "repeat_step": 1,
        "time_spent": 15,
        "hesitation_count": 2,
        "engagement": 0.5,
        "max_step_reached": 3
    }
    """
    try:
        # Validate model is loaded
        if inaction_model is None:
            return jsonify({
                'error': 'Models not loaded. Please train models first.',
                'instruction': 'Run: python -m models.train'
            }), 503
        
        # Get request data
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Prepare features
        features = prepare_features_for_prediction(data)
        
        if features is None:
            return jsonify({'error': 'Failed to prepare features'}), 500
        
        # Scale features
        scaler = model_data.get('scaler')
        if scaler:
            features_scaled = scaler.transform(features)
        else:
            features_scaled = features
        
        # Make prediction
        probability = inaction_model.predict_proba(features_scaled)[0][1]
        prediction = inaction_model.predict(features_scaled)[0]
        
        # Get risk level
        risk_level, risk_message = get_risk_level(probability)
        
        # Get explanation if available
        reason = "unknown"
        reason_description = "Unable to determine reason"
        
        if explanation_model is not None:
            try:
                # Prepare features for explanation (simplified for API)
                exp_features = features_scaled[:, :min(11, features_scaled.shape[1])]
                explanation_data = joblib.load(EXPLANATION_MODEL_PATH)
                exp_pred = explanation_model.predict(exp_features)
                reason = explanation_data.get('label_encoder', joblib.load(EXPLANATION_MODEL_PATH)).inverse_transform(exp_pred)[0]
                
                reason_descriptions = {
                    'ui_friction': 'UI elements are confusing or hard to use',
                    'cognitive_overload': 'Too many options or information presented',
                    'confusion': 'Unclear next steps or instructions',
                    'trust_issue': 'Privacy or security concerns',
                    'low_intent': 'User was just browsing, not committed',
                    'technical_glitch': 'Technical issues prevented completion'
                }
                reason_description = reason_descriptions.get(reason, 'Unknown reason')
            except Exception as e:
                print(f"Explanation error: {e}")
        
        # Generate recommendation
        recommendation = get_recommendation(reason, probability)
        
        # Prepare response
        response = {
            'success': True,
            'timestamp': datetime.now().isoformat(),
            'inaction_probability': float(probability),
            'prediction': 'inactive' if prediction == 1 else 'completed',
            'risk_level': risk_level,
            'risk_message': risk_message,
            'reason': reason,
            'reason_description': reason_description,
            'recommendation': recommendation,
            'confidence': float(probability) if prediction == 1 else float(1 - probability)
        }
        
        # Add session_id if provided
        if 'session_id' in data:
            response['session_id'] = data['session_id']
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e),
            'message': 'Prediction failed'
        }), 500


@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """
    Predict for multiple sessions at once
    
    Expected JSON body:
    {
        "sessions": [
            {"session_id": "sess1", "time_gap": 30, ...},
            {"session_id": "sess2", ...}
        ]
    }
    """
    try:
        if inaction_model is None:
            return jsonify({'error': 'Models not loaded'}), 503
        
        data = request.get_json()
        sessions = data.get('sessions', [])
        
        if not sessions:
            return jsonify({'error': 'No sessions provided'}), 400
        
        results = []
        for session in sessions:
            features = prepare_features_for_prediction(session)
            if features is not None:
                scaler = model_data.get('scaler')
                features_scaled = scaler.transform(features) if scaler else features
                probability = inaction_model.predict_proba(features_scaled)[0][1]
                prediction = inaction_model.predict(features_scaled)[0]
                
                results.append({
                    'session_id': session.get('session_id', 'unknown'),
                    'inaction_probability': float(probability),
                    'prediction': 'inactive' if prediction == 1 else 'completed',
                    'risk_level': get_risk_level(probability)[0]
                })
        
        return jsonify({
            'success': True,
            'total_sessions': len(results),
            'predictions': results,
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/stats', methods=['GET'])
def get_stats():
    """Get overall statistics from data"""
    try:
        if data_cache is None:
            return jsonify({'error': 'Data not loaded'}), 404
        
        # Calculate statistics
        total_sessions = data_cache['session_id'].nunique()
        total_users = data_cache['user_id'].nunique()
        inactive_sessions = data_cache[data_cache['outcome'] == 'inactive']['session_id'].nunique()
        
        inactive_rate = (inactive_sessions / total_sessions * 100) if total_sessions > 0 else 0
        
        # Inaction reason distribution
        if 'inaction_reason' in data_cache.columns:
            inactive_data = data_cache[data_cache['outcome'] == 'inactive']
            reason_counts = inactive_data['inaction_reason'].value_counts().to_dict()
        else:
            reason_counts = {}
        
        # Funnel data
        funnel_data = {}
        for step in range(1, 7):
            users_at_step = data_cache[data_cache['step_number'] >= step]['user_id'].nunique()
            funnel_data[f'step_{step}'] = users_at_step
        
        return jsonify({
            'success': True,
            'total_sessions': int(total_sessions),
            'total_users': int(total_users),
            'inactive_sessions': int(inactive_sessions),
            'inactive_rate': round(inactive_rate, 2),
            'reason_distribution': reason_counts,
            'funnel_data': funnel_data,
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/session/<session_id>', methods=['GET'])
def get_session_analysis(session_id):
    """Get detailed analysis for a specific session"""
    try:
        if data_cache is None:
            return jsonify({'error': 'Data not loaded'}), 404
        
        # Get session data
        session_data = data_cache[data_cache['session_id'] == session_id]
        
        if len(session_data) == 0:
            return jsonify({'error': f'Session {session_id} not found'}), 404
        
        # Extract session info
        steps = session_data.to_dict('records')
        
        # Calculate metrics
        total_time = session_data['time_spent'].sum()
        avg_step_time = session_data['time_spent'].mean()
        has_hesitation = (session_data['time_gap'] > 30).any() if 'time_gap' in session_data.columns else False
        backtrack_count = session_data['is_repeated_step'].sum() if 'is_repeated_step' in session_data.columns else 0
        
        # Prepare features for prediction
        session_features = {
            'session_duration': total_time,
            'avg_step_time': avg_step_time,
            'time_variance': session_data['time_spent'].std() if len(session_data) > 1 else 0,
            'max_time_gap': session_data['time_gap'].max() if 'time_gap' in session_data.columns else 0,
            'backtrack_count': backtrack_count,
            'hesitation_count': session_data['hesitation_score'].sum() if 'hesitation_score' in session_data.columns else 0,
            'max_step_reached': session_data['step_number'].max(),
            'avg_scroll': session_data['scroll_depth'].mean() if 'scroll_depth' in session_data.columns else 50,
            'engagement': session_data['engagement_score'].mean() if 'engagement_score' in session_data.columns else 0.5,
            'drop_risk': session_data['drop_risk'].mean() if 'drop_risk' in session_data.columns else 0.5,
            'was_stalled': session_data['stalled'].max() if 'stalled' in session_data.columns else 0
        }
        
        # Get prediction
        features = prepare_features_for_prediction(session_features)
        if features is not None and inaction_model is not None:
            scaler = model_data.get('scaler')
            features_scaled = scaler.transform(features) if scaler else features
            probability = inaction_model.predict_proba(features_scaled)[0][1]
            risk_level, _ = get_risk_level(probability)
        else:
            probability = None
            risk_level = "Unknown"
        
        return jsonify({
            'success': True,
            'session_id': session_id,
            'outcome': session_data['outcome'].iloc[0],
            'inaction_reason': session_data['inaction_reason'].iloc[0] if 'inaction_reason' in session_data.columns else None,
            'steps': steps,
            'metrics': {
                'total_time_seconds': float(total_time),
                'avg_step_time_seconds': float(avg_step_time),
                'steps_completed': int(session_data['step_number'].max()),
                'has_hesitation': bool(has_hesitation),
                'backtrack_count': int(backtrack_count)
            },
            'prediction': {
                'inaction_probability': float(probability) if probability else None,
                'risk_level': risk_level
            }
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/funnel_stats', methods=['GET'])
def get_funnel_stats():
    """Get funnel statistics for visualization"""
    try:
        if data_cache is None:
            return jsonify({'error': 'Data not loaded'}), 404
        
        stages = ['Landing Page', 'Signup Form', 'Email Verification', 'Profile Setup', 'Feature Tour', 'Dashboard']
        users_per_stage = []
        
        for step in range(1, 7):
            users = data_cache[data_cache['step_number'] >= step]['user_id'].nunique()
            users_per_stage.append(int(users))
        
        # Calculate drop-off percentages
        drop_offs = []
        for i in range(len(users_per_stage) - 1):
            drop = users_per_stage[i] - users_per_stage[i + 1]
            drop_percent = (drop / users_per_stage[i] * 100) if users_per_stage[i] > 0 else 0
            drop_offs.append({
                'from_stage': stages[i],
                'to_stage': stages[i + 1],
                'drop_count': drop,
                'drop_percentage': round(drop_percent, 2)
            })
        
        return jsonify({
            'success': True,
            'stages': stages,
            'users_per_stage': users_per_stage,
            'total_users': users_per_stage[0] if users_per_stage else 0,
            'completion_rate': round((users_per_stage[-1] / users_per_stage[0] * 100) if users_per_stage[0] > 0 else 0, 2),
            'drop_offs': drop_offs,
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/reasons', methods=['GET'])
def get_reason_distribution():
    """Get distribution of inaction reasons"""
    try:
        if data_cache is None:
            return jsonify({'error': 'Data not loaded'}), 404
        
        if 'inaction_reason' not in data_cache.columns:
            return jsonify({'error': 'No reason data available'}), 404
        
        inactive_data = data_cache[data_cache['outcome'] == 'inactive']
        reason_counts = inactive_data['inaction_reason'].value_counts()
        
        reason_descriptions = {
            'ui_friction': 'UI elements confusing or hard to use',
            'cognitive_overload': 'Too many options or information',
            'confusion': 'Unclear next steps or instructions',
            'trust_issue': 'Privacy or security concerns',
            'low_intent': 'User was just browsing',
            'technical_glitch': 'Technical issues'
        }
        
        reasons_list = []
        for reason, count in reason_counts.items():
            reasons_list.append({
                'reason': reason,
                'count': int(count),
                'percentage': round(count / len(inactive_data) * 100, 2),
                'description': reason_descriptions.get(reason, 'Unknown reason')
            })
        
        return jsonify({
            'success': True,
            'total_inactive': int(len(inactive_data)),
            'reasons': reasons_list,
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/recent_sessions', methods=['GET'])
def get_recent_sessions():
    """Get recent high-risk sessions"""
    try:
        limit = int(request.args.get('limit', 10))
        
        if data_cache is None:
            return jsonify({'error': 'Data not loaded'}), 404
        
        # Get unique sessions
        sessions = data_cache.groupby('session_id').agg({
            'user_id': 'first',
            'outcome': 'first',
            'inaction_reason': 'first' if 'inaction_reason' in data_cache.columns else lambda x: None,
            'timestamp': 'max'
        }).reset_index()
        
        # Sort by timestamp
        sessions = sessions.sort_values('timestamp', ascending=False).head(limit)
        
        recent_sessions = []
        for _, row in sessions.iterrows():
            recent_sessions.append({
                'session_id': row['session_id'],
                'user_id': int(row['user_id']),
                'outcome': row['outcome'],
                'inaction_reason': row['inaction_reason'] if 'inaction_reason' in row else None,
                'timestamp': row['timestamp'].isoformat() if pd.notna(row['timestamp']) else None
            })
        
        return jsonify({
            'success': True,
            'sessions': recent_sessions,
            'count': len(recent_sessions),
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/model_info', methods=['GET'])
def get_model_info():
    """Get information about loaded models"""
    info = {
        'inaction_model': {
            'loaded': inaction_model is not None,
            'features': len(model_data.get('feature_columns', [])) if model_data else 0,
            'model_type': model_data.get('model_type', 'unknown') if model_data else None
        },
        'explanation_model': {
            'loaded': explanation_model is not None,
            'classes': joblib.load(EXPLANATION_MODEL_PATH).get('classes', []) if os.path.exists(EXPLANATION_MODEL_PATH) else []
        },
        'data_available': data_cache is not None,
        'timestamp': datetime.now().isoformat()
    }
    
    return jsonify(info)


# ============================================
# ERROR HANDLERS
# ============================================

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500


# ============================================
# MAIN ENTRY POINT
# ============================================

def run_api(host='0.0.0.0', port=5000, debug=False):
    """Run the Flask API server"""
    print("\n" + "="*60)
    print("🚀 ACTION-INACTION INTELLIGENCE API")
    print("="*60)
    print(f"   Host: {host}")
    print(f"   Port: {port}")
    print(f"   Debug: {debug}")
    print("="*60)
    
    print("\n📡 Available Endpoints:")
    print("   GET  /health              - Health check")
    print("   GET  /stats               - Overall statistics")
    print("   GET  /funnel_stats        - Funnel analysis")
    print("   GET  /reasons             - Reason distribution")
    print("   GET  /recent_sessions     - Recent sessions")
    print("   GET  /session/<id>        - Session analysis")
    print("   GET  /model_info          - Model information")
    print("   POST /predict             - Single prediction")
    print("   POST /batch_predict       - Batch predictions")
    print("\n" + "="*60)
    
    app.run(host=host, port=port, debug=debug)


if __name__ == '__main__':
    # Load models before starting
    load_models()
    
    # Run API
    run_api(host='0.0.0.0', port=5000, debug=True)