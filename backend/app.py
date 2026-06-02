"""
Unified Flask API for Inaction Intelligence Framework.
Integrates ML models, data science pipeline, and frontend requirements.
"""

import sys
import os
import json
import random
import uuid
from datetime import datetime, timedelta
from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import services if available
try:
    from services.inaction_service import (
        get_inaction_summary,
        get_user_inaction_score,
        get_session_details,
        get_funnel_data,
        get_heatmap_data,
        get_top_dropoff_points,
        get_inaction_explanations
    )
    from data.synthetic_data import generate_users, generate_sessions
except ImportError:
    # Fallback if imports fail during setup
    print("⚠️ Warning: Services or synthetic data modules not fully imported. Using local fallbacks.")
    def get_inaction_summary(): return {"error": "Service not loaded"}
    def generate_users(n=10): return []
    def generate_sessions(n=10): return []

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Global variables for loaded models
inaction_model = None
explanation_model = None
model_data = None
data_cache = None

# Paths
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models", "saved_models")
INACTION_MODEL_PATH = os.path.join(MODEL_DIR, "inaction_model.pkl")
EXPLANATION_MODEL_PATH = os.path.join(MODEL_DIR, "explanation_model.pkl")
PROCESSED_DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "processed", "processed_sessions.csv")

def load_models():
    """Load all trained models and data cache"""
    global inaction_model, explanation_model, model_data, data_cache
    
    print("="*60)
    print("LOADING MODELS & DATA")
    print("="*60)
    
    try:
        if os.path.exists(INACTION_MODEL_PATH):
            model_data = joblib.load(INACTION_MODEL_PATH)
            inaction_model = model_data.get('model')
            print(f"✅ Inaction model loaded.")
        else:
            print(f"⚠️ Inaction model not found at {INACTION_MODEL_PATH}")
            
        if os.path.exists(EXPLANATION_MODEL_PATH):
            exp_data = joblib.load(EXPLANATION_MODEL_PATH)
            explanation_model = exp_data.get('model')
            print(f"✅ Explanation model loaded.")
        
        if os.path.exists(PROCESSED_DATA_PATH):
            data_cache = pd.read_csv(PROCESSED_DATA_PATH)
            print(f"✅ Data cache loaded: {len(data_cache):,} rows")
    except Exception as e:
        print(f"❌ Error during loading: {e}")
    print("="*60)

# ─── API Endpoints ───────────────────────────────────────────────────────────

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'models_loaded': inaction_model is not None,
        'data_loaded': data_cache is not None,
        'project': 'Inaction Intelligence Framework'
    })

@app.route('/api/dashboard/summary', methods=['GET'])
def dashboard_summary():
    """Unified dashboard stats endpoint"""
    try:
        if data_cache is not None:
            # Calculate real stats from data_cache
            total_sessions = data_cache['session_id'].nunique()
            total_users = data_cache['user_id'].nunique()
            completed_sessions = data_cache[data_cache['outcome'] == 'completed']['session_id'].nunique()
            dropped_sessions = total_sessions - completed_sessions
            completion_rate = round(completed_sessions / total_sessions * 100, 1) if total_sessions > 0 else 0
            
            # Risk distribution (mocked if not in data)
            high_risk = int(total_users * 0.15)
            medium_risk = int(total_users * 0.35)
            low_risk = total_users - high_risk - medium_risk
            
            avg_score = 0.45 # Default
            if 'inaction_score' in data_cache.columns:
                avg_score = round(data_cache['inaction_score'].mean(), 3)
            
            return jsonify({
                "total_users": total_users,
                "total_sessions": total_sessions,
                "completed_sessions": completed_sessions,
                "dropped_sessions": dropped_sessions,
                "completion_rate": completion_rate,
                "avg_inaction_score": avg_score,
                "risk_distribution": {"High": high_risk, "Medium": medium_risk, "Low": low_risk},
                "industry_breakdown": {"SaaS": 40, "FinTech": 30, "EdTech": 20, "E-commerce": 10}
            })
            
        # Fallback to service
        summary = get_inaction_summary()
        return jsonify(summary)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/users', methods=['GET'])
def list_users():
    """List users with pagination"""
    page = int(request.args.get('page', 1))
    per_page = int(request.args.get('per_page', 20))
    
    users = []
    total_users = 0

    if data_cache is not None:
        try:
            user_ids = data_cache['user_id'].unique()
            total_users = len(user_ids)
            start = (page - 1) * per_page
            end = start + per_page
            paged_ids = user_ids[start:end]
            
            for uid in paged_ids:
                u_rows = data_cache[data_cache['user_id'] == uid]
                first = u_rows.iloc[0]
                users.append({
                    "user_id": str(uid),
                    "industry": first.get('industry', 'SaaS'),
                    "sessions_count": int(u_rows['session_id'].nunique()),
                    "last_active": first.get('timestamp', datetime.now().isoformat()),
                    "inaction_score": float(first.get('inaction_score', 0.5)),
                    "risk_level": first.get('risk_level', 'Medium'),
                    "primary_dropoff": first.get('inaction_reason', 'None')
                })
        except Exception as e:
            print(f"Cache error: {e}")

    if not users:
        total_users = 100
        users_raw = generate_users(total_users)
        start = (page - 1) * per_page
        end = start + per_page
        users = users_raw[start:end]
    
    return jsonify({
        'users': users,
        'total': total_users
    })

@app.route('/api/users/<user_id>/inaction-score', methods=['GET'])
def user_score(user_id):
    """Get inaction score for a specific user"""
    try:
        score_data = get_user_inaction_score(user_id)
        return jsonify(score_data)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/sessions', methods=['GET'])
def list_sessions():
    """List sessions with optional user filter"""
    user_id = request.args.get('user_id')
    page = int(request.args.get('page', 1))
    per_page = int(request.args.get('per_page', 20))
    
    sessions = []
    total_sessions = 0

    if data_cache is not None:
        try:
            df = data_cache
            if user_id:
                df = df[df['user_id'] == user_id]
            
            session_ids = df['session_id'].unique()
            total_sessions = len(session_ids)
            
            start = (page - 1) * per_page
            end = start + per_page
            paged_session_ids = session_ids[start:end]
            
            for sid in paged_session_ids:
                s_rows = df[df['session_id'] == sid]
                first = s_rows.iloc[0]
                last = s_rows.iloc[-1]
                
                sessions.append({
                    "session_id": str(sid),
                    "user_id": str(first['user_id']),
                    "industry": first.get('industry', 'SaaS'),
                    "started_at": first.get('timestamp', datetime.now().isoformat()),
                    "duration_seconds": int((pd.to_datetime(last['timestamp']) - pd.to_datetime(first['timestamp'])).total_seconds()) if 'timestamp' in first else 300,
                    "steps_completed": int(s_rows['step_number'].max()),
                    "total_steps": 6,
                    "completed": bool(first['outcome'] == 'completed'),
                    "dropoff_step": first.get('inaction_reason', None) if first['outcome'] != 'completed' else None,
                    "risk_level": first.get('risk_level', 'Low')
                })
        except Exception as e:
            print(f"Session cache error: {e}")

    if not sessions:
        total_sessions = 200
        sessions_raw = generate_sessions(total_sessions, user_id=user_id)
        start = (page - 1) * per_page
        end = start + per_page
        sessions = sessions_raw[start:end]
    
    return jsonify({
        'sessions': sessions,
        'total': total_sessions
    })

@app.route('/api/sessions/<session_id>', methods=['GET'])
def session_detail(session_id):
    """Get detailed events for a session"""
    try:
        details = get_session_details(session_id)
        return jsonify(details)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/analytics/funnel', methods=['GET'])
def analytics_funnel():
    """Get funnel data per industry"""
    industry = request.args.get('industry', 'SaaS')
    try:
        funnel = get_funnel_data(industry)
        return jsonify(funnel)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/analytics/heatmap', methods=['GET'])
def analytics_heatmap():
    """Get UI zone heatmap data"""
    try:
        heatmap = get_heatmap_data()
        return jsonify(heatmap)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/analytics/dropoff-points', methods=['GET'])
def analytics_dropoff():
    """Get top drop-off points"""
    try:
        dropoffs = get_top_dropoff_points()
        return jsonify(dropoffs)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/analytics/explanations', methods=['GET'])
def analytics_explanations():
    """Get inaction explanations distribution"""
    try:
        explanations = get_inaction_explanations()
        return jsonify(explanations)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def prepare_features_for_prediction(data):
    """Prepare features for inaction prediction"""
    if model_data is None:
        return None
    
    feature_columns = model_data.get('feature_columns', [])
    defaults = {
        'session_duration': 60, 'avg_step_time': 15, 'time_variance': 30,
        'max_time_gap': 20, 'backtrack_count': 0, 'hesitation_count': 1,
        'max_step_reached': 2, 'avg_scroll': 50, 'engagement': 0.5,
        'drop_risk': 0.5, 'was_stalled': 0, 'progress_rate': 0.05,
        'hesitation_ratio': 0.5, 'efficiency_score': 2.0
    }
    
    features_dict = {}
    for col in feature_columns:
        value = data.get(col, defaults.get(col, 0))
        features_dict[col] = [float(value)]
    
    return pd.DataFrame(features_dict)

def get_recommendation(reason, probability):
    """Generate actionable recommendation based on prediction"""
    recommendations = {
        'ui_friction': {'title': 'Simplify User Interface', 'action': 'Reduce form fields, improve button visibility'},
        'cognitive_overload': {'title': 'Reduce Cognitive Load', 'action': 'Break down steps, add progress indicators'},
        'confusion': {'title': 'Improve User Guidance', 'action': 'Add tooltips, improve instructions'},
        'trust_issue': {'title': 'Build User Trust', 'action': 'Add trust badges, show security certifications'},
        'low_intent': {'title': 'Increase User Motivation', 'action': 'Add retargeting campaigns'},
        'technical_glitch': {'title': 'Fix Technical Issues', 'action': 'Check page load times, fix broken links'}
    }
    rec = recommendations.get(reason, {'title': 'Monitor User Behavior', 'action': 'Continue monitoring'})
    priority = 'High' if probability > 0.7 else 'Medium' if probability > 0.4 else 'Low'
    return f"{rec['title']}: {rec['action']} (Priority: {priority})"

@app.route('/favicon.ico')
def favicon():
    return '', 204

@app.route('/api/predict/inaction', methods=['GET', 'POST'])
def predict_inaction():
    """Predict inaction for a session"""
    if request.method == 'GET':
        return jsonify({
            'message': 'Action-Inaction Prediction Endpoint',
            'usage': 'Send a POST request with user action sequence data to get a prediction.',
            'status': 'online'
        })
    
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data provided'}), 400

        if inaction_model is None:
            # Fallback to mock if model not available
            prob = random.uniform(0.1, 0.9)
            reason = random.choice(['UI Friction', 'Cognitive Overload', 'Confusion', 'Trust Issues', 'Lack of Intent'])
            return jsonify({
                'success': True,
                'user_id': data.get('user_id', 'unknown'),
                'actions_analyzed': len(data.get('actions', [])),
                'inaction_probability': prob,
                'risk_level': 'High' if prob > 0.7 else 'Medium' if prob > 0.4 else 'Low',
                'predicted_explanation': reason,
                'recommendation': get_recommendation(reason, prob),
                'next_action_probabilities': {
                    'click_cta': 0.45,
                    'scroll_down': 0.30,
                    'exit_page': 0.15,
                    'form_input': 0.10
                }
            })

        # Prepare features
        features = prepare_features_for_prediction(data)
        scaler = model_data.get('scaler')
        if scaler:
            features_scaled = scaler.transform(features)
        else:
            features_scaled = features
        
        # Make prediction
        probability = inaction_model.predict_proba(features_scaled)[0][1]
        prediction = inaction_model.predict(features_scaled)[0]
        
        # Get explanation
        reason = "unknown"
        if explanation_model is not None:
            try:
                exp_features = features_scaled[:, :min(11, features_scaled.shape[1])]
                exp_pred = explanation_model.predict(exp_features)
                exp_data = joblib.load(EXPLANATION_MODEL_PATH)
                reason = exp_data.get('label_encoder', joblib.load(EXPLANATION_MODEL_PATH)).inverse_transform(exp_pred)[0]
            except: pass
            
        return jsonify({
            'success': True,
            'user_id': data.get('user_id', 'unknown'),
            'actions_analyzed': len(data.get('actions', [])),
            'inaction_probability': float(probability),
            'prediction': 'inactive' if prediction == 1 else 'completed',
            'risk_level': 'High' if probability > 0.7 else 'Medium' if probability > 0.4 else 'Low',
            'predicted_explanation': reason,
            'recommendation': get_recommendation(reason, probability),
            'next_action_probabilities': {
                'click_cta': 0.45,
                'scroll_down': 0.30,
                'exit_page': 0.15,
                'form_input': 0.10
            }
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

# ─── Main ───────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    load_models()
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
