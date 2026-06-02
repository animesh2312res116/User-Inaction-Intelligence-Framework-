"""
Test script for API endpoints
Run this after starting the API server
"""

import requests
import json
import time

BASE_URL = "http://localhost:5000"

def test_health():
    """Test health endpoint"""
    print("\n📡 Testing Health Endpoint...")
    response = requests.get(f"{BASE_URL}/health")
    print(f"   Status: {response.status_code}")
    print(f"   Response: {response.json()}")
    return response.status_code == 200

def test_predict():
    """Test prediction endpoint"""
    print("\n🎯 Testing Prediction Endpoint...")
    
    test_data = {
        "session_id": "test_session_001",
        "time_gap": 45,
        "repeat_step": 2,
        "time_spent": 30,
        "hesitation_count": 3,
        "engagement": 0.35,
        "max_step_reached": 2
    }
    
    response = requests.post(
        f"{BASE_URL}/predict",
        json=test_data,
        headers={"Content-Type": "application/json"}
    )
    
    print(f"   Status: {response.status_code}")
    if response.status_code == 200:
        result = response.json()
        print(f"   Inaction Probability: {result.get('inaction_probability', 'N/A')}")
        print(f"   Risk Level: {result.get('risk_level', 'N/A')}")
        print(f"   Reason: {result.get('reason', 'N/A')}")
        print(f"   Recommendation: {result.get('recommendation', 'N/A')[:100]}...")
    
    return response.status_code == 200

def test_stats():
    """Test stats endpoint"""
    print("\n📊 Testing Stats Endpoint...")
    response = requests.get(f"{BASE_URL}/stats")
    print(f"   Status: {response.status_code}")
    
    if response.status_code == 200:
        data = response.json()
        print(f"   Total Sessions: {data.get('total_sessions', 'N/A')}")
        print(f"   Total Users: {data.get('total_users', 'N/A')}")
        print(f"   Inactive Rate: {data.get('inactive_rate', 'N/A')}%")
    
    return response.status_code == 200

def test_funnel_stats():
    """Test funnel stats endpoint"""
    print("\n📈 Testing Funnel Stats Endpoint...")
    response = requests.get(f"{BASE_URL}/funnel_stats")
    print(f"   Status: {response.status_code}")
    
    if response.status_code == 200:
        data = response.json()
        print(f"   Total Users: {data.get('total_users', 'N/A')}")
        print(f"   Completion Rate: {data.get('completion_rate', 'N/A')}%")
        print(f"   Stages: {len(data.get('stages', []))}")
    
    return response.status_code == 200

def test_batch_predict():
    """Test batch prediction endpoint"""
    print("\n🔄 Testing Batch Prediction Endpoint...")
    
    test_data = {
        "sessions": [
            {"session_id": "sess_001", "time_gap": 30, "engagement": 0.5},
            {"session_id": "sess_002", "time_gap": 60, "engagement": 0.3},
            {"session_id": "sess_003", "time_gap": 15, "engagement": 0.8}
        ]
    }
    
    response = requests.post(
        f"{BASE_URL}/batch_predict",
        json=test_data,
        headers={"Content-Type": "application/json"}
    )
    
    print(f"   Status: {response.status_code}")
    if response.status_code == 200:
        data = response.json()
        print(f"   Total Predictions: {data.get('total_sessions', 0)}")
    
    return response.status_code == 200

def test_model_info():
    """Test model info endpoint"""
    print("\n🤖 Testing Model Info Endpoint...")
    response = requests.get(f"{BASE_URL}/model_info")
    print(f"   Status: {response.status_code}")
    
    if response.status_code == 200:
        data = response.json()
        print(f"   Inaction Model Loaded: {data.get('inaction_model', {}).get('loaded', False)}")
        print(f"   Explanation Model Loaded: {data.get('explanation_model', {}).get('loaded', False)}")
    
    return response.status_code == 200

def run_all_tests():
    """Run all API tests"""
    print("="*60)
    print("API TEST SUITE")
    print("="*60)
    
    # Wait for API to start
    print("\n⏳ Waiting for API server...")
    time.sleep(2)
    
    tests = [
        ("Health Check", test_health),
        ("Prediction", test_predict),
        ("Statistics", test_stats),
        ("Funnel Stats", test_funnel_stats),
        ("Batch Prediction", test_batch_predict),
        ("Model Info", test_model_info)
    ]
    
    results = []
    for name, test_func in tests:
        try:
            success = test_func()
            results.append((name, success))
        except Exception as e:
            print(f"   Error: {e}")
            results.append((name, False))
    
    print("\n" + "="*60)
    print("TEST RESULTS SUMMARY")
    print("="*60)
    
    for name, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"   {status} - {name}")
    
    total = len(results)
    passed = sum(1 for _, s in results if s)
    print(f"\n   Total: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! API is working correctly.")
    else:
        print("\n⚠️ Some tests failed. Check API server status.")

if __name__ == "__main__":
    run_all_tests()