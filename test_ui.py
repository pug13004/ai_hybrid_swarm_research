#!/usr/bin/env python3
"""
Test script for Research UI functionality
"""

import requests
import time
import json

def test_ui_endpoints():
    """Test all UI API endpoints"""
    base_url = "http://localhost:5000"
    
    print("=" * 50)
    print("Testing Research UI Endpoints")
    print("=" * 50)
    
    # Test 1: Main page
    try:
        response = requests.get(f"{base_url}/")
        print(f"✅ Main page: {response.status_code}")
    except Exception as e:
        print(f"❌ Main page: {e}")
        return False
    
    # Test 2: Status endpoint
    try:
        response = requests.get(f"{base_url}/api/status")
        print(f"✅ Status endpoint: {response.status_code}")
        data = response.json()
        print(f"   Projects: {list(data.keys())}")
    except Exception as e:
        print(f"❌ Status endpoint: {e}")
    
    # Test 3: Hybrid config
    try:
        response = requests.get(f"{base_url}/api/config/hybrid_framework")
        print(f"✅ Hybrid config: {response.status_code}")
        config = response.json()
        print(f"   Available models: {len(config.get('models', []))}")
    except Exception as e:
        print(f"❌ Hybrid config: {e}")
    
    # Test 4: Math discovery config
    try:
        response = requests.get(f"{base_url}/api/config/math_discovery")
        print(f"✅ Math discovery config: {response.status_code}")
        config = response.json()
        print(f"   Available domains: {len(config.get('domains', []))}")
    except Exception as e:
        print(f"❌ Math discovery config: {e}")
    
    # Test 5: Results endpoint (hybrid)
    try:
        response = requests.get(f"{base_url}/api/results/hybrid_framework")
        print(f"✅ Hybrid results: {response.status_code}")
    except Exception as e:
        print(f"❌ Hybrid results: {e}")
    
    # Test 6: Results endpoint (math discovery)
    try:
        response = requests.get(f"{base_url}/api/results/math_discovery")
        print(f"✅ Math discovery results: {response.status_code}")
    except Exception as e:
        print(f"❌ Math discovery results: {e}")
    
    # Test 7: Logs endpoint
    try:
        response = requests.get(f"{base_url}/api/logs")
        print(f"✅ Logs endpoint: {response.status_code}")
    except Exception as e:
        print(f"❌ Logs endpoint: {e}")
    
    print("=" * 50)
    print("UI Endpoint Tests Complete")
    print("=" * 50)
    return True

def test_hybrid_framework_run():
    """Test running Hybrid Framework (quick test)"""
    base_url = "http://localhost:5000"
    
    print("\nTesting Hybrid Framework Run...")
    
    config = {
        "model": "efficientnet_v2_s",
        "optimizer": "adam",
        "loss": "crossentropy",
        "device": "cpu",  # Use CPU for testing
        "skip_hyperopt": True  # Skip to speed up test
    }
    
    try:
        response = requests.post(
            f"{base_url}/api/run/hybrid_framework",
            json=config,
            timeout=5
        )
        print(f"✅ Hybrid Framework start: {response.status_code}")
        result = response.json()
        print(f"   Message: {result.get('message', 'No message')}")
        return True
    except Exception as e:
        print(f"❌ Hybrid Framework start: {e}")
        return False

def test_math_discovery_run():
    """Test running Math Discovery ModelTrainer"""
    base_url = "http://localhost:5000"
    
    print("\nTesting Math Discovery ModelTrainer...")
    
    config = {
        "script": "continuous_runner_fixed.py",
        "max_cycles": 1,  # Just one cycle for testing
        "cycle_interval": 5  # Short interval
    }
    
    try:
        response = requests.post(
            f"{base_url}/api/run/math_discovery",
            json=config,
            timeout=5
        )
        print(f"✅ Math Discovery start: {response.status_code}")
        result = response.json()
        print(f"   Message: {result.get('message', 'No message')}")
        return True
    except Exception as e:
        print(f"❌ Math Discovery start: {e}")
        return False

def main():
    """Main test function"""
    print("Research UI Test Suite")
    print("Make sure the UI is running on http://localhost:5000")
    print("Press Enter to continue...")
    input()
    
    # Test endpoints
    if not test_ui_endpoints():
        print("UI not responding. Please start it first:")
        print("python start_ui.py")
        return 1
    
    # Test running projects (optional, can be long-running)
    print("\nDo you want to test running projects? (may take time) [y/N]:")
    response = input().strip().lower()
    
    if response == 'y':
        test_hybrid_framework_run()
        time.sleep(2)
        test_math_discovery_run()
    
    print("\n✅ All tests completed!")
    return 0

if __name__ == "__main__":
    exit(main())