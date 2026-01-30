#!/usr/bin/env python3
"""
Research UI Launcher
Simple script to start the research dashboard
"""

import sys
import subprocess
from pathlib import Path

def main():
    """Main launcher function"""
    print("=" * 60)
    print("RESEARCH DASHBOARD LAUNCHER")
    print("=" * 60)
    
    # Check if UI requirements are installed
    try:
        import flask
        import flask_socketio
        print("[OK] UI dependencies available")
    except ImportError as e:
        print(f"[ERROR] Missing UI dependencies: {e}")
        print("Installing UI dependencies...")
        try:
            subprocess.check_call([
                sys.executable, "-m", "pip", "install", 
                "-r", "ui_requirements.txt"
            ])
            print("[OK] UI dependencies installed")
        except subprocess.CalledProcessError:
            print("[ERROR] Failed to install UI dependencies")
            print("Please run: pip install -r ui_requirements.txt")
            return 1
    
    # Check if research projects exist
    research_root = Path(__file__).parent
    hybrid_demo = research_root / "demo.py"
    math_discovery = research_root / "MathDiscoveryModelTrainer"
    
    if not hybrid_demo.exists():
        print(f"[WARNING] Hybrid Framework demo not found at: {hybrid_demo}")
    
    if not math_discovery.exists():
        print(f"[WARNING] MathDiscoveryModelTrainer not found at: {math_discovery}")
    
    print("\nStarting Research UI...")
    print("Open http://localhost:5000 in your browser")
    print("Press Ctrl+C to stop the server")
    print("=" * 60)
    
    # Start the UI
    try:
        subprocess.run([sys.executable, "research_ui.py"])
    except KeyboardInterrupt:
        print("\n[STOPPED] Research UI stopped by user")
    except Exception as e:
        print(f"\n[ERROR] Error starting UI: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())