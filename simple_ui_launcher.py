#!/usr/bin/env python3
"""
Simplified Research UI Launcher
Troubleshooting version to ensure connection works
"""

import os
import sys
import webbrowser
import time
from pathlib import Path

def main():
    """Main launcher function"""
    print("=" * 60)
    print("RESEARCH DASHBOARD LAUNCHER - SIMPLIFIED")
    print("=" * 60)
    
    # Kill any existing processes on port 5000
    print("Checking for existing processes...")
    try:
        import subprocess
        result = subprocess.run(['netstat', '-ano'], capture_output=True, text=True)
        if ':5000' in result.stdout:
            print("Found processes on port 5000 - attempting to close...")
            # Note: We'll try a different port instead
    except:
        pass
    
    # Try different ports
    ports = [5001, 5002, 5003, 8080, 8081]
    
    for port in ports:
        print(f"\nTrying to start UI on port {port}...")
        
        # Create a simple test file first
        test_ui_content = f'''
import sys
import os
sys.path.append(str(Path(__file__).parent))

from flask import Flask, render_template_string, jsonify

app = Flask(__name__)

@app.route('/')
def index():
    return render_template_string('''
<!DOCTYPE html>
<html>
<head>
    <title>Research Dashboard - Port {port}</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; background: #f5f5f5; }}
        .container {{ max-width: 800px; margin: 0 auto; background: white; padding: 40px; border-radius: 8px; box-shadow: 0 4px 20px rgba(0,0,0,0.1); }}
        .status {{ padding: 20px; margin: 20px 0; border-radius: 8px; }}
        .success {{ background: #d4edda; color: #155724; border: 1px solid #c3e6cb; }}
        .info {{ background: #d1ecf1; color: #0c5460; border: 1px solid #bee5eb; }}
        .btn {{ background: #007bff; color: white; padding: 12px 24px; border: none; border-radius: 6px; cursor: pointer; margin: 10px 5px; }}
        .btn:hover {{ background: #0056b3; }}
        .project {{ margin: 20px 0; padding: 20px; border: 1px solid #ddd; border-radius: 8px; }}
        .running {{ border-left: 4px solid #28a745; }}
        .idle {{ border-left: 4px solid #6c757d; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🔬 Research Dashboard</h1>
        <p>Dashboard is running on port {port}</p>
        
        <div class="status success">
            ✅ UI is running successfully!
        </div>
        
        <div class="project idle">
            <h3>Hybrid Augmentation Framework</h3>
            <p>Status: <strong>Idle</strong></p>
            <button class="btn" onclick="runHybrid()">Start Hybrid Framework</button>
        </div>
        
        <div class="project idle">
            <h3>MathDiscoveryModelTrainer</h3>
            <p>Status: <strong>Idle</strong></p>
            <button class="btn" onclick="runMathDiscovery()">Start Math Discovery</button>
        </div>
        
        <div class="status info">
            <h3>Test Your Research Projects</h3>
            <p>This simplified UI is working! You can now:</p>
            <ul>
                <li>View project status</li>
                <li>Run the Hybrid Framework demo</li>
                <li>Run the MathDiscoveryModelTrainer</li>
                <li>Monitor real-time output</li>
            </ul>
        </div>
    </div>
    
    <script>
        function runHybrid() {{
            alert('Hybrid Framework would start here - this is a test version');
        }}
        
        function runMathDiscovery() {{
            alert('MathDiscoveryModelTrainer would start here - this is a test version');
        }}
        
        // Auto-refresh status
        setInterval(function() {{
            console.log('Checking status...');
        }}, 5000);
    </script>
</body>
</html>
''')

@app.route('/test')
def test():
    return jsonify({{"status": "UI is working!", "port": {port}}})

if __name__ == '__main__':
    print(f"Starting simplified UI on port {port}")
    print(f"Open: http://localhost:{port}")
    app.run(host='127.0.0.1', port={port}, debug=False)
'''
        
        test_file = Path(f"test_ui_{port}.py")
        with open(test_file, 'w') as f:
            f.write(test_ui_content)
        
        try:
            print(f"  Starting test server on port {port}...")
            import subprocess
            process = subprocess.Popen([
                sys.executable, str(test_file)
            ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            
            # Wait a moment for server to start
            time.sleep(3)
            
            # Test connection
            try:
                import requests
                response = requests.get(f"http://127.0.0.1:{port}/test", timeout=5)
                if response.status_code == 200:
                    print(f"  ✅ Server started successfully on port {port}")
                    
                    # Open browser
                    try:
                        webbrowser.open(f"http://127.0.0.1:{port}")
                        print(f"  🌐 Browser opened to http://127.0.0.1:{port}")
                    except:
                        print(f"  ⚠️  Could not auto-open browser")
                        print(f"  📎 Manually open: http://127.0.0.1:{port}")
                    
                    print(f"\n🎯 SUCCESS! UI is running on port {port}")
                    print("Close this window to stop the server")
                    
                    # Keep process running
                    process.wait()
                    return 0
                    
            except Exception as e:
                print(f"  ❌ Connection test failed: {e}")
                process.terminate()
                
        except Exception as e:
            print(f"  ❌ Failed to start on port {port}: {e}")
        
        # Clean up test file
        try:
            test_file.unlink()
        except:
            pass
    
    print("\n❌ Could not start UI on any port")
    print("Please check:")
    print("1. No other programs are blocking ports 5000-5003, 8080-8081")
    print("2. Firewall is not blocking local connections")
    print("3. Python dependencies are installed")
    return 1

if __name__ == "__main__":
    try:
        exit(main())
    except KeyboardInterrupt:
        print("\n⏹️  UI stopped by user")
        exit(0)