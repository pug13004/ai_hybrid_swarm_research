#!/usr/bin/env python3
"""
Research UI - Web interface for controlling research projects
Provides dashboard for Hybrid Augmentation Framework and MathDiscoveryModelTrainer
"""

import os
import sys
import json
import subprocess
import threading
import queue
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Generator

from flask import Flask, render_template, request, jsonify, Response, stream_with_context
from flask_socketio import SocketIO, emit

# Plotly imports are optional - only needed if we want to generate server-side plots
try:
    import plotly.graph_objs as go
    import plotly.utils
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

# Add research directories to path
sys.path.append(str(Path(__file__).parent / "MathDiscoveryModelTrainer"))
sys.path.append(str(Path(__file__).parent))

app = Flask(__name__)
app.config['SECRET_KEY'] = 'research_ui_secret_key'
socketio = SocketIO(app, cors_allowed_origins="*")

# Global state management
class ResearchState:
    def __init__(self):
        self.running_processes = {}
        self.output_queues = {}
        self.project_status = {
            'hybrid_framework': {'status': 'idle', 'last_run': None, 'results': {}},
            'math_discovery': {'status': 'idle', 'last_run': None, 'results': {}}
        }
        self.current_logs = []
        
state = ResearchState()

class ProjectController:
    """Controller for managing research projects"""
    
    @staticmethod
    def get_hybrid_framework_config():
        """Get available configuration options for Hybrid Augmentation Framework"""
        return {
            'models': ['efficientnet_v2_s', 'efficientnet_v2_m', 'efficientnet_v2_l'],
            'optimizers': ['adam', 'adabelief', 'sam_adabelief', 'sam'],
            'loss_functions': ['crossentropy', 'focal', 'label_smoothing', 'combined_focal_label_smoothing'],
            'batch_sizes': [16, 32, 64, 128],
            'learning_rates': [1e-4, 5e-4, 1e-3, 5e-3, 1e-2],
            'epochs': [10, 50, 100, 200],
            'mixed_precision': [True, False],
            'gradient_checkpointing': [True, False]
        }
    
    @staticmethod
    def get_math_discovery_config():
        """Get available configuration options for MathDiscoveryModelTrainer"""
        return {
            'domains': [
                'optimal_transport', 'information_geometry', 'tropical_algebra',
                'symplectic_geometry', 'topology', 'category_theory',
                'algebraic_topology', 'geometric_deep_learning', 'information_theory'
            ],
            'max_cycles': [1, 3, 5, 10],
            'cycle_intervals': [5, 10, 20, 30],
            'complexity_levels': ['easy', 'medium', 'hard'],
            'verification_methods': ['sympy', 'z3', 'lean4'],
            'resource_limits': {
                'gpu_memory': [4, 6, 8],
                'system_ram': [8, 12, 16]
            }
        }
    
    @staticmethod
    def run_hybrid_framework(config: Dict) -> Generator[str, None, None]:
        """Run Hybrid Augmentation Framework with given config"""
        try:
            # Change to main research directory
            os.chdir(Path(__file__).parent)
            
            # Build command line arguments
            cmd = ['python', 'demo.py']
            
            if config.get('model'):
                cmd.extend(['--model', config['model']])
            if config.get('device'):
                cmd.extend(['--device', config['device']])
            if config.get('skip_hyperopt'):
                cmd.append('--skip-hyperopt')
            
            yield f"[INFO] Starting Hybrid Augmentation Framework...\n"
            yield f"[INFO] Command: {' '.join(cmd)}\n"
            
            # Run the process
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                universal_newlines=True
            )
            
            # Stream output
            if process.stdout:
                for line in iter(process.stdout.readline, ''):
                    if line.strip():
                        yield line.strip() + '\n'
                process.stdout.close()
            return_code = process.wait()
            
            if return_code == 0:
                yield f"[SUCCESS] Hybrid Framework completed successfully\n"
            else:
                yield f"[ERROR] Hybrid Framework failed with return code {return_code}\n"
                
        except Exception as e:
            yield f"[ERROR] Failed to run Hybrid Framework: {str(e)}\n"
    
    @staticmethod
    def run_math_discovery(config: Dict) -> Generator[str, None, None]:
        """Run MathDiscoveryModelTrainer with given config"""
        try:
            # Change to MathDiscoveryModelTrainer directory
            md_dir = Path(__file__).parent / "MathDiscoveryModelTrainer"
            os.chdir(md_dir)
            
            # Choose which script to run
            script = config.get('script', 'continuous_runner_fixed.py')
            cmd = ['python', script]
            
            yield f"[INFO] Starting MathDiscoveryModelTrainer...\n"
            yield f"[INFO] Script: {script}\n"
            yield f"[INFO] Working directory: {md_dir}\n"
            
            # Run the process
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                universal_newlines=True
            )
            
            # Stream output
            if process.stdout:
                for line in iter(process.stdout.readline, ''):
                    if line.strip():
                        yield line.strip() + '\n'
                process.stdout.close()
            return_code = process.wait()
            
            if return_code == 0:
                yield f"[SUCCESS] MathDiscoveryModelTrainer completed successfully\n"
            else:
                yield f"[ERROR] MathDiscoveryModelTrainer failed with return code {return_code}\n"
                
        except Exception as e:
            yield f"[ERROR] Failed to run MathDiscoveryModelTrainer: {str(e)}\n"

# Web Routes
@app.route('/')
def index():
    """Main dashboard page"""
    return render_template('index.html')

@app.route('/api/status')
def get_status():
    """Get current status of all projects"""
    return jsonify(state.project_status)

@app.route('/api/config/hybrid_framework')
def get_hybrid_config():
    """Get Hybrid Augmentation Framework configuration options"""
    return jsonify(ProjectController.get_hybrid_framework_config())

@app.route('/api/config/math_discovery')
def get_math_discovery_config():
    """Get MathDiscoveryModelTrainer configuration options"""
    return jsonify(ProjectController.get_math_discovery_config())

@app.route('/api/run/hybrid_framework', methods=['POST'])
def run_hybrid_framework():
    """Run Hybrid Augmentation Framework"""
    config = request.json
    
    if state.project_status['hybrid_framework']['status'] == 'running':
        return jsonify({'error': 'Hybrid Framework is already running'}), 400
    
    state.project_status['hybrid_framework']['status'] = 'running'
    state.project_status['hybrid_framework']['last_run'] = datetime.now().isoformat()
    
    def run_and_stream():
        try:
            for output in ProjectController.run_hybrid_framework(config):
                socketio.emit('hybrid_output', {'data': output})
                time.sleep(0.1)  # Prevent overwhelming the client
        finally:
            state.project_status['hybrid_framework']['status'] = 'idle'
            socketio.emit('hybrid_status', {'status': 'idle'})
    
    # Start in background thread
    thread = threading.Thread(target=run_and_stream)
    thread.daemon = True
    thread.start()
    
    return jsonify({'message': 'Hybrid Framework started'})

@app.route('/api/run/math_discovery', methods=['POST'])
def run_math_discovery():
    """Run MathDiscoveryModelTrainer"""
    config = request.json
    
    if state.project_status['math_discovery']['status'] == 'running':
        return jsonify({'error': 'MathDiscoveryModelTrainer is already running'}), 400
    
    state.project_status['math_discovery']['status'] = 'running'
    state.project_status['math_discovery']['last_run'] = datetime.now().isoformat()
    
    def run_and_stream():
        try:
            for output in ProjectController.run_math_discovery(config):
                socketio.emit('math_discovery_output', {'data': output})
                time.sleep(0.1)  # Prevent overwhelming the client
        finally:
            state.project_status['math_discovery']['status'] = 'idle'
            socketio.emit('math_discovery_status', {'status': 'idle'})
    
    # Start in background thread
    thread = threading.Thread(target=run_and_stream)
    thread.daemon = True
    thread.start()
    
    return jsonify({'message': 'MathDiscoveryModelTrainer started'})

@app.route('/api/results/<project>')
def get_results(project):
    """Get results for a specific project"""
    if project == 'hybrid_framework':
        results_path = Path(__file__).parent / "hybrid_augmentation_framework" / "results"
    elif project == 'math_discovery':
        results_path = Path(__file__).parent / "MathDiscoveryModelTrainer" / "knowledge_base"
    else:
        return jsonify({'error': 'Unknown project'}), 400
    
    results = []
    if results_path.exists():
        for file_path in results_path.glob("*.json"):
            try:
                with open(file_path, 'r') as f:
                    data = json.load(f)
                    results.append({
                        'filename': file_path.name,
                        'modified': datetime.fromtimestamp(file_path.stat().st_mtime).isoformat(),
                        'size': file_path.stat().st_size,
                        'data': data
                    })
            except Exception as e:
                results.append({
                    'filename': file_path.name,
                    'error': str(e)
                })
    
    # Sort by modification time (newest first)
    results.sort(key=lambda x: x.get('modified', ''), reverse=True)
    
    return jsonify(results[:20])  # Return latest 20 results

@app.route('/api/logs')
def get_logs():
    """Get recent logs"""
    return jsonify(state.current_logs[-100:])  # Return last 100 log entries

# WebSocket events
@socketio.on('connect')
def handle_connect():
    """Handle client connection"""
    emit('connected', {'data': 'Connected to Research UI'})

@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection"""
    print('Client disconnected')

@socketio.on('get_status')
def handle_get_status():
    """Handle status request"""
    emit('status_update', state.project_status)

if __name__ == '__main__':
    # Create templates directory if it doesn't exist
    templates_dir = Path(__file__).parent / "templates"
    templates_dir.mkdir(exist_ok=True)
    
    # Create static directory if it doesn't exist
    static_dir = Path(__file__).parent / "static"
    static_dir.mkdir(exist_ok=True)
    
    print("Starting Research UI...")
    print(f"Templates directory: {templates_dir}")
    print(f"Static directory: {static_dir}")
    print("Open http://localhost:5000 in your browser")
    
    socketio.run(app, host='0.0.0.0', port=5000, debug=True)