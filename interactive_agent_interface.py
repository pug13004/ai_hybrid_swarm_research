#!/usr/bin/env python3
"""
Interactive Multi-Domain AI Agent Interface
Web-based interface for interacting with the revolutionary multi-domain AI agent
"""

import json
import numpy as np
import asyncio
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import asdict
import time

from flask import Flask, render_template, request, jsonify, Response, stream_with_context
from flask_socketio import SocketIO, emit
import plotly.graph_objs as go
import plotly.utils

# Import our multi-domain AI agent
from multi_domain_ai_agent import MultiDomainAIAgent, create_test_data

app = Flask(__name__)
app.config['SECRET_KEY'] = 'multi_domain_ai_agent_secret'
socketio = SocketIO(app, cors_allowed_origins="*")

# Global agent instance
agent = None
agent_status = {
    'initialized': False,
    'components_loaded': False,
    'ready': False,
    'last_benchmark': None,
    'performance_history': []
}

class AgentInterfaceManager:
    """Manager for the interactive agent interface"""
    
    def __init__(self):
        self.agent = None
        self.benchmark_history = []
        self.active_requests = {}
        
    def initialize_agent(self):
        """Initialize the multi-domain AI agent"""
        try:
            global agent
            agent = MultiDomainAIAgent()
            
            # Load discoveries
            kb_path = Path("MathDiscoveryModelTrainer/knowledge_base/continuous_knowledge_base_1769694340.json")
            if kb_path.exists():
                agent.load_discoveries(str(kb_path))
                agent_status['components_loaded'] = True
            
            agent_status['initialized'] = True
            agent_status['ready'] = True
            
            # Generate initial benchmark
            benchmark_data = create_test_data()
            benchmark_results = agent.benchmark_performance(benchmark_data)
            self.benchmark_history.append({
                'timestamp': time.time(),
                'results': benchmark_results
            })
            agent_status['last_benchmark'] = self.benchmark_history[-1]['timestamp']
            
            return True, "Agent initialized successfully"
            
        except Exception as e:
            return False, f"Failed to initialize agent: {str(e)}"
    
    def get_agent_info(self):
        """Get current agent information"""
        if not agent:
            return {'error': 'Agent not initialized'}
        
        report = agent.generate_performance_report()
        report['status'] = agent_status
        report['benchmark_history'] = self.benchmark_history[-5:]  # Last 5 benchmarks
        
        return report
    
    def process_domain_data(self, domain: str, data_config: Dict) -> Dict:
        """Process data for specific domain"""
        if not agent:
            return {'error': 'Agent not initialized'}
        
        try:
            # Generate test data based on domain
            test_data = create_test_data()
            
            if domain not in test_data:
                return {'error': f'Domain {domain} not supported'}
            
            # Process the data
            start_time = time.time()
            processed_data = agent.process(test_data[domain], domain, **data_config)
            end_time = time.time()
            
            # Generate result summary
            result = {
                'domain': domain,
                'input_shape': test_data[domain].shape,
                'output_shape': processed_data.shape,
                'processing_time': end_time - start_time,
                'input_stats': {
                    'mean': float(np.mean(test_data[domain])),
                    'std': float(np.std(test_data[domain])),
                    'min': float(np.min(test_data[domain])),
                    'max': float(np.max(test_data[domain]))
                },
                'output_stats': {
                    'mean': float(np.mean(processed_data)),
                    'std': float(np.std(processed_data)),
                    'min': float(np.min(processed_data)),
                    'max': float(np.max(processed_data))
                },
                'components_applied': []
            }
            
            # Add component details
            for component in agent.domain_capabilities[domain]:
                if component.is_enabled:
                    result['components_applied'].append({
                        'name': component.spec.name,
                        'improvement': component.spec.actual_improvement,
                        'domain': component.spec.domain,
                        'type': component.spec.type
                    })
            
            return result
            
        except Exception as e:
            return {'error': f'Processing failed: {str(e)}'}
    
    def run_benchmark(self) -> Dict:
        """Run full benchmark across all domains"""
        if not agent:
            return {'error': 'Agent not initialized'}
        
        try:
            benchmark_data = create_test_data()
            benchmark_results = agent.benchmark_performance(benchmark_data)
            
            # Add to history
            self.benchmark_history.append({
                'timestamp': time.time(),
                'results': benchmark_results
            })
            
            agent_status['last_benchmark'] = self.benchmark_history[-1]['timestamp']
            agent_status['performance_history'] = self.benchmark_history
            
            return benchmark_results
            
        except Exception as e:
            return {'error': f'Benchmark failed: {str(e)}'}
    
    def toggle_component(self, component_id: str, enabled: bool) -> Dict:
        """Toggle component on/off"""
        if not agent:
            return {'error': 'Agent not initialized'}
        
        if component_id not in agent.components:
            return {'error': f'Component {component_id} not found'}
        
        agent.components[component_id].is_enabled = enabled
        return {
            'component_id': component_id,
            'enabled': enabled,
            'message': f'Component {component_id} {"enabled" if enabled else "disabled"}'
        }
    
    def get_component_list(self) -> List[Dict]:
        """Get list of all components"""
        if not agent:
            return []
        
        components = []
        for comp_id, component in agent.components.items():
            components.append({
                'id': comp_id,
                'name': component.spec.name,
                'domain': component.spec.domain,
                'type': component.spec.type,
                'improvement': component.spec.actual_improvement,
                'enabled': component.is_enabled,
                'verified': component.spec.verified,
                'deployable': component.spec.deployable,
                'complexity': component.spec.complexity,
                'resource_efficiency': component.spec.resource_efficiency
            })
        
        return sorted(components, key=lambda x: x['improvement'], reverse=True)

interface_manager = AgentInterfaceManager()

# Web Routes
@app.route('/')
def index():
    """Main dashboard page"""
    return render_template('index.html')

@app.route('/api/status')
def get_status():
    """Get current agent status"""
    return jsonify(interface_manager.get_agent_info())

@app.route('/api/initialize', methods=['POST'])
def initialize_agent():
    """Initialize the agent"""
    success, message = interface_manager.initialize_agent()
    return jsonify({
        'success': success,
        'message': message,
        'status': agent_status
    })

@app.route('/api/components')
def get_components():
    """Get list of all components"""
    return jsonify(interface_manager.get_component_list())

@app.route('/api/process', methods=['POST'])
def process_data():
    """Process data for specific domain"""
    data = request.json
    domain = data.get('domain')
    config = data.get('config', {})
    
    if not domain:
        return jsonify({'error': 'Domain is required'}), 400
    
    result = interface_manager.process_domain_data(domain, config)
    return jsonify(result)

@app.route('/api/benchmark', methods=['POST'])
def run_benchmark():
    """Run full benchmark"""
    result = interface_manager.run_benchmark()
    return jsonify(result)

@app.route('/api/toggle_component', methods=['POST'])
def toggle_component():
    """Toggle component on/off"""
    data = request.json
    component_id = data.get('component_id')
    enabled = data.get('enabled', True)
    
    if not component_id:
        return jsonify({'error': 'component_id is required'}), 400
    
    result = interface_manager.toggle_component(component_id, enabled)
    return jsonify(result)

@app.route('/api/performance_chart')
def get_performance_chart():
    """Get performance data for charting"""
    if not interface_manager.benchmark_history:
        return jsonify({'error': 'No benchmark data available'})
    
    # Prepare data for Plotly chart
    timestamps = [entry['timestamp'] for entry in interface_manager.benchmark_history]
    domains = ['nlp', 'vision', 'time_series', 'recommendation', 'tabular']
    
    data = {
        'timestamps': timestamps,
        'domains': {}
    }
    
    for domain in domains:
        scores = []
        for entry in interface_manager.benchmark_history:
            if domain in entry['results'] and entry['results'][domain]['success']:
                scores.append(entry['results'][domain]['quality_score'])
            else:
                scores.append(0)
        data['domains'][domain] = scores
    
    return jsonify(data)

# WebSocket events
@socketio.on('connect')
def handle_connect():
    """Handle client connection"""
    emit('connected', {'data': 'Connected to Multi-Domain AI Agent Interface'})
    emit('status_update', interface_manager.get_agent_info())

@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection"""
    print('Client disconnected')

@socketio.on('get_status')
def handle_get_status():
    """Handle status request"""
    emit('status_update', interface_manager.get_agent_info())

@socketio.on('run_benchmark')
def handle_run_benchmark():
    """Handle benchmark request with streaming updates"""
    def run_and_stream():
        try:
            emit('benchmark_status', {'status': 'Starting benchmark...'})
            
            if not agent:
                emit('benchmark_error', {'error': 'Agent not initialized'})
                return
            
            benchmark_data = create_test_data()
            emit('benchmark_status', {'status': 'Data prepared, running benchmarks...'})
            
            for domain, data in benchmark_data.items():
                emit('benchmark_status', {'status': f'Testing {domain}...'})
                
                try:
                    start_time = time.time()
                    processed = agent.process(data, domain)
                    end_time = time.time()
                    
                    result = {
                        'domain': domain,
                        'processing_time': end_time - start_time,
                        'quality_score': float(np.mean(np.abs(processed)) / (np.std(processed) + 1e-8)),
                        'success': True
                    }
                    
                    emit('benchmark_result', result)
                    
                except Exception as e:
                    emit('benchmark_result', {
                        'domain': domain,
                        'error': str(e),
                        'success': False
                    })
            
            emit('benchmark_complete', {'status': 'Benchmark completed successfully'})
            
        except Exception as e:
            emit('benchmark_error', {'error': str(e)})
    
    # Run in background
    socketio.start_background_task(run_and_stream)

if __name__ == '__main__':
    # Create templates directory if it doesn't exist
    templates_dir = Path(__file__).parent / "templates"
    templates_dir.mkdir(exist_ok=True)
    
    # Create static directory if it doesn't exist
    static_dir = Path(__file__).parent / "static"
    static_dir.mkdir(exist_ok=True)
    
    print("Starting Multi-Domain AI Agent Interactive Interface...")
    print(f"Templates directory: {templates_dir}")
    print(f"Static directory: {static_dir}")
    print("Open http://localhost:5001 in your browser")
    
    socketio.run(app, host='0.0.0.0', port=5001, debug=True)