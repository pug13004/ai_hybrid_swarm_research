# Research Dashboard

A modern web interface for controlling and monitoring research projects in this repository.

## Features

### 🎯 **Hybrid Augmentation Framework**
- Configure and run advanced deep learning experiments
- Real-time output monitoring
- Model selection (EfficientNet-V2 variants)
- Optimizer configuration (SAM + AdaBelief, etc.)
- Loss function selection
- Device management (Auto/CUDA/CPU)

### 🤖 **MathDiscoveryModelTrainer**
- Run autonomous mathematical component discovery
- Continuous research cycles
- Real-time discovery monitoring
- Configurable cycles and intervals
- Knowledge base visualization

### 📊 **Dashboard Features**
- Real-time status monitoring
- Live console output
- Results browser
- System logs
- WebSocket-based real-time updates
- Responsive design

## Quick Start

### 1. Install Dependencies
```bash
pip install -r ui_requirements.txt
```

### 2. Start the Dashboard
```bash
python start_ui.py
```

### 3. Open Your Browser
Navigate to: http://localhost:5000

## Usage Guide

### Hybrid Augmentation Framework

1. **Go to "Hybrid Framework" tab**
2. **Configure your experiment:**
   - Choose model architecture
   - Select optimizer
   - Set loss function
   - Choose device
   - Optionally skip hyperparameter optimization
3. **Click "Run Hybrid Framework"**
4. **Monitor real-time output** in the console

### MathDiscoveryModelTrainer

1. **Go to "MathDiscoveryModelTrainer" tab**
2. **Configure your discovery:**
   - Choose script (Continuous Runner or Single Run)
   - Set number of cycles
   - Configure cycle interval
3. **Click "Run MathDiscoveryModelTrainer"**
4. **Watch discoveries happen** in real-time

### Results & Logs

1. **Go to "Results & Logs" tab**
2. **Browse recent results** from both projects
3. **View system logs** for debugging
4. **Access generated JSON reports**

## File Structure

```
Research/
├── research_ui.py              # Main Flask application
├── start_ui.py                 # Launcher script
├── ui_requirements.txt          # UI dependencies
├── templates/
│   └── index.html             # Dashboard HTML
├── static/
│   └── style.css              # Custom styling
├── demo.py                    # Hybrid Framework demo
└── MathDiscoveryModelTrainer/  # Math discovery project
    ├── run_agent.py
    ├── continuous_runner_fixed.py
    └── knowledge_base/         # Generated results
```

## API Endpoints

### Control Endpoints
- `POST /api/run/hybrid_framework` - Start Hybrid Framework
- `POST /api/run/math_discovery` - Start MathDiscoveryModelTrainer

### Status Endpoints
- `GET /api/status` - Get current project status
- `GET /api/config/hybrid_framework` - Get Hybrid config options
- `GET /api/config/math_discovery` - Get MathDiscovery config options

### Data Endpoints
- `GET /api/results/<project>` - Get project results
- `GET /api/logs` - Get system logs

### WebSocket Events
- `hybrid_output` - Real-time Hybrid Framework output
- `math_discovery_output` - Real-time MathDiscovery output
- `hybrid_status` - Hybrid Framework status updates
- `math_discovery_status` - MathDiscovery status updates

## Configuration Options

### Hybrid Augmentation Framework
- **Models**: efficientnet_v2_s, efficientnet_v2_m, efficientnet_v2_l
- **Optimizers**: adam, adabelief, sam_adabelief, sam
- **Loss Functions**: crossentropy, focal, label_smoothing, combined_focal_label_smoothing
- **Devices**: auto, cuda, cpu

### MathDiscoveryModelTrainer
- **Scripts**: continuous_runner_fixed.py, run_agent.py
- **Max Cycles**: 1, 3, 5, 10
- **Cycle Intervals**: 5s, 10s, 20s, 30s

## Troubleshooting

### Common Issues

1. **Port 5000 already in use**
   ```bash
   # Find and kill the process
   netstat -tulpn | grep :5000
   kill -9 <PID>
   ```

2. **Missing dependencies**
   ```bash
   pip install -r ui_requirements.txt
   ```

3. **Research projects not found**
   - Ensure `demo.py` exists in the root directory
   - Ensure `MathDiscoveryModelTrainer/` directory exists

4. **Permission errors**
   ```bash
   chmod +x start_ui.py
   ```

### Debug Mode

Enable debug mode by running:
```bash
python research_ui.py
```

This will show detailed error messages and auto-reload on changes.

## Browser Compatibility

- ✅ Chrome 80+
- ✅ Firefox 75+
- ✅ Safari 13+
- ✅ Edge 80+

## Performance Tips

1. **Clear browser cache** if UI becomes slow
2. **Close other tabs** running intensive processes
3. **Use modern browser** for best performance
4. **Monitor system resources** when running multiple projects

## Contributing

To extend the UI:

1. **Add new tabs** by editing `templates/index.html`
2. **Add new API endpoints** in `research_ui.py`
3. **Style modifications** in `static/style.css`
4. **New project support** by adding controller methods

## Security Notes

- UI runs on localhost by default
- No external API calls required
- All data processing happens locally
- WebSocket connections are CORS-enabled for development

## Support

For issues:
1. Check the browser console for errors
2. Verify all dependencies are installed
3. Ensure research projects are properly set up
4. Check that ports are not blocked

---

**Built with ❤️ for researchers** 🚀