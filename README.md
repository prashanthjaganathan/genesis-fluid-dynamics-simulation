# Plank Ocean Simulator - Installation & Setup Guide

## 🌊 Overview

The Plank Ocean Simulator is a complete physics-based application that models a wooden plank floating in ocean waves. It provides real-time visualization, scientific validation, and benchmarking capabilities.

## 📋 Prerequisites

- **Python 3.8+** (recommended: Python 3.11)
- **Node.js 16+** (for client development)
- **Modern web browser** (Chrome, Firefox, Safari, Edge)

## 🚀 Quick Start

### 1. Install Dependencies

```bash
# Navigate to project directory
cd plank_ocean_sim

# Install Python dependencies
pip install fastapi uvicorn websockets numpy scipy h5py

# Optional: Install Genesis physics engine (if available)
# pip install genesis-world
```

### 2. Run the Application

```bash
# Start the server
python main.py

# Or use uvicorn directly
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### 3. Access the Interface

Open your web browser and navigate to:
- **Main Application**: http://localhost:8000
- **API Documentation**: http://localhost:8000/docs
- **Alternative UI**: http://localhost:8000/client/

## 🎮 Using the Simulator

### Control Panel Overview

**🪵 Plank Properties**
- Length, width, thickness (meters)
- Density (kg/m³)  
- Initial height above water

**🌊 Ocean Environment**
- Temperature and salinity
- Current velocity
- Physics engine selection

**🌊 Wave Conditions** 
- Sea state presets (Calm to Very Rough)
- Wave height and period
- Real-time wave visualization

**⚙️ Simulation Settings**
- Time step and duration
- Physics engine (NumPy vs Genesis)

### Basic Workflow

1. **Configure** - Set plank and ocean parameters
2. **Create** - Initialize simulation with settings
3. **Start** - Begin real-time physics simulation  
4. **Monitor** - Watch live metrics and visualization
5. **Validate** - Compare against analytical solutions

### Visualization Features

- **Real-time 3D rendering** of plank motion
- **Wave surface animation** with physics-based waves
- **Force vector display** (gravity, buoyancy, drag, wave forces)
- **Particle effects** for water splashes
- **Interactive camera** (zoom, pan)
- **Live metrics dashboard**

## 🔬 Scientific Validation

### Benchmark Types

1. **Floating Equilibrium** - Tests Archimedes' principle
2. **Free Oscillation** - Validates natural frequency
3. **Wave Response** - Compares with linear wave theory

### Validation Metrics

- **RMSE** - Root mean square error
- **Correlation** - Statistical correlation coefficient  
- **Phase Analysis** - Frequency domain comparison
- **Error Statistics** - Mean and maximum errors

### Running Validation

```python
# Via API
POST /api/simulation/validate?simulation_id=<id>&benchmark_type=floating_equilibrium

# Via UI
1. Select benchmark type
2. Click "Validate" button
3. Review metrics in popup
```

## 🔧 Advanced Configuration

### Physics Engines

**NumPy Backend (Default)**
- Fast computational physics
- No external dependencies
- Suitable for most simulations

**Genesis Backend (Optional)**
- High-fidelity physics simulation
- Advanced collision detection
- Requires Genesis installation

### Data Export

The simulator supports multiple export formats:

```python
# JSON format (real-time streaming)
{
  "time": 1.23,
  "plank": {
    "position": [0, 0, 0.5],
    "velocity": [0.1, 0, -0.05],
    "rotation": [0, 0.1, 0],
    "submerged_volume": 0.15
  },
  "forces": {
    "gravity": [0, 0, -58.8],
    "buoyancy": [0, 0, 147.0],
    "drag": [-0.5, 0, 0],
    "wave": [2.1, 0, 5.3]
  },
  "ocean": {
    "wave_height": 1.0,
    "surface_level": 0.12
  }
}

# CSV format (for analysis)
time,pos_x,pos_y,pos_z,vel_x,vel_y,vel_z,force_total,...

# HDF5 format (for large datasets)
/simulation_data/
  ├── plank/position [Nx3]
  ├── plank/velocity [Nx3] 
  ├── forces/total [Nx3]
  └── metadata/
```

### WebSocket API

Real-time data streaming via WebSocket:

```javascript
const ws = new WebSocket('ws://localhost:8000/ws');

ws.onmessage = (event) => {
  const data = JSON.parse(event.data);
  
  switch(data.type) {
    case 'simulation_frame':
      updateVisualization(data.data);
      break;
    case 'status_update':
      updateUI(data.data);
      break;
    case 'validation_result':
      displayMetrics(data.data);
      break;
  }
};
```

## 🚧 Troubleshooting

### Common Issues

**Connection Failed**
```bash
# Check if server is running
curl http://localhost:8000/health

# Verify port availability
netstat -an | grep 8000
```

**Physics Calculation Errors**
```bash
# Check dependencies
python -c "import numpy, scipy; print('Dependencies OK')"

# Test Genesis (if using)
python -c "import genesis; print('Genesis available')"
```

**Performance Issues**
- Reduce time step for stability
- Lower visualization framerate
- Use NumPy backend for speed
- Reduce simulation duration

### Browser Console

Check browser developer tools for JavaScript errors:
```javascript
// Enable debug logging
simulator.debug = true;

// Check WebSocket connection
console.log('WebSocket state:', simulator.ws.readyState);
```

## 📊 Performance Guidelines

### Recommended Settings

**Real-time Visualization**
- Time step: 0.01s
- Duration: 30-60s
- Physics: NumPy backend

**Scientific Analysis** 
- Time step: 0.001s
- Duration: 300s+
- Physics: Genesis backend
- Export: HDF5 format

**Demonstration**
- Sea state: Moderate
- Wave height: 1.0m
- Plank: 2m × 0.3m × 0.1m
- Density: 600 kg/m³

## 🔗 API Reference

Full REST API documentation available at `/docs` when server is running.

### Key Endpoints

- `POST /api/simulation/create` - Create new simulation
- `POST /api/simulation/start` - Start simulation  
- `GET /api/simulation/status` - Get current status
- `POST /api/simulation/validate` - Run validation
- `POST /api/benchmarks/generate` - Generate reference data
- `WS /ws` - Real-time data stream

## 🤝 Contributing

The simulator uses concept-based design principles:

1. **Independent concepts** - Each .concept file defines behaviors
2. **Modular implementation** - Physics, visualization, validation separate
3. **API-first design** - Clear interfaces between components
4. **Scientific validation** - All features benchmarked against theory

## 📄 License

Open source - see individual component licenses for details.

---

## 🆘 Support

For issues or questions:
1. Check browser console for errors
2. Review API logs in terminal
3. Verify all dependencies installed
4. Test with default settings first

**Enjoy exploring marine physics! 🌊🪵**
