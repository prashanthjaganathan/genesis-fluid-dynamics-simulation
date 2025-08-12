class PlankOceanSimulator {
    constructor() {
        this.ws = null;
        this.canvas = null;
        this.ctx = null;
        this.waveCanvas = null;
        this.waveCtx = null;
        this.isConnected = false;
        this.currentSimId = null;
        this.animationId = null;
        this.simulationData = null;
        this.lastFrameTime = 0;
        this.frameCount = 0;
        this.fps = 0;
        
        // Visual state
        this.viewOffset = { x: 0, y: 0 };
        this.viewScale = 1.0;
        this.particleEffects = [];
        this.waveHistory = [];
        
        this.init();
    }

    init() {
        this.setupCanvas();
        this.setupEventListeners();
        this.setupWebSocket();
        this.startRenderLoop();
        this.updateSliderValues();
    }

    setupCanvas() {
        // Main simulation canvas
        this.canvas = document.getElementById('simulationCanvas');
        this.ctx = this.canvas.getContext('2d');
        
        // Wave indicator canvas
        this.waveCanvas = document.getElementById('waveCanvas');
        this.waveCtx = this.waveCanvas.getContext('2d');
        
        this.resizeCanvas();
        window.addEventListener('resize', () => this.resizeCanvas());
    }

    resizeCanvas() {
        const container = this.canvas.parentElement;
        this.canvas.width = container.clientWidth;
        this.canvas.height = container.clientHeight;
        
        // Center the view
        this.viewOffset.x = this.canvas.width / 2;
        this.viewOffset.y = this.canvas.height / 2;
    }

    setupEventListeners() {
        // Update slider value displays
        document.getElementById('oceanCurrent').addEventListener('input', (e) => {
            document.getElementById('currentValue').textContent = parseFloat(e.target.value).toFixed(1);
        });
        
        document.getElementById('waveHeight').addEventListener('input', (e) => {
            document.getElementById('heightValue').textContent = parseFloat(e.target.value).toFixed(1);
        });
        
        document.getElementById('wavePeriod').addEventListener('input', (e) => {
            document.getElementById('periodValue').textContent = e.target.value;
        });

        // Sea state presets
        document.getElementById('seaState').addEventListener('change', (e) => {
            this.applySeaStatePreset(e.target.value);
        });

        // Canvas interactions
        this.canvas.addEventListener('wheel', (e) => {
            e.preventDefault();
            const delta = e.deltaY > 0 ? 0.9 : 1.1;
            this.viewScale = Math.max(0.1, Math.min(5.0, this.viewScale * delta));
        });

        let isDragging = false;
        let lastMouse = { x: 0, y: 0 };

        this.canvas.addEventListener('mousedown', (e) => {
            isDragging = true;
            lastMouse.x = e.clientX;
            lastMouse.y = e.clientY;
        });

        this.canvas.addEventListener('mousemove', (e) => {
            if (isDragging) {
                const dx = e.clientX - lastMouse.x;
                const dy = e.clientY - lastMouse.y;
                this.viewOffset.x += dx;
                this.viewOffset.y += dy;
                lastMouse.x = e.clientX;
                lastMouse.y = e.clientY;
            }
        });

        this.canvas.addEventListener('mouseup', () => {
            isDragging = false;
        });

        this.canvas.addEventListener('mouseleave', () => {
            isDragging = false;
        });
    }

    setupWebSocket() {
        const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        const wsUrl = `${protocol}//${window.location.host}/ws`;
        
        try {
            this.ws = new WebSocket(wsUrl);
            
            this.ws.onopen = () => {
                console.log('WebSocket connected');
                this.setConnectionStatus(true);
            };
            
            this.ws.onmessage = (event) => {
                try {
                    const data = JSON.parse(event.data);
                    this.handleWebSocketMessage(data);
                } catch (error) {
                    console.error('Failed to parse WebSocket message:', error);
                }
            };
            
            this.ws.onclose = () => {
                console.log('WebSocket disconnected');
                this.setConnectionStatus(false);
                // Attempt to reconnect after 5 seconds
                setTimeout(() => this.setupWebSocket(), 5000);
            };
            
            this.ws.onerror = (error) => {
                console.error('WebSocket error:', error);
                this.setConnectionStatus(false);
            };
        } catch (error) {
            console.error('Failed to create WebSocket:', error);
            this.setConnectionStatus(false);
        }
    }

    setConnectionStatus(connected) {
        this.isConnected = connected;
        const statusElement = document.getElementById('connectionStatus');
        statusElement.textContent = connected ? 'Connected' : 'Disconnected';
        statusElement.className = `connection-status ${connected ? 'connected' : 'disconnected'}`;
    }

    handleWebSocketMessage(data) {
        switch (data.type) {
            case 'simulation_frame':
                this.simulationData = data.data;
                this.updateLiveMetrics(data.data);
                break;
            case 'status_update':
                this.updateSimulationStatus(data.data);
                break;
            case 'error':
                this.showError(data.message);
                break;
            case 'validation_result':
                this.handleValidationResult(data.data);
                break;
        }
    }

    updateLiveMetrics(data) {
        if (!data || !data.plank) return;

        const plank = data.plank;
        const ocean = data.ocean || {};
        const forces = data.forces || {};

        // Update time
        document.getElementById('simTime').textContent = (data.time || 0).toFixed(2) + 's';
        
        // Update plank metrics
        document.getElementById('plankHeightValue').textContent = (plank.position?.[2] || 0).toFixed(2) + 'm';
        
        if (plank.velocity) {
            const velMag = Math.sqrt(plank.velocity[0]**2 + plank.velocity[1]**2 + plank.velocity[2]**2);
            document.getElementById('velocityMag').textContent = velMag.toFixed(2) + 'm/s';
        }
        
        if (forces.total) {
            const forceMag = Math.sqrt(forces.total[0]**2 + forces.total[1]**2 + forces.total[2]**2);
            document.getElementById('forceMag').textContent = forceMag.toFixed(1) + 'N';
        }
        
        document.getElementById('submergedVol').textContent = (plank.submerged_volume || 0).toFixed(2) + 'm³';
        document.getElementById('waveHeightValue').textContent = (ocean.wave_height || 0).toFixed(2) + 'm';
        
        // Update position display
        if (plank.position) {
            const pos = `[${plank.position[0].toFixed(1)}, ${plank.position[1].toFixed(1)}, ${plank.position[2].toFixed(1)}]`;
            document.getElementById('positionDisplay').textContent = pos;
        }
    }

    updateSimulationStatus(status) {
        document.getElementById('simStatus').textContent = status.state || 'Unknown';
        
        // Update button states
        const isRunning = status.state === 'running';
        const isPaused = status.state === 'paused';
        const isReady = status.state === 'ready';
        
        document.getElementById('startBtn').disabled = isRunning || !this.currentSimId;
        document.getElementById('pauseBtn').disabled = !isRunning;
        document.getElementById('resetBtn').disabled = !this.currentSimId;
        
        if (status.state === 'completed') {
            this.showSuccess('Simulation completed successfully!');
        }
    }

    applySeaStatePreset(seaState) {
        const presets = {
            calm: { height: 0.1, period: 3 },
            slight: { height: 0.5, period: 5 },
            moderate: { height: 1.25, period: 8 },
            rough: { height: 2.5, period: 10 },
            very_rough: { height: 4.0, period: 12 }
        };
        
        const preset = presets[seaState];
        if (preset) {
            document.getElementById('waveHeight').value = preset.height;
            document.getElementById('wavePeriod').value = preset.period;
            document.getElementById('heightValue').textContent = preset.height.toFixed(1);
            document.getElementById('periodValue').textContent = preset.period;
        }
    }

    updateSliderValues() {
        // Initialize slider displays
        const current = document.getElementById('oceanCurrent');
        document.getElementById('currentValue').textContent = parseFloat(current.value).toFixed(1);
        
        const height = document.getElementById('waveHeight');
        document.getElementById('heightValue').textContent = parseFloat(height.value).toFixed(1);
        
        const period = document.getElementById('wavePeriod');
        document.getElementById('periodValue').textContent = period.value;
    }

    startRenderLoop() {
        const render = (timestamp) => {
            this.updateFPS(timestamp);
            this.renderSimulation();
            this.renderWaveIndicator();
            this.animationId = requestAnimationFrame(render);
        };
        render(0);
    }

    updateFPS(timestamp) {
        if (timestamp - this.lastFrameTime >= 1000) {
            this.fps = this.frameCount;
            this.frameCount = 0;
            this.lastFrameTime = timestamp;
            document.getElementById('fpsCounter').textContent = this.fps;
        }
        this.frameCount++;
        document.getElementById('frameCounter').textContent = this.frameCount;
    }

    renderSimulation() {
        const ctx = this.ctx;
        const width = this.canvas.width;
        const height = this.canvas.height;
        
        // Clear canvas with ocean gradient
        const gradient = ctx.createLinearGradient(0, 0, 0, height);
        gradient.addColorStop(0, '#87ceeb');  // Sky blue
        gradient.addColorStop(0.5, '#4682b4'); // Steel blue
        gradient.addColorStop(1, '#191970');   // Midnight blue
        
        ctx.fillStyle = gradient;
        ctx.fillRect(0, 0, width, height);
        
        // Apply view transformations
        ctx.save();
        ctx.translate(this.viewOffset.x, this.viewOffset.y);
        ctx.scale(this.viewScale, this.viewScale);
        
        // Render water surface
        this.renderWaterSurface();
        
        // Render plank if simulation data exists
        if (this.simulationData) {
            this.renderPlank();
            this.renderForces();
            this.renderParticleEffects();
        }
        
        // Render coordinate grid
        this.renderGrid();
        
        ctx.restore();
    }

    renderWaterSurface() {
        const ctx = this.ctx;
        const time = this.simulationData?.time || Date.now() / 1000;
        const waveHeight = parseFloat(document.getElementById('waveHeight').value);
        const wavePeriod = parseFloat(document.getElementById('wavePeriod').value);
        
        const waterLevel = 0; // Sea level at y=0
        const amplitude = waveHeight / 2;
        const frequency = 2 * Math.PI / wavePeriod;
        
        // Draw water surface wave
        ctx.beginPath();
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 2;
        
        const startX = -this.viewOffset.x / this.viewScale - 100;
        const endX = startX + (this.canvas.width / this.viewScale) + 200;
        
        ctx.moveTo(startX * 20, -waterLevel * 20);
        
        for (let x = startX; x <= endX; x += 2) {
            const y = waterLevel + amplitude * Math.sin(frequency * time + x * 0.1);
            ctx.lineTo(x * 20, -y * 20);
        }
        
        ctx.stroke();
        
        // Add wave fill below surface
        ctx.lineTo(endX * 20, this.canvas.height);
        ctx.lineTo(startX * 20, this.canvas.height);
        ctx.closePath();
        
        const waterGradient = ctx.createLinearGradient(0, -waterLevel * 20, 0, this.canvas.height);
        waterGradient.addColorStop(0, 'rgba(64, 164, 223, 0.3)');
        waterGradient.addColorStop(1, 'rgba(25, 25, 112, 0.6)');
        
        ctx.fillStyle = waterGradient;
        ctx.fill();
    }

    renderPlank() {
        if (!this.simulationData?.plank) return;
        
        const ctx = this.ctx;
        const plank = this.simulationData.plank;
        const pos = plank.position || [0, 0, 0];
        const rotation = plank.rotation || [0, 0, 0];
        
        const length = parseFloat(document.getElementById('plankLength').value);
        const width = parseFloat(document.getElementById('plankWidth').value);
        const thickness = parseFloat(document.getElementById('plankThickness').value);
        
        ctx.save();
        
        // Position and rotate plank
        ctx.translate(pos[0] * 20, -pos[2] * 20);
        ctx.rotate(rotation[1]); // Roll rotation
        
        // Draw plank body
        ctx.fillStyle = '#8b4513'; // Brown wood color
        ctx.strokeStyle = '#654321';
        ctx.lineWidth = 2;
        
        const plankWidth = length * 20;
        const plankHeight = thickness * 20;
        
        ctx.fillRect(-plankWidth/2, -plankHeight/2, plankWidth, plankHeight);
        ctx.strokeRect(-plankWidth/2, -plankHeight/2, plankWidth, plankHeight);
        
        // Add wood grain texture
        ctx.strokeStyle = '#5d4037';
        ctx.lineWidth = 1;
        for (let i = -plankWidth/2 + 10; i < plankWidth/2; i += 20) {
            ctx.beginPath();
            ctx.moveTo(i, -plankHeight/2);
            ctx.lineTo(i, plankHeight/2);
            ctx.stroke();
        }
        
        // Draw submerged portion indicator
        if (plank.submerged_volume > 0) {
            const waterLine = this.getWaterLevel(pos[0], this.simulationData.time) * 20;
            const submergedHeight = Math.max(0, waterLine + pos[2] * 20 + plankHeight/2);
            
            if (submergedHeight > 0) {
                ctx.fillStyle = 'rgba(64, 164, 223, 0.5)';
                ctx.fillRect(-plankWidth/2, plankHeight/2 - submergedHeight, plankWidth, submergedHeight);
            }
        }
        
        ctx.restore();
    }

    renderForces() {
        if (!this.simulationData?.forces) return;
        
        const ctx = this.ctx;
        const pos = this.simulationData.plank?.position || [0, 0, 0];
        const forces = this.simulationData.forces;
        
        const forceScale = 0.1; // Scale factor for force visualization
        
        ctx.save();
        ctx.translate(pos[0] * 20, -pos[2] * 20);
        
        // Draw force vectors
        this.drawForceVector(ctx, forces.buoyancy || [0, 0, 0], '#00ff00', 'Buoyancy', forceScale);
        this.drawForceVector(ctx, forces.gravity || [0, 0, 0], '#ff0000', 'Gravity', forceScale);
        this.drawForceVector(ctx, forces.drag || [0, 0, 0], '#ffff00', 'Drag', forceScale);
        this.drawForceVector(ctx, forces.wave || [0, 0, 0], '#00ffff', 'Wave', forceScale);
        
        ctx.restore();
    }

    drawForceVector(ctx, force, color, label, scale) {
        if (!force || force.length < 3) return;
        
        const fx = force[0] * scale;
        const fz = -force[2] * scale;
        const magnitude = Math.sqrt(fx*fx + fz*fz);
        
        if (magnitude < 1) return; // Don't draw very small forces
        
        ctx.strokeStyle = color;
        ctx.lineWidth = 3;
        ctx.setLineDash([]);
        
        // Draw arrow
        ctx.beginPath();
        ctx.moveTo(0, 0);
        ctx.lineTo(fx, fz);
        ctx.stroke();
        
        // Draw arrowhead
        const angle = Math.atan2(fz, fx);
        const headLength = Math.min(15, magnitude * 0.3);
        
        ctx.beginPath();
        ctx.moveTo(fx, fz);
        ctx.lineTo(fx - headLength * Math.cos(angle - 0.5), fz - headLength * Math.sin(angle - 0.5));
        ctx.moveTo(fx, fz);
        ctx.lineTo(fx - headLength * Math.cos(angle + 0.5), fz - headLength * Math.sin(angle + 0.5));
        ctx.stroke();
        
        // Draw label
        ctx.fillStyle = color;
        ctx.font = '12px Arial';
        ctx.fillText(label, fx + 10, fz - 5);
    }

    renderParticleEffects() {
        // Add splash effects when plank hits water with high velocity
        if (!this.simulationData?.plank?.velocity) return;
        
        const velocity = this.simulationData.plank.velocity;
        const speed = Math.sqrt(velocity[0]**2 + velocity[1]**2 + velocity[2]**2);
        const pos = this.simulationData.plank.position || [0, 0, 0];
        
        if (speed > 2.0 && pos[2] < 0.5) { // Fast movement near water surface
            this.addSplashEffect(pos[0] * 20, -pos[2] * 20);
        }
        
        // Update and render existing particle effects
        this.particleEffects = this.particleEffects.filter(effect => {
            this.renderSplashParticle(effect);
            effect.life -= 0.02;
            return effect.life > 0;
        });
    }

    addSplashEffect(x, y) {
        for (let i = 0; i < 5; i++) {
            this.particleEffects.push({
                x: x + (Math.random() - 0.5) * 20,
                y: y + (Math.random() - 0.5) * 10,
                vx: (Math.random() - 0.5) * 4,
                vy: -(Math.random() * 3 + 1),
                life: 1.0,
                size: Math.random() * 4 + 2
            });
        }
    }

    renderSplashParticle(particle) {
        const ctx = this.ctx;
        
        particle.x += particle.vx;
        particle.y += particle.vy;
        particle.vy += 0.1; // Gravity
        
        ctx.save();
        ctx.globalAlpha = particle.life;
        ctx.fillStyle = '#ffffff';
        ctx.beginPath();
        ctx.arc(particle.x, particle.y, particle.size * particle.life, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
    }

    renderGrid() {
        const ctx = this.ctx;
        const gridSize = 20; // 1 meter = 20 pixels
        
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.2)';
        ctx.lineWidth = 1;
        ctx.setLineDash([2, 4]);
        
        const startX = Math.floor(-this.viewOffset.x / this.viewScale / gridSize) * gridSize;
        const endX = startX + (this.canvas.width / this.viewScale) + gridSize * 2;
        const startY = Math.floor(-this.viewOffset.y / this.viewScale / gridSize) * gridSize;
        const endY = startY + (this.canvas.height / this.viewScale) + gridSize * 2;
        
        // Vertical lines
        for (let x = startX; x <= endX; x += gridSize) {
            ctx.beginPath();
            ctx.moveTo(x, startY);
            ctx.lineTo(x, endY);
            ctx.stroke();
        }
        
        // Horizontal lines
        for (let y = startY; y <= endY; y += gridSize) {
            ctx.beginPath();
            ctx.moveTo(startX, y);
            ctx.lineTo(endX, y);
            ctx.stroke();
        }
        
        ctx.setLineDash([]);
    }

    renderWaveIndicator() {
        const ctx = this.waveCtx;
        const time = this.simulationData?.time || Date.now() / 1000;
        const waveHeight = parseFloat(document.getElementById('waveHeight').value);
        const wavePeriod = parseFloat(document.getElementById('wavePeriod').value);
        
        ctx.clearRect(0, 0, this.waveCanvas.width, this.waveCanvas.height);
        
        // Draw wave form
        ctx.strokeStyle = '#00ffff';
        ctx.lineWidth = 2;
        ctx.beginPath();
        
        const amplitude = this.waveCanvas.height * 0.3;
        const frequency = 2 * Math.PI / wavePeriod;
        const centerY = this.waveCanvas.height / 2;
        
        for (let x = 0; x < this.waveCanvas.width; x++) {
            const y = centerY + amplitude * Math.sin(frequency * time + x * 0.1);
            if (x === 0) {
                ctx.moveTo(x, y);
            } else {
                ctx.lineTo(x, y);
            }
        }
        
        ctx.stroke();
    }

    getWaterLevel(x, time) {
        const waveHeight = parseFloat(document.getElementById('waveHeight').value);
        const wavePeriod = parseFloat(document.getElementById('wavePeriod').value);
        const amplitude = waveHeight / 2;
        const frequency = 2 * Math.PI / wavePeriod;
        
        return amplitude * Math.sin(frequency * time + x * 0.1);
    }

    // API Methods
    async createSimulation() {
        this.showLoading(true);
        
        const config = this.getSimulationConfig();
        
        try {
            const response = await fetch('/api/simulation/create', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(config)
            });
            
            const result = await response.json();
            
            if (response.ok) {
                this.currentSimId = result.simulation_id;
                this.showSuccess('Simulation created successfully!');
                document.getElementById('startBtn').disabled = false;
                document.getElementById('resetBtn').disabled = false;
            } else {
                throw new Error(result.detail || 'Failed to create simulation');
            }
        } catch (error) {
            this.showError('Failed to create simulation: ' + error.message);
        } finally {
            this.showLoading(false);
        }
    }

    async startSimulation() {
        if (!this.currentSimId) return;
        
        try {
            const response = await fetch(`/api/simulation/start?simulation_id=${this.currentSimId}`, {
                method: 'POST'
            });
            
            if (!response.ok) {
                const error = await response.json();
                throw new Error(error.detail || 'Failed to start simulation');
            }
            
            this.showSuccess('Simulation started!');
        } catch (error) {
            this.showError('Failed to start simulation: ' + error.message);
        }
    }

    async pauseSimulation() {
        if (!this.currentSimId) return;
        
        try {
            const response = await fetch(`/api/simulation/pause?simulation_id=${this.currentSimId}`, {
                method: 'POST'
            });
            
            if (!response.ok) {
                const error = await response.json();
                throw new Error(error.detail || 'Failed to pause simulation');
            }
            
            this.showSuccess('Simulation paused!');
        } catch (error) {
            this.showError('Failed to pause simulation: ' + error.message);
        }
    }

    async resetSimulation() {
        if (!this.currentSimId) return;
        
        try {
            const response = await fetch(`/api/simulation/reset?simulation_id=${this.currentSimId}`, {
                method: 'POST'
            });
            
            if (!response.ok) {
                const error = await response.json();
                throw new Error(error.detail || 'Failed to reset simulation');
            }
            
            this.simulationData = null;
            this.particleEffects = [];
            this.showSuccess('Simulation reset!');
        } catch (error) {
            this.showError('Failed to reset simulation: ' + error.message);
        }
    }

    async validateSimulation() {
        if (!this.currentSimId) return;
        
        const benchmarkType = document.getElementById('benchmarkType').value;
        this.showLoading(true);
        
        try {
            const response = await fetch(`/api/simulation/validate?simulation_id=${this.currentSimId}&benchmark_type=${benchmarkType}`, {
                method: 'POST'
            });
            
            const result = await response.json();
            
            if (response.ok) {
                this.handleValidationResult(result);
            } else {
                throw new Error(result.detail || 'Validation failed');
            }
        } catch (error) {
            this.showError('Validation failed: ' + error.message);
        } finally {
            this.showLoading(false);
        }
    }

    async generateBenchmarks() {
        this.showLoading(true);
        
        try {
            const response = await fetch('/api/benchmarks/generate', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    benchmark_types: ['floating_equilibrium', 'oscillation', 'wave_response'],
                    plank_configs: [this.getPlankConfig()],
                    ocean_configs: [this.getOceanConfig()]
                })
            });
            
            const result = await response.json();
            
            if (response.ok) {
                this.showSuccess(`Generated ${result.benchmarks_created} benchmark datasets!`);
            } else {
                throw new Error(result.detail || 'Failed to generate benchmarks');
            }
        } catch (error) {
            this.showError('Failed to generate benchmarks: ' + error.message);
        } finally {
            this.showLoading(false);
        }
    }

    getSimulationConfig() {
        return {
            plank: this.getPlankConfig(),
            ocean: this.getOceanConfig(),
            waves: this.getWaveConfig(),
            settings: this.getSimulationSettings()
        };
    }

    getPlankConfig() {
        return {
            length: parseFloat(document.getElementById('plankLength').value),
            width: parseFloat(document.getElementById('plankWidth').value),
            thickness: parseFloat(document.getElementById('plankThickness').value),
            density: parseFloat(document.getElementById('plankDensity').value),
            initial_position: [0, 0, parseFloat(document.getElementById('plankHeight').value)]
        };
    }

    getOceanConfig() {
        return {
            temperature: parseFloat(document.getElementById('oceanTemp').value),
            salinity: parseFloat(document.getElementById('oceanSalinity').value),
            current_velocity: [parseFloat(document.getElementById('oceanCurrent').value), 0, 0]
        };
    }

    getWaveConfig() {
        return {
            height: parseFloat(document.getElementById('waveHeight').value),
            period: parseFloat(document.getElementById('wavePeriod').value),
            direction: [1, 0]
        };
    }

    getSimulationSettings() {
        return {
            time_step: parseFloat(document.getElementById('timeStep').value),
            duration: parseFloat(document.getElementById('duration').value),
            use_genesis: document.getElementById('physicsEngine').value === 'true'
        };
    }

    handleValidationResult(result) {
        const metrics = result.metrics || {};
        let message = 'Validation Results:\n';
        
        if (metrics.rmse !== undefined) {
            message += `RMSE: ${metrics.rmse.toFixed(4)}\n`;
        }
        if (metrics.correlation !== undefined) {
            message += `Correlation: ${metrics.correlation.toFixed(4)}\n`;
        }
        if (metrics.max_error !== undefined) {
            message += `Max Error: ${metrics.max_error.toFixed(4)}\n`;
        }
        if (metrics.mean_error !== undefined) {
            message += `Mean Error: ${metrics.mean_error.toFixed(4)}\n`;
        }
        
        this.showSuccess(message);
    }

    showLoading(show) {
        document.getElementById('loadingIndicator').style.display = show ? 'block' : 'none';
    }

    showError(message) {
        const errorElement = document.getElementById('errorMessage');
        errorElement.textContent = message;
        errorElement.style.display = 'block';
        setTimeout(() => {
            errorElement.style.display = 'none';
        }, 5000);
    }

    showSuccess(message) {
        const successElement = document.getElementById('successMessage');
        successElement.textContent = message;
        successElement.style.display = 'block';
        setTimeout(() => {
            successElement.style.display = 'none';
        }, 3000);
    }
}

// Mobile sidebar toggle
function toggleMobileSidebar() {
    const sidebar = document.getElementById('sidebar');
    sidebar.classList.toggle('mobile-open');
}

// Initialize the application
let simulator;

document.addEventListener('DOMContentLoaded', () => {
    simulator = new PlankOceanSimulator();
});

// Global functions for button onclick handlers
function createSimulation() {
    simulator.createSimulation();
}

function startSimulation() {
    simulator.startSimulation();
}

function pauseSimulation() {
    simulator.pauseSimulation();
}

function resetSimulation() {
    simulator.resetSimulation();
}

function validateSimulation() {
    simulator.validateSimulation();
}

function generateBenchmarks() {
    simulator.generateBenchmarks();
}
