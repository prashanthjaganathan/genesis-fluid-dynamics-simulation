import logging
import sys
import os
from pathlib import Path
import numpy as np
from contextlib import asynccontextmanager

# Add the project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global physics adapter instance
physics_adapter = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    global physics_adapter
    logger.info("Plank Ocean Simulator API starting up...")
    
    # Initialize physics adapter
    try:
        from physics.genesis_adapter import create_genesis_adapter
        physics_adapter = create_genesis_adapter(use_genesis=True, gpu=False, show_viewer=True)  # Enable viewer
        
        engine_info = physics_adapter.get_engine_info()
        logger.info(f"Physics engine: {engine_info['engine']} - {engine_info['status']}")
        
    except Exception as e:
        logger.error(f"Failed to initialize physics adapter: {e}")
        # Create a basic fallback
        from physics.genesis_adapter import create_genesis_adapter
        physics_adapter = create_genesis_adapter(use_genesis=False, show_viewer=False)
        
    logger.info("WebSocket endpoint: ws://localhost:8000/ws")
    logger.info("API documentation: http://localhost:8000/docs")
    
    yield
    
    # Shutdown
    if physics_adapter:
        physics_adapter.cleanup()
    logger.info("Plank Ocean Simulator API shutting down...")

app = FastAPI(
    title="Plank Ocean Simulator API", 
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class SimulationCreateRequest(BaseModel):
    planks: list = [
        {
            "id": "plank_1",
            "position": [0.0, 2.0, 0.0],  # [x, y, z] in meters
            "dimensions": [2.0, 0.1, 0.5],  # [length, width, thickness] in meters
            "density": 600.0  # kg/m³
        }
    ]
    ocean_config: dict = {
        "wave_height": 0.1,  # meters
        "wave_frequency": 0.5,  # Hz
        "water_density": 1025.0,  # kg/m³
        "current_velocity": [0.0, 0.0, 0.0]  # [x, y, z] m/s
    }

class SimulationStepRequest(BaseModel):
    delta_t: float = 0.01  # time step in seconds
    steps: int = 1  # number of steps to simulate

@app.get("/")
async def root():
    return {"message": "Plank Ocean Simulator API", "status": "running"}

@app.get("/api/physics/info")
async def physics_info():
    """Get information about the current physics engine"""
    if physics_adapter:
        return physics_adapter.get_engine_info()
    return {"engine": "None", "status": "not_initialized"}

@app.post("/api/simulation/create")
async def create_simulation(request: SimulationCreateRequest):
    """Create a new simulation with planks and ocean configuration"""
    if not physics_adapter:
        raise HTTPException(status_code=500, detail="Physics adapter not initialized")
    
    try:
        # Reset simulation first
        if hasattr(physics_adapter, 'reset_simulation'):
            physics_adapter.reset_simulation()
        
        results = []
        
        # Add planks to the simulation
        for plank_config in request.planks:
            result = physics_adapter.add_plank(
                plank_id=plank_config.get("id", f"plank_{len(results)}"),
                position=np.array(plank_config.get("position", [0.0, 2.0, 0.0])),
                dimensions=np.array(plank_config.get("dimensions", [2.0, 0.1, 0.5])),
                density=plank_config.get("density", 600.0)
            )
            results.append({
                "plank_id": plank_config.get("id"),
                "success": result
            })
        
        return {
            "status": "success",
            "message": f"Simulation created with {len(request.planks)} planks",
            "engine": physics_adapter.get_engine_info(),
            "planks": results,
            "ocean_config": request.ocean_config
        }
        
    except Exception as e:
        logger.error(f"Failed to create simulation: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/simulation/step")
async def step_simulation(request: SimulationStepRequest):
    """Step the simulation forward"""
    if not physics_adapter:
        raise HTTPException(status_code=500, detail="Physics adapter not initialized")
    
    try:
        results = []
        for _ in range(request.steps):
            result = physics_adapter.step_simulation(
                plank_state={},
                ocean_state={},
                delta_t=request.delta_t
            )
            results.append(result)
        
        return {
            "status": "success",
            "steps": results,
            "final_time": results[-1].get('time', 0) if results else 0
        }
        
    except Exception as e:
        logger.error(f"Failed to step simulation: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.websocket("/ws/engine")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    logger.info("connection open")
    
    try:
        while True:
            data = await websocket.receive_text()
            
            # Simple simulation step for testing
            if physics_adapter:
                result = physics_adapter.step_simulation(
                    plank_state={},
                    ocean_state={},
                    delta_t=0.01
                )
                await websocket.send_json(result)
            else:
                await websocket.send_json({"error": "Physics adapter not available"})
            
    except WebSocketDisconnect:
        logger.info("connection closed")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)