#!/usr/bin/env python3
"""
Simple test to verify Genesis visualization works.
This will open a Genesis viewer window showing a plank falling into water.
"""

import sys
import numpy as np
from pathlib import Path
import time
import logging

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_genesis_with_viewer():
    """Test Genesis physics with viewer enabled"""
    try:
        from api.physics.genesis_adapter import create_genesis_adapter
        
        print("🌊 Creating Genesis adapter with viewer...")
        
        # Create adapter with viewer enabled
        adapter = create_genesis_adapter(use_genesis=True, gpu=False, show_viewer=True)
        
        engine_info = adapter.get_engine_info()
        if engine_info['engine'] != 'Genesis':
            print(f"❌ Expected Genesis, got {engine_info['engine']}")
            return False
        
        print("✅ Genesis initialized successfully!")
        print("📺 Genesis viewer window should open shortly...")
        print("🎮 Viewer controls:")
        print("   - Mouse: Rotate camera")
        print("   - Scroll: Zoom in/out") 
        print("   - WASD: Move camera")
        print("   - Space: Pause/resume")
        print("   - R: Reset view")
        print("   - ESC: Exit")
        
        # Add a test plank above the water
        print("\n🪵 Adding a plank to the simulation...")
        result = adapter.add_plank(
            plank_id="test_plank",
            position=np.array([0.0, 3.0, 0.0]),  # 3 meters above water
            dimensions=np.array([2.0, 0.1, 0.5]),  # 2m x 10cm x 50cm plank
            density=600.0  # Wood density - should float
        )
        
        if result:
            print("✅ Plank added successfully")
        else:
            print("❌ Failed to add plank")
            return False
        
        print("\n🎬 Starting physics simulation...")
        print("The plank should fall and hit the water surface!")
        print("Press Ctrl+C to stop the simulation\n")
        
        # Run simulation loop
        try:
            step = 0
            while True:
                # Step the simulation
                sim_result = adapter.step_simulation(
                    plank_state={},
                    ocean_state={},
                    delta_t=0.016  # ~60 FPS
                )
                
                # Print status every 60 steps (1 second)
                if step % 60 == 0:
                    time_sim = sim_result.get('time', 0)
                    print(f"⏱️  Simulation time: {time_sim:.2f}s")
                    
                    if 'test_plank' in sim_result.get('planks', {}):
                        plank_data = sim_result['planks']['test_plank']
                        pos = plank_data.get('position', [0, 0, 0])
                        vel = plank_data.get('linear_velocity', [0, 0, 0])
                        print(f"📍 Plank position: ({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f})")
                        print(f"💨 Plank velocity: ({vel[0]:.2f}, {vel[1]:.2f}, {vel[2]:.2f})")
                        
                        # Check if plank hit water
                        if pos[1] <= 0.1 and step > 60:  # Near water surface after some time
                            print("💦 Plank hit the water!")
                
                step += 1
                time.sleep(0.016)  # Real-time simulation
                
        except KeyboardInterrupt:
            print("\n🛑 Simulation stopped by user")
        
        # Cleanup
        if hasattr(adapter, 'cleanup'):
            adapter.cleanup()
        print("👋 Goodbye!")
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("🔬 Testing Genesis physics with visualization...")
    print("This will open a Genesis viewer window.\n")
    
    success = test_genesis_with_viewer()
    
    if success:
        print("\n🎉 Genesis visualization test completed!")
    else:
        print("\n❌ Genesis visualization test failed!")
