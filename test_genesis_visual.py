#!/usr/bin/env python3
"""
Test script to visualize Genesis physics simulation with planks in water.
This will open a Genesis viewer window showing the simulation.
"""

import sys
import numpy as np
from pathlib import Path

# Add the API to the path
sys.path.insert(0, str(Path(__file__).parent / "api"))

from physics.genesis_adapter import create_genesis_adapter
import time

def main():
    print("🌊 Starting Genesis Ocean Plank Simulation...")
    
    # Create Genesis adapter with visualization enabled
    adapter = create_genesis_adapter(use_genesis=True, gpu=True)
    
    if not adapter.use_genesis:
        print("❌ Genesis not available, exiting")
        return
    
    print("✅ Genesis initialized successfully!")
    print("📺 Genesis viewer should open in a new window")
    print("🎮 Controls:")
    print("   - Mouse: Rotate camera")
    print("   - Scroll: Zoom in/out")
    print("   - WASD: Move camera")
    print("   - Space: Pause/resume")
    print("   - ESC: Exit")
    
    # Add some planks at different positions
    planks = [
        {
            'id': 'plank_1',
            'position': np.array([0.0, 3.0, 0.0]),
            'dimensions': np.array([2.0, 0.1, 0.5]),  # 2m x 10cm x 50cm
            'density': 600.0  # kg/m³ (oak wood)
        },
        {
            'id': 'plank_2', 
            'position': np.array([1.5, 2.5, 0.0]),
            'dimensions': np.array([1.5, 0.08, 0.3]),  # 1.5m x 8cm x 30cm
            'density': 450.0  # kg/m³ (pine wood)
        },
        {
            'id': 'plank_3',
            'position': np.array([-1.0, 4.0, 0.5]),
            'dimensions': np.array([1.0, 0.05, 0.2]),  # 1m x 5cm x 20cm
            'density': 800.0  # kg/m³ (hardwood)
        }
    ]
    
    # Add planks to simulation
    for plank in planks:
        success = adapter.add_plank(
            plank_id=plank['id'],
            position=plank['position'],
            dimensions=plank['dimensions'],
            density=plank['density']
        )
        if success:
            print(f"✅ Added {plank['id']} at position {plank['position']}")
        else:
            print(f"❌ Failed to add {plank['id']}")
    
    print("\n🎬 Starting simulation...")
    print("Press Ctrl+C to stop the simulation")
    
    # Run simulation loop
    try:
        step = 0
        while True:
            # Step the simulation
            result = adapter.step_simulation(
                plank_state={},
                ocean_state={'wave_height': 0.1, 'wave_frequency': 0.5},
                delta_t=0.01
            )
            
            # Print status every 100 steps (1 second of simulation time)
            if step % 100 == 0:
                print(f"Step {step}: Time = {result.get('time', 0):.2f}s")
                for plank_id, plank_data in result.get('planks', {}).items():
                    pos = plank_data.get('position', [0, 0, 0])
                    print(f"  {plank_id}: ({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f})")
            
            step += 1
            time.sleep(0.01)  # Real-time simulation
            
    except KeyboardInterrupt:
        print("\n🛑 Simulation stopped by user")
    
    # Cleanup
    adapter.cleanup()
    print("👋 Goodbye!")

if __name__ == "__main__":
    main()
