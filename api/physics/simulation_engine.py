"""
Simulation Engine - Implementation of Simulation concept.

This module controls the execution and state management of the plank-ocean physics simulation.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass, asdict
import json
import time
from pathlib import Path

from .plank_model import PlankModel, PlankState
from .ocean_model import OceanModel, WavesModel, OceanState, WaveSystemState
from .force_calculator import ForceCalculator
from .genesis_adapter import GenesisAdapter


@dataclass
class SimulationFrame:
    """Data class representing one simulation frame."""
    timestamp: float
    plank_position: np.ndarray
    plank_orientation: np.ndarray
    plank_velocity: np.ndarray
    plank_angular_velocity: np.ndarray
    forces_applied: np.ndarray
    torques_applied: np.ndarray
    wave_height_at_plank: float
    submerged_volume: float
    wetted_area: float
    force_breakdown: Dict[str, np.ndarray]


class SimulationEngine:
    """Implementation of Simulation concept for controlling simulation execution."""
    
    def __init__(self, use_genesis: bool = True):
        """
        Initialize the simulation engine.
        
        Args:
            use_genesis: Whether to use Genesis physics engine
        """
        # Time and control parameters
        self.current_time: float = 0.0
        self.time_step: float = 0.01  # 10ms default
        self.is_running: bool = False
        self.max_time: float = 10.0
        
        # Component models
        self.plank_model = PlankModel()
        self.ocean_model = OceanModel()
        self.waves_model = WavesModel()
        self.force_calculator = ForceCalculator()
        
        # Physics engine adapter
        self.genesis_adapter = GenesisAdapter(use_genesis=use_genesis)
        
        # Simulation data storage
        self.simulation_data: List[SimulationFrame] = []
        self.main_plank_id: Optional[str] = None
        
        # Performance monitoring
        self._step_times: List[float] = []
        self._total_steps: int = 0
    
    def create(self, time_step: float = 0.01, max_time: float = 10.0) -> bool:
        """
        Create a new simulation instance.
        
        Args:
            time_step: Simulation time step in seconds
            max_time: Maximum simulation time in seconds
            
        Returns:
            True if successful
        """
        self.current_time = 0.0
        self.time_step = time_step
        self.is_running = False
        self.max_time = max_time
        self.simulation_data.clear()
        self._step_times.clear()
        self._total_steps = 0
        
        return True
    
    def initialize_components(self, plank_config: Dict[str, Any],
                            ocean_config: Dict[str, Any],
                            waves_config: Dict[str, Any]) -> bool:
        """
        Initialize simulation components with specified configurations.
        
        Args:
            plank_config: Plank initialization parameters
            ocean_config: Ocean initialization parameters
            waves_config: Waves initialization parameters
            
        Returns:
            True if successful
        """
        try:
            # Initialize ocean
            self.ocean_model.create(
                density=ocean_config.get('density', 1025.0),
                temperature=ocean_config.get('temperature', 15.0),
                salinity=ocean_config.get('salinity', 35.0)
            )
            
            if 'current_velocity' in ocean_config:
                self.ocean_model.set_current(np.array(ocean_config['current_velocity']))
            
            # Initialize waves
            self.waves_model.create(sea_state=waves_config.get('sea_state', 'calm'))
            
            if 'significant_height' in waves_config and 'peak_period' in waves_config:
                self.waves_model.generate_sea_state(
                    waves_config['significant_height'],
                    waves_config['peak_period'],
                    waves_config.get('num_components', 20)
                )
            
            # Initialize plank
            position = np.array(plank_config.get('position', [0.0, 0.5, 0.0]))
            dimensions = np.array(plank_config.get('dimensions', [2.0, 0.3, 0.1]))
            density = plank_config.get('density', 600.0)
            
            self.main_plank_id = self.plank_model.create(position, dimensions, density)
            
            # Add plank to Genesis adapter
            self.genesis_adapter.add_plank(self.main_plank_id, position, dimensions, density)
            
            return True
            
        except Exception as e:
            print(f"Failed to initialize components: {e}")
            return False
    
    def start(self) -> bool:
        """
        Start simulation execution.
        
        Returns:
            True if successful
        """
        if self.main_plank_id is None:
            print("Cannot start simulation: no plank initialized")
            return False
        
        self.is_running = True
        print(f"Simulation started (dt={self.time_step}s, max_time={self.max_time}s)")
        return True
    
    def pause(self) -> bool:
        """
        Pause simulation execution.
        
        Returns:
            True if successful
        """
        self.is_running = False
        print("Simulation paused")
        return True
    
    def step(self) -> Tuple[bool, Optional[SimulationFrame]]:
        """
        Execute one simulation time step.
        
        Returns:
            Tuple of (success, simulation_frame)
        """
        if not self.is_running:
            return False, None
        
        if self.main_plank_id is None:
            return False, None
        
        step_start_time = time.time()
        
        try:
            # Get current states
            plank_state = self.plank_model.get_plank_state(self.main_plank_id)
            ocean_state = self.ocean_model.get_ocean_state()
            waves_state = self.waves_model.get_wave_system_state()
            
            if plank_state is None or ocean_state is None or waves_state is None:
                return False, None
            
            # Advance wave time
            self.waves_model.advance_time(self.time_step)
            
            # Calculate water surface height function
            def water_height_func(pos_2d: np.ndarray) -> float:
                return self.waves_model.get_height_at(pos_2d, self.current_time)
            
            # Calculate submerged volume and wetted area
            success, submerged_volume = self.plank_model.calculate_submerged_volume(
                self.main_plank_id, water_height_func, resolution=8
            )
            if not success:
                return False, None
            
            success, wetted_area = self.plank_model.calculate_wetted_area(
                self.main_plank_id, water_height_func
            )
            if not success:
                return False, None
            
            # Get sub-volume centers for force calculations
            subvolume_centers = self.plank_model.get_subvolume_centers(
                self.main_plank_id, resolution=8
            )
            if subvolume_centers is None:
                return False, None
            
            # Calculate water heights at sub-volume centers
            water_heights = np.array([
                water_height_func(center[:2]) for center in subvolume_centers
            ])
            
            # Calculate all forces and torques
            total_force, total_torque, force_breakdown = self.force_calculator.calculate_total_forces(
                plank_state, ocean_state, waves_state, self.current_time,
                subvolume_centers, water_heights, submerged_volume, wetted_area
            )
            
            # Update plank state using physics integration
            if hasattr(self.genesis_adapter, 'use_genesis') and self.genesis_adapter.use_genesis:
                # Use Genesis for physics integration
                plank_dict = {
                    'position': plank_state.position,
                    'orientation': plank_state.orientation,
                    'linear_velocity': plank_state.linear_velocity,
                    'angular_velocity': plank_state.angular_velocity
                }
                ocean_dict = {
                    'water_density': ocean_state.water_density,
                    'current_velocity': ocean_state.current_velocity
                }
                
                result = self.genesis_adapter.step_simulation(plank_dict, ocean_dict, self.time_step)
                
                if self.main_plank_id in result.get('planks', {}):
                    updated_state = result['planks'][self.main_plank_id]
                    self.plank_model.update_state(
                        self.main_plank_id,
                        updated_state['position'],
                        updated_state['orientation'],
                        updated_state['linear_velocity'],
                        updated_state['angular_velocity']
                    )
            else:
                # Use force calculator for integration
                updated_plank_state = self.force_calculator.apply_forces(
                    plank_state, total_force, total_torque, self.time_step
                )
                
                self.plank_model.update_state(
                    self.main_plank_id,
                    updated_plank_state.position,
                    updated_plank_state.orientation,
                    updated_plank_state.linear_velocity,
                    updated_plank_state.angular_velocity
                )
            
            # Increment time
            self.current_time += self.time_step
            self._total_steps += 1
            
            # Get wave height at plank position
            plank_pos_updated = self.plank_model.get_plank_state(self.main_plank_id)
            wave_height_at_plank = self.waves_model.get_height_at(
                plank_pos_updated.position[:2], self.current_time
            )
            
            # Create simulation frame
            frame = SimulationFrame(
                timestamp=self.current_time,
                plank_position=plank_pos_updated.position.copy(),
                plank_orientation=plank_pos_updated.orientation.copy(),
                plank_velocity=plank_pos_updated.linear_velocity.copy(),
                plank_angular_velocity=plank_pos_updated.angular_velocity.copy(),
                forces_applied=total_force.copy(),
                torques_applied=total_torque.copy(),
                wave_height_at_plank=wave_height_at_plank,
                submerged_volume=submerged_volume,
                wetted_area=wetted_area,
                force_breakdown={k: v.copy() for k, v in force_breakdown.items()}
            )
            
            # Store frame data
            self.simulation_data.append(frame)
            
            # Check if simulation should stop
            if self.current_time >= self.max_time:
                self.is_running = False
                print(f"Simulation completed at t={self.current_time:.3f}s")
            
            # Record step performance
            step_time = time.time() - step_start_time
            self._step_times.append(step_time)
            
            return True, frame
            
        except Exception as e:
            print(f"Simulation step failed: {e}")
            self.is_running = False
            return False, None
    
    def reset(self, initial_plank_config: Optional[Dict[str, Any]] = None) -> bool:
        """
        Reset simulation to initial conditions.
        
        Args:
            initial_plank_config: Optional new plank configuration
            
        Returns:
            True if successful
        """
        self.current_time = 0.0
        self.is_running = False
        self.simulation_data.clear()
        self._step_times.clear()
        self._total_steps = 0
        
        if initial_plank_config and self.main_plank_id:
            # Reset plank to new initial state
            position = np.array(initial_plank_config.get('position', [0.0, 0.5, 0.0]))
            
            plank_state = self.plank_model.get_plank_state(self.main_plank_id)
            if plank_state:
                plank_state.position = position
                plank_state.linear_velocity = np.zeros(3)
                plank_state.angular_velocity = np.zeros(3)
                plank_state.orientation = np.array([1.0, 0.0, 0.0, 0.0])
        
        # Reset wave time
        if self.waves_model.wave_system:
            self.waves_model.wave_system.time = 0.0
        
        print("Simulation reset")
        return True
    
    def save_state(self, filename: str) -> bool:
        """
        Save current simulation state to file.
        
        Args:
            filename: Path to save file
            
        Returns:
            True if successful
        """
        try:
            state_data = {
                'metadata': {
                    'current_time': self.current_time,
                    'time_step': self.time_step,
                    'is_running': self.is_running,
                    'max_time': self.max_time,
                    'main_plank_id': self.main_plank_id,
                    'total_steps': self._total_steps
                },
                'plank_model': self.plank_model.to_dict(),
                'waves_model': self.waves_model.to_dict(),
                'simulation_data': [self._frame_to_dict(frame) for frame in self.simulation_data],
                'ocean_state': {
                    'water_density': self.ocean_model.ocean_state.water_density,
                    'water_temperature': self.ocean_model.ocean_state.water_temperature,
                    'salinity': self.ocean_model.ocean_state.salinity,
                    'current_velocity': self.ocean_model.ocean_state.current_velocity.tolist(),
                    'viscosity': self.ocean_model.ocean_state.viscosity,
                    'surface_tension': self.ocean_model.ocean_state.surface_tension
                } if self.ocean_model.ocean_state else {}
            }
            
            with open(filename, 'w') as f:
                json.dump(state_data, f, indent=2)
            
            print(f"Simulation state saved to {filename}")
            return True
            
        except Exception as e:
            print(f"Failed to save simulation state: {e}")
            return False
    
    def load_state(self, filename: str) -> bool:
        """
        Load simulation state from file.
        
        Args:
            filename: Path to load file
            
        Returns:
            True if successful
        """
        try:
            with open(filename, 'r') as f:
                state_data = json.load(f)
            
            # Restore metadata
            metadata = state_data['metadata']
            self.current_time = metadata['current_time']
            self.time_step = metadata['time_step']
            self.is_running = metadata['is_running']
            self.max_time = metadata['max_time']
            self.main_plank_id = metadata['main_plank_id']
            self._total_steps = metadata.get('total_steps', 0)
            
            # Restore models
            self.plank_model.from_dict(state_data['plank_model'])
            self.waves_model.from_dict(state_data['waves_model'])
            
            # Restore ocean state
            if state_data['ocean_state']:
                ocean_data = state_data['ocean_state']
                self.ocean_model.create(
                    ocean_data['water_density'],
                    ocean_data['water_temperature'],
                    ocean_data['salinity']
                )
                self.ocean_model.set_current(np.array(ocean_data['current_velocity']))
            
            # Restore simulation data
            self.simulation_data = [
                self._dict_to_frame(frame_dict) 
                for frame_dict in state_data['simulation_data']
            ]
            
            print(f"Simulation state loaded from {filename}")
            return True
            
        except Exception as e:
            print(f"Failed to load simulation state: {e}")
            return False
    
    def get_current_frame(self) -> Optional[SimulationFrame]:
        """
        Get frame representing current simulation state.
        
        Returns:
            Current simulation frame or None
        """
        if self.main_plank_id is None:
            return None
        
        plank_state = self.plank_model.get_plank_state(self.main_plank_id)
        if plank_state is None:
            return None
        
        # Calculate current wave height
        wave_height = 0.0
        if self.waves_model.wave_system:
            wave_height = self.waves_model.get_height_at(
                plank_state.position[:2], self.current_time
            )
        
        return SimulationFrame(
            timestamp=self.current_time,
            plank_position=plank_state.position.copy(),
            plank_orientation=plank_state.orientation.copy(),
            plank_velocity=plank_state.linear_velocity.copy(),
            plank_angular_velocity=plank_state.angular_velocity.copy(),
            forces_applied=np.zeros(3),  # Would need to track from last step
            torques_applied=np.zeros(3),
            wave_height_at_plank=wave_height,
            submerged_volume=plank_state.submerged_volume,
            wetted_area=plank_state.wetted_surface_area,
            force_breakdown={}
        )
    
    def get_simulation_summary(self) -> Dict[str, Any]:
        """
        Calculate summary statistics for simulation run.
        
        Returns:
            Dictionary of summary statistics
        """
        if not self.simulation_data:
            return {}
        
        positions = np.array([frame.plank_position for frame in self.simulation_data])
        velocities = np.array([frame.plank_velocity for frame in self.simulation_data])
        forces = np.array([frame.forces_applied for frame in self.simulation_data])
        
        summary = {
            'total_frames': len(self.simulation_data),
            'simulation_duration': self.current_time,
            'average_step_time': np.mean(self._step_times) if self._step_times else 0.0,
            'position_range': {
                'x': [float(np.min(positions[:, 0])), float(np.max(positions[:, 0]))],
                'y': [float(np.min(positions[:, 1])), float(np.max(positions[:, 1]))],
                'z': [float(np.min(positions[:, 2])), float(np.max(positions[:, 2]))]
            },
            'max_velocity': float(np.max(np.linalg.norm(velocities, axis=1))),
            'max_force': float(np.max(np.linalg.norm(forces, axis=1))),
            'average_submerged_volume': float(np.mean([frame.submerged_volume for frame in self.simulation_data])),
            'final_position': positions[-1].tolist(),
            'final_velocity': velocities[-1].tolist()
        }
        
        return summary
    
    def run_complete_simulation(self, max_steps: Optional[int] = None) -> bool:
        """
        Run simulation until completion or max steps.
        
        Args:
            max_steps: Maximum number of steps (None for unlimited)
            
        Returns:
            True if simulation completed successfully
        """
        if not self.start():
            return False
        
        step_count = 0
        while self.is_running:
            success, frame = self.step()
            if not success:
                print("Simulation failed during execution")
                return False
            
            step_count += 1
            if max_steps and step_count >= max_steps:
                print(f"Simulation stopped after {max_steps} steps")
                self.pause()
                break
        
        print(f"Simulation completed: {step_count} steps, {self.current_time:.3f}s")
        return True
    
    def _frame_to_dict(self, frame: SimulationFrame) -> Dict[str, Any]:
        """Convert simulation frame to dictionary for serialization."""
        frame_dict = asdict(frame)
        
        # Convert numpy arrays to lists
        for key, value in frame_dict.items():
            if isinstance(value, np.ndarray):
                frame_dict[key] = value.tolist()
            elif key == 'force_breakdown' and isinstance(value, dict):
                frame_dict[key] = {k: v.tolist() if isinstance(v, np.ndarray) else v 
                                 for k, v in value.items()}
        
        return frame_dict
    
    def _dict_to_frame(self, frame_dict: Dict[str, Any]) -> SimulationFrame:
        """Convert dictionary to simulation frame."""
        # Convert lists back to numpy arrays
        numpy_fields = ['plank_position', 'plank_orientation', 'plank_velocity', 
                       'plank_angular_velocity', 'forces_applied', 'torques_applied']
        
        for field in numpy_fields:
            if field in frame_dict:
                frame_dict[field] = np.array(frame_dict[field])
        
        # Handle force breakdown
        if 'force_breakdown' in frame_dict:
            frame_dict['force_breakdown'] = {
                k: np.array(v) if isinstance(v, list) else v
                for k, v in frame_dict['force_breakdown'].items()
            }
        
        return SimulationFrame(**frame_dict)
    
    def cleanup(self):
        """Clean up simulation resources."""
        self.genesis_adapter.cleanup()
        self.simulation_data.clear()
        self._step_times.clear()
