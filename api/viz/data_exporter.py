"""
Data Exporter - Exports simulation data for visualization and analysis.

This module handles exporting simulation data in various formats for
frontend visualization and external analysis tools.
"""

import numpy as np
import json
from typing import Dict, List, Tuple, Optional, Any, Union
from pathlib import Path
import csv
from datetime import datetime


class DataExporter:
    """Handles exporting simulation data for visualization and analysis."""
    
    def __init__(self):
        """Initialize the data exporter."""
        self.supported_formats = ['json', 'csv', 'numpy', 'websocket']
    
    def export_for_websocket(self, simulation_frame: Dict[str, Any]) -> str:
        """
        Export single simulation frame for WebSocket transmission.
        
        Args:
            simulation_frame: Single simulation frame dictionary
            
        Returns:
            JSON string for WebSocket transmission
        """
        # Extract essential data for real-time visualization
        websocket_data = {
            'timestamp': simulation_frame.get('timestamp', 0.0),
            'plank': {
                'position': self._array_to_list(simulation_frame.get('plank_position', [0, 0, 0])),
                'orientation': self._array_to_list(simulation_frame.get('plank_orientation', [1, 0, 0, 0])),
                'velocity': self._array_to_list(simulation_frame.get('plank_velocity', [0, 0, 0])),
                'angular_velocity': self._array_to_list(simulation_frame.get('plank_angular_velocity', [0, 0, 0]))
            },
            'environment': {
                'wave_height': simulation_frame.get('wave_height_at_plank', 0.0),
                'submerged_volume': simulation_frame.get('submerged_volume', 0.0),
                'wetted_area': simulation_frame.get('wetted_area', 0.0)
            },
            'forces': {
                'total_force': self._array_to_list(simulation_frame.get('forces_applied', [0, 0, 0])),
                'total_torque': self._array_to_list(simulation_frame.get('torques_applied', [0, 0, 0]))
            }
        }
        
        # Include force breakdown if available
        if 'force_breakdown' in simulation_frame:
            force_breakdown = simulation_frame['force_breakdown']
            websocket_data['forces']['breakdown'] = {
                key: self._array_to_list(value) 
                for key, value in force_breakdown.items()
                if isinstance(value, (list, np.ndarray))
            }
        
        return json.dumps(websocket_data)
    
    def export_complete_simulation(self, simulation_data: List[Dict[str, Any]], 
                                  filepath: str, format_type: str = 'json',
                                  include_metadata: bool = True) -> bool:
        """
        Export complete simulation dataset to file.
        
        Args:
            simulation_data: List of simulation frames
            filepath: Output file path
            format_type: Export format ('json', 'csv', 'numpy')
            include_metadata: Whether to include metadata
            
        Returns:
            True if export successful
        """
        if format_type not in self.supported_formats:
            raise ValueError(f"Unsupported format: {format_type}")
        
        if not simulation_data:
            print("No simulation data to export")
            return False
        
        try:
            if format_type == 'json':
                return self._export_json(simulation_data, filepath, include_metadata)
            elif format_type == 'csv':
                return self._export_csv(simulation_data, filepath, include_metadata)
            elif format_type == 'numpy':
                return self._export_numpy(simulation_data, filepath, include_metadata)
            else:
                return False
                
        except Exception as e:
            print(f"Export failed: {e}")
            return False
    
    def export_time_series(self, simulation_data: List[Dict[str, Any]], 
                          variables: List[str], filepath: str) -> bool:
        """
        Export specific time series variables to CSV.
        
        Args:
            simulation_data: List of simulation frames
            variables: List of variable names to export
            filepath: Output CSV file path
            
        Returns:
            True if export successful
        """
        if not simulation_data:
            return False
        
        try:
            with open(filepath, 'w', newline='') as csvfile:
                # Prepare header
                header = ['timestamp']
                for var in variables:
                    if var in ['plank_position', 'plank_velocity', 'forces_applied', 'torques_applied']:
                        header.extend([f'{var}_x', f'{var}_y', f'{var}_z'])
                    elif var in ['plank_orientation']:
                        header.extend([f'{var}_w', f'{var}_x', f'{var}_y', f'{var}_z'])
                    else:
                        header.append(var)
                
                writer = csv.writer(csvfile)
                writer.writerow(header)
                
                # Write data rows
                for frame in simulation_data:
                    row = [frame.get('timestamp', 0.0)]
                    
                    for var in variables:
                        if var in frame:
                            value = frame[var]
                            if isinstance(value, (list, np.ndarray)):
                                row.extend(self._array_to_list(value))
                            else:
                                row.append(value)
                        else:
                            # Handle missing variables
                            if var in ['plank_position', 'plank_velocity', 'forces_applied', 'torques_applied']:
                                row.extend([0.0, 0.0, 0.0])
                            elif var == 'plank_orientation':
                                row.extend([1.0, 0.0, 0.0, 0.0])
                            else:
                                row.append(0.0)
                    
                    writer.writerow(row)
            
            return True
            
        except Exception as e:
            print(f"Time series export failed: {e}")
            return False
    
    def export_animation_data(self, simulation_data: List[Dict[str, Any]], 
                             filepath: str, frame_skip: int = 1) -> bool:
        """
        Export data optimized for animation visualization.
        
        Args:
            simulation_data: List of simulation frames
            filepath: Output JSON file path
            frame_skip: Export every nth frame to reduce size
            
        Returns:
            True if export successful
        """
        if not simulation_data:
            return False
        
        try:
            # Select frames with skipping
            selected_frames = simulation_data[::frame_skip]
            
            animation_data = {
                'metadata': {
                    'total_frames': len(selected_frames),
                    'original_frames': len(simulation_data),
                    'frame_skip': frame_skip,
                    'duration': selected_frames[-1]['timestamp'] if selected_frames else 0.0,
                    'export_time': datetime.now().isoformat()
                },
                'frames': []
            }
            
            for frame in selected_frames:
                frame_data = {
                    'time': frame.get('timestamp', 0.0),
                    'plank_position': self._array_to_list(frame.get('plank_position', [0, 0, 0])),
                    'plank_orientation': self._array_to_list(frame.get('plank_orientation', [1, 0, 0, 0])),
                    'wave_height': frame.get('wave_height_at_plank', 0.0),
                    'submerged_volume': frame.get('submerged_volume', 0.0)
                }
                animation_data['frames'].append(frame_data)
            
            with open(filepath, 'w') as f:
                json.dump(animation_data, f, indent=2)
            
            return True
            
        except Exception as e:
            print(f"Animation data export failed: {e}")
            return False
    
    def export_summary_statistics(self, simulation_data: List[Dict[str, Any]], 
                                 filepath: str) -> bool:
        """
        Export summary statistics of the simulation.
        
        Args:
            simulation_data: List of simulation frames
            filepath: Output JSON file path
            
        Returns:
            True if export successful
        """
        if not simulation_data:
            return False
        
        try:
            # Extract time series
            times = np.array([frame['timestamp'] for frame in simulation_data])
            positions = np.array([frame['plank_position'] for frame in simulation_data])
            velocities = np.array([frame['plank_velocity'] for frame in simulation_data])
            forces = np.array([frame['forces_applied'] for frame in simulation_data])
            
            # Calculate statistics
            summary = {
                'simulation_info': {
                    'total_frames': len(simulation_data),
                    'duration': float(times[-1] - times[0]) if len(times) > 1 else 0.0,
                    'average_timestep': float(np.mean(np.diff(times))) if len(times) > 1 else 0.0
                },
                'position_statistics': {
                    'mean': self._array_to_list(np.mean(positions, axis=0)),
                    'std': self._array_to_list(np.std(positions, axis=0)),
                    'min': self._array_to_list(np.min(positions, axis=0)),
                    'max': self._array_to_list(np.max(positions, axis=0)),
                    'range': self._array_to_list(np.ptp(positions, axis=0))
                },
                'velocity_statistics': {
                    'mean': self._array_to_list(np.mean(velocities, axis=0)),
                    'std': self._array_to_list(np.std(velocities, axis=0)),
                    'max_magnitude': float(np.max(np.linalg.norm(velocities, axis=1)))
                },
                'force_statistics': {
                    'mean': self._array_to_list(np.mean(forces, axis=0)),
                    'std': self._array_to_list(np.std(forces, axis=0)),
                    'max_magnitude': float(np.max(np.linalg.norm(forces, axis=1)))
                }
            }
            
            # Add wave statistics if available
            wave_heights = [frame.get('wave_height_at_plank', 0.0) for frame in simulation_data]
            if any(h != 0.0 for h in wave_heights):
                summary['wave_statistics'] = {
                    'mean_height': float(np.mean(wave_heights)),
                    'std_height': float(np.std(wave_heights)),
                    'max_height': float(np.max(wave_heights)),
                    'min_height': float(np.min(wave_heights))
                }
            
            # Add submersion statistics
            submerged_volumes = [frame.get('submerged_volume', 0.0) for frame in simulation_data]
            summary['submersion_statistics'] = {
                'mean_submerged_volume': float(np.mean(submerged_volumes)),
                'max_submerged_volume': float(np.max(submerged_volumes)),
                'min_submerged_volume': float(np.min(submerged_volumes))
            }
            
            with open(filepath, 'w') as f:
                json.dump(summary, f, indent=2)
            
            return True
            
        except Exception as e:
            print(f"Summary statistics export failed: {e}")
            return False
    
    def create_visualization_config(self, simulation_data: List[Dict[str, Any]],
                                  plank_dimensions: np.ndarray,
                                  ocean_config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Create configuration for frontend visualization.
        
        Args:
            simulation_data: List of simulation frames
            plank_dimensions: Plank dimensions [length, width, thickness]
            ocean_config: Ocean configuration parameters
            
        Returns:
            Visualization configuration dictionary
        """
        if not simulation_data:
            return {}
        
        # Calculate data bounds for camera setup
        positions = np.array([frame['plank_position'] for frame in simulation_data])
        pos_min = np.min(positions, axis=0)
        pos_max = np.max(positions, axis=0)
        pos_center = (pos_min + pos_max) / 2
        pos_range = pos_max - pos_min
        
        # Calculate appropriate camera distance
        max_range = np.max(pos_range)
        camera_distance = max(max_range * 2, 10.0)  # Ensure minimum distance
        
        config = {
            'scene': {
                'camera': {
                    'initial_position': [
                        float(pos_center[0] + camera_distance),
                        float(pos_center[1] + camera_distance * 0.5),
                        float(pos_center[2] + camera_distance)
                    ],
                    'look_at': self._array_to_list(pos_center),
                    'up': [0, 1, 0]
                },
                'lighting': {
                    'ambient_intensity': 0.4,
                    'directional_light': {
                        'direction': [-1, -1, -0.5],
                        'intensity': 0.8,
                        'color': [1, 1, 1]
                    }
                }
            },
            'objects': {
                'plank': {
                    'dimensions': self._array_to_list(plank_dimensions),
                    'color': [0.8, 0.6, 0.4],  # Wood color
                    'material': 'phong'
                },
                'water': {
                    'level': 0.0,  # Sea level
                    'color': [0.2, 0.5, 0.8, 0.7],  # Blue with transparency
                    'grid_size': float(max_range * 2),
                    'wave_animation': True
                },
                'coordinate_axes': {
                    'show': True,
                    'length': float(max_range * 0.5)
                }
            },
            'animation': {
                'total_frames': len(simulation_data),
                'duration': float(simulation_data[-1]['timestamp'] - simulation_data[0]['timestamp']),
                'playback_speed': 1.0,
                'loop': True
            },
            'data_bounds': {
                'position_min': self._array_to_list(pos_min),
                'position_max': self._array_to_list(pos_max),
                'position_center': self._array_to_list(pos_center),
                'position_range': self._array_to_list(pos_range)
            },
            'physics_visualization': {
                'show_forces': True,
                'force_scale': 0.1,  # Scale factor for force arrows
                'show_velocity': True,
                'velocity_scale': 1.0,
                'show_submerged_volume': True
            }
        }
        
        return config
    
    def _export_json(self, simulation_data: List[Dict[str, Any]], 
                    filepath: str, include_metadata: bool) -> bool:
        """Export simulation data to JSON format."""
        export_data = {
            'simulation_data': []
        }
        
        if include_metadata:
            export_data['metadata'] = {
                'export_time': datetime.now().isoformat(),
                'num_frames': len(simulation_data),
                'duration': simulation_data[-1]['timestamp'] - simulation_data[0]['timestamp'] if simulation_data else 0.0,
                'format_version': '1.0'
            }
        
        # Convert simulation frames to JSON-serializable format
        for frame in simulation_data:
            json_frame = {}
            for key, value in frame.items():
                if isinstance(value, np.ndarray):
                    json_frame[key] = value.tolist()
                elif isinstance(value, dict):
                    # Handle nested dictionaries (like force_breakdown)
                    json_frame[key] = {
                        k: v.tolist() if isinstance(v, np.ndarray) else v
                        for k, v in value.items()
                    }
                else:
                    json_frame[key] = value
            export_data['simulation_data'].append(json_frame)
        
        with open(filepath, 'w') as f:
            json.dump(export_data, f, indent=2)
        
        return True
    
    def _export_csv(self, simulation_data: List[Dict[str, Any]], 
                   filepath: str, include_metadata: bool) -> bool:
        """Export simulation data to CSV format."""
        if not simulation_data:
            return False
        
        # Flatten the data structure for CSV
        flattened_data = []
        for frame in simulation_data:
            flat_frame = {'timestamp': frame.get('timestamp', 0.0)}
            
            # Flatten arrays
            for key in ['plank_position', 'plank_velocity', 'forces_applied', 'torques_applied']:
                if key in frame:
                    value = frame[key]
                    if isinstance(value, (list, np.ndarray)):
                        for i, component in enumerate(['x', 'y', 'z']):
                            flat_frame[f'{key}_{component}'] = value[i] if i < len(value) else 0.0
            
            # Handle orientation quaternion
            if 'plank_orientation' in frame:
                quat = frame['plank_orientation']
                for i, component in enumerate(['w', 'x', 'y', 'z']):
                    flat_frame[f'plank_orientation_{component}'] = quat[i] if i < len(quat) else 0.0
            
            # Handle scalar values
            for key in ['wave_height_at_plank', 'submerged_volume', 'wetted_area']:
                flat_frame[key] = frame.get(key, 0.0)
            
            flattened_data.append(flat_frame)
        
        # Write CSV
        if flattened_data:
            fieldnames = list(flattened_data[0].keys())
            with open(filepath, 'w', newline='') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                
                if include_metadata:
                    # Write metadata as comments
                    csvfile.write(f"# Export time: {datetime.now().isoformat()}\n")
                    csvfile.write(f"# Number of frames: {len(simulation_data)}\n")
                    csvfile.write(f"# Duration: {simulation_data[-1]['timestamp'] - simulation_data[0]['timestamp']:.3f} seconds\n")
                
                writer.writeheader()
                writer.writerows(flattened_data)
        
        return True
    
    def _export_numpy(self, simulation_data: List[Dict[str, Any]], 
                     filepath: str, include_metadata: bool) -> bool:
        """Export simulation data to NumPy format."""
        # Extract time series arrays
        times = np.array([frame['timestamp'] for frame in simulation_data])
        positions = np.array([frame['plank_position'] for frame in simulation_data])
        orientations = np.array([frame['plank_orientation'] for frame in simulation_data])
        velocities = np.array([frame['plank_velocity'] for frame in simulation_data])
        angular_velocities = np.array([frame['plank_angular_velocity'] for frame in simulation_data])
        forces = np.array([frame['forces_applied'] for frame in simulation_data])
        torques = np.array([frame['torques_applied'] for frame in simulation_data])
        
        # Prepare data dictionary
        data_dict = {
            'times': times,
            'positions': positions,
            'orientations': orientations,
            'velocities': velocities,
            'angular_velocities': angular_velocities,
            'forces': forces,
            'torques': torques
        }
        
        # Add optional arrays if present
        if 'wave_height_at_plank' in simulation_data[0]:
            data_dict['wave_heights'] = np.array([frame['wave_height_at_plank'] for frame in simulation_data])
        
        if 'submerged_volume' in simulation_data[0]:
            data_dict['submerged_volumes'] = np.array([frame['submerged_volume'] for frame in simulation_data])
        
        if include_metadata:
            data_dict['metadata'] = {
                'export_time': datetime.now().isoformat(),
                'num_frames': len(simulation_data),
                'duration': float(times[-1] - times[0]) if len(times) > 1 else 0.0
            }
        
        # Save as compressed NumPy archive
        np.savez_compressed(filepath, **data_dict)
        
        return True
    
    def _array_to_list(self, array: Union[np.ndarray, List]) -> List[float]:
        """Convert numpy array or list to list of floats."""
        if isinstance(array, np.ndarray):
            return array.astype(float).tolist()
        elif isinstance(array, list):
            return [float(x) for x in array]
        else:
            return [float(array)]
