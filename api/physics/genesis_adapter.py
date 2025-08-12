"""
Genesis Adapter - Interface for Genesis physics engine with NumPy fallback.

This module provides a consistent API for plank-ocean interactions, using Genesis
when available and falling back to NumPy-based Euler integration.
"""
import logging
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import warnings

logger = logging.getLogger(__name__)

try:
    import genesis as gs
    GENESIS_AVAILABLE = True
    logger.info("✓ Genesis successfully imported")
except ImportError as e:
    GENESIS_AVAILABLE = False
    logger.error(f"✗ Genesis import failed: {e}")
    gs = None

class GenesisAdapter:
    """Adapter class providing unified interface for physics calculations."""
    
    def __init__(self, use_genesis: bool = True, gpu: bool = False, show_viewer: bool = True):
        """
        Initialize the physics adapter.
        
        Args:
            use_genesis: Whether to use Genesis if available
            gpu: Whether to use GPU acceleration (Genesis only)
            show_viewer: Whether to show the Genesis viewer window
        """
        self.use_genesis = use_genesis and GENESIS_AVAILABLE
        self.gpu = gpu
        self.show_viewer = show_viewer
        self.scene = None
        self.plank_entities = {}
        self.time = 0.0
        
        if self.use_genesis:
            self._initialize_genesis()
        else:
            self._initialize_numpy_fallback()
    
    def _initialize_genesis(self):
        """Initialize Genesis physics engine."""
        try:
            # Check if Genesis is already initialized
            try:
                # Use CPU backend for better stability on macOS
                gs.init(backend=gs.cpu)
                logger.info("✓ Genesis backend initialized with CPU")
            except Exception as init_error:
                if "already initialized" in str(init_error):
                    logger.info("✓ Genesis already initialized, reusing existing instance")
                else:
                    raise init_error
            
            # Create scene with corrected options for Genesis 0.2.1
            self.scene = gs.Scene(
                sim_options=gs.options.SimOptions(
                    dt=0.01,  # 10ms time step
                    substeps=4,
                    gravity=(0, -9.81, 0)
                ),
                viewer_options=gs.options.ViewerOptions(
                    camera_pos=(5.0, 5.0, 5.0),
                    camera_lookat=(0.0, 0.0, 0.0),
                ),
                vis_options=gs.options.VisOptions(
                    show_world_frame=True,
                ),
                show_viewer=self.show_viewer  # Use the instance setting
            )
            
            logger.info("✓ Genesis scene created successfully")
            
            # Add water plane (for visualization and collision)
            water_plane_morph = gs.morphs.Plane()
            water_plane_morph.pos = (0, 0, 0)
            
            self.water_plane = self.scene.add_entity(
                morph=water_plane_morph,
                material=gs.materials.Rigid(
                    rho=1000.0,  # Water density
                    friction=0.1,
                    coup_restitution=0.0  # Avoid instability
                )
            )
            
            # Don't build the scene yet - wait for planks to be added
            self.scene_built = False
            
            logger.info("✓ Genesis physics engine initialized successfully")
            print("Using Genesis physics engine with CPU backend")
            
        except Exception as e:
            logger.warning(f"Genesis initialization failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            logger.info("Falling back to NumPy physics engine")
            self.use_genesis = False
            self._initialize_numpy_fallback()
    
    def _initialize_numpy_fallback(self):
        """Initialize NumPy-based fallback physics."""
        self.gravity = np.array([0, -9.81, 0])
        self.water_density = 1025.0  # kg/m³
        self.air_density = 1.225  # kg/m³
        logger.info("✓ NumPy fallback physics engine initialized")
        print("Using NumPy fallback physics engine")
    
    def add_plank(self, plank_id: str, position: np.ndarray, 
                  dimensions: np.ndarray, density: float) -> bool:
        """
        Add a plank to the simulation.
        
        Args:
            plank_id: Unique identifier for the plank
            position: Initial position [x, y, z]
            dimensions: Plank dimensions [length, width, thickness]
            density: Wood density in kg/m³
            
        Returns:
            True if successful, False otherwise
        """
        if self.use_genesis:
            return self._add_plank_genesis(plank_id, position, dimensions, density)
        else:
            return self._add_plank_numpy(plank_id, position, dimensions, density)
        
    
    def _add_plank_genesis(self, plank_id: str, position: np.ndarray,
                      dimensions: np.ndarray, density: float) -> bool:
        """Add plank using Genesis."""
        try:
            # If scene is already built, we need to recreate it
            if hasattr(self, 'scene_built') and self.scene_built:
                logger.info("Scene already built, recreating to add new plank...")
                self._rebuild_scene_with_new_plank(plank_id, position, dimensions, density)
                return True
            
            # Create box geometry for plank
            plank_morph = gs.morphs.Box(size=dimensions)
            plank_morph.pos = tuple(position)
            
            plank_entity = self.scene.add_entity(
                morph=plank_morph,
                material=gs.materials.Rigid(rho=density)
            )
            
            self.plank_entities[plank_id] = {
                'entity': plank_entity,
                'dimensions': dimensions.copy(),
                'density': density,
                'mass': density * np.prod(dimensions),
                'initial_position': position.copy()
            }
            
            logger.info(f"✓ Plank {plank_id} added to Genesis scene")
            return True
            
        except Exception as e:
            logger.error(f"✗ Failed to add plank to Genesis: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False
    
    def _rebuild_scene_with_new_plank(self, new_plank_id: str, new_position: np.ndarray,
                                     new_dimensions: np.ndarray, new_density: float):
        """Rebuild the entire scene with existing planks plus a new one."""
        logger.info("Rebuilding Genesis scene with new plank...")
        
        # Store existing plank data
        existing_planks = {}
        for plank_id, plank_data in self.plank_entities.items():
            if self.use_genesis and hasattr(plank_data['entity'], 'get_pos'):
                # Get current state if available
                try:
                    existing_planks[plank_id] = {
                        'position': np.array(plank_data['entity'].get_pos()),
                        'dimensions': plank_data['dimensions'],
                        'density': plank_data['density']
                    }
                except:
                    # Use stored data as fallback
                    existing_planks[plank_id] = {
                        'position': plank_data.get('initial_position', np.array([0, 1, 0])),
                        'dimensions': plank_data['dimensions'],
                        'density': plank_data['density']
                    }
            else:
                # Use stored data as fallback
                existing_planks[plank_id] = {
                    'position': plank_data.get('initial_position', np.array([0, 1, 0])),
                    'dimensions': plank_data['dimensions'],
                    'density': plank_data['density']
                }
        
        # Add the new plank to the list
        existing_planks[new_plank_id] = {
            'position': new_position,
            'dimensions': new_dimensions,
            'density': new_density
        }
        
        # Recreate the scene
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                dt=0.01,
                substeps=4,
                gravity=(0, -9.81, 0)
            ),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(5.0, 5.0, 5.0),
                camera_lookat=(0.0, 0.0, 0.0),
            ),
            vis_options=gs.options.VisOptions(
                show_world_frame=True,
            ),
            show_viewer=False
        )
        
        # Re-add water plane
        water_plane_morph = gs.morphs.Plane()
        water_plane_morph.pos = (0, 0, 0)
        
        self.water_plane = self.scene.add_entity(
            morph=water_plane_morph,
            material=gs.materials.Rigid(
                rho=1000.0,
                friction=0.1,
                coup_restitution=0.0
            )
        )
        
        # Re-add all planks
        self.plank_entities = {}
        for plank_id, plank_info in existing_planks.items():
            plank_morph = gs.morphs.Box(size=plank_info['dimensions'])
            plank_morph.pos = tuple(plank_info['position'])
            
            plank_entity = self.scene.add_entity(
                morph=plank_morph,
                material=gs.materials.Rigid(rho=plank_info['density'])
            )
            
            self.plank_entities[plank_id] = {
                'entity': plank_entity,
                'dimensions': plank_info['dimensions'],
                'density': plank_info['density'],
                'mass': plank_info['density'] * np.prod(plank_info['dimensions']),
                'initial_position': plank_info['position']
            }
        
        # Build the new scene
        self.scene.build()
        self.scene_built = True
        logger.info("✓ Scene rebuilt successfully with all planks")

    def _ensure_scene_built(self):
        """Ensure the scene is built before stepping."""
        if not hasattr(self, 'scene_built') or not self.scene_built:
            if self.scene is not None:
                self.scene.build()
                self.scene_built = True
                logger.info("✓ Genesis scene built")
    
    def reset_simulation(self):
        """Reset the simulation to start fresh."""
        if self.use_genesis:
            self.scene_built = False
            self.plank_entities = {}
            self.time = 0.0
            # Don't re-initialize Genesis, just create a new scene
            self._create_fresh_scene()
        else:
            self.plank_entities = {}
            self.time = 0.0
    
    def _create_fresh_scene(self):
        """Create a fresh Genesis scene without re-initializing Genesis."""
        try:
            # Create scene with corrected options for Genesis 0.2.1
            self.scene = gs.Scene(
                sim_options=gs.options.SimOptions(
                    dt=0.01,  # 10ms time step
                    substeps=4,
                    gravity=(0, -9.81, 0)
                ),
                viewer_options=gs.options.ViewerOptions(
                    camera_pos=(5.0, 5.0, 5.0),
                    camera_lookat=(0.0, 0.0, 0.0),
                ),
                vis_options=gs.options.VisOptions(
                    show_world_frame=True,
                ),
                show_viewer=self.show_viewer  # Use the instance setting
            )
            
            logger.info("✓ Fresh Genesis scene created")
            
            # Add water plane (for visualization and collision)
            water_plane_morph = gs.morphs.Plane()
            water_plane_morph.pos = (0, 0, 0)
            
            self.water_plane = self.scene.add_entity(
                morph=water_plane_morph,
                material=gs.materials.Rigid(
                    rho=1000.0,  # Water density
                    friction=0.1,
                    coup_restitution=0.0  # Avoid instability
                )
            )
            
            # Don't build the scene yet - wait for planks to be added
            self.scene_built = False
            
            logger.info("✓ Fresh Genesis scene prepared")
            
        except Exception as e:
            logger.error(f"Failed to create fresh scene: {e}")
            self.use_genesis = False
            self._initialize_numpy_fallback()
    
    def _add_plank_numpy(self, plank_id: str, position: np.ndarray,
                        dimensions: np.ndarray, density: float) -> bool:
        """Add plank using NumPy fallback."""
        mass = density * np.prod(dimensions)
        
        # Calculate moment of inertia for rectangular solid
        Ixx = mass / 12 * (dimensions[1]**2 + dimensions[2]**2)
        Iyy = mass / 12 * (dimensions[0]**2 + dimensions[2]**2)
        Izz = mass / 12 * (dimensions[0]**2 + dimensions[1]**2)
        
        self.plank_entities[plank_id] = {
            'position': position.copy(),
            'orientation': np.array([1, 0, 0, 0]),  # quaternion [w, x, y, z]
            'linear_velocity': np.zeros(3),
            'angular_velocity': np.zeros(3),
            'dimensions': dimensions.copy(),
            'density': density,
            'mass': mass,
            'inertia_tensor': np.diag([Ixx, Iyy, Izz])
        }
        logger.info(f"✓ Plank {plank_id} added to NumPy simulation")
        return True
    
    def step_simulation(self, plank_state: Dict, ocean_state: Dict, 
                       delta_t: float) -> Dict[str, Any]:
        """
        Advance simulation by one time step.
        
        Args:
            plank_state: Current plank state dictionary
            ocean_state: Current ocean state dictionary  
            delta_t: Time step in seconds
            
        Returns:
            Updated simulation state
        """
        if self.use_genesis:
            return self._step_genesis(plank_state, ocean_state, delta_t)
        else:
            return self._step_numpy(plank_state, ocean_state, delta_t)
    
    def _step_genesis(self, plank_state: Dict, ocean_state: Dict, 
                     delta_t: float) -> Dict[str, Any]:
        """Step simulation using Genesis."""
        try:
            # Ensure scene is built before stepping
            self._ensure_scene_built()
            
            # Apply external forces (buoyancy, drag, etc.) before stepping
            for plank_id, plank_data in self.plank_entities.items():
                entity = plank_data['entity']
                
                # Calculate buoyancy and drag forces
                forces = self._calculate_forces_genesis(plank_id, ocean_state)
                
                # Apply forces to Genesis entity (check if methods exist)
                try:
                    if hasattr(entity, 'add_force') and forces['total_force'] is not None:
                        entity.add_force(forces['total_force'])
                    if hasattr(entity, 'add_torque') and forces['total_torque'] is not None:
                        entity.add_torque(forces['total_torque'])
                except AttributeError as e:
                    logger.warning(f"Force application not supported: {e}")
            
            # Step the simulation
            self.scene.step()
            self.time += delta_t
            
            # Extract updated states
            result = {'planks': {}, 'time': self.time, 'engine': 'genesis'}
            for plank_id, plank_data in self.plank_entities.items():
                entity = plank_data['entity']
                try:
                    result['planks'][plank_id] = {
                        'position': np.array(entity.get_pos()).tolist() if hasattr(entity, 'get_pos') else [0, 0, 0],
                        'orientation': np.array(entity.get_quat()).tolist() if hasattr(entity, 'get_quat') else [1, 0, 0, 0],
                        'linear_velocity': np.array(entity.get_vel()).tolist() if hasattr(entity, 'get_vel') else [0, 0, 0],
                        'angular_velocity': np.array(entity.get_ang_vel()).tolist() if hasattr(entity, 'get_ang_vel') else [0, 0, 0]
                    }
                except AttributeError as e:
                    logger.warning(f"State access not supported: {e}")
                    result['planks'][plank_id] = {
                        'position': [0, 0, 0],
                        'orientation': [1, 0, 0, 0],
                        'linear_velocity': [0, 0, 0],
                        'angular_velocity': [0, 0, 0]
                    }
            
            return result
            
        except Exception as e:
            logger.error(f"Genesis simulation step failed: {e}")
            return {'planks': {}, 'time': self.time, 'error': str(e), 'engine': 'genesis'}
    
    def _step_numpy(self, plank_state: Dict, ocean_state: Dict,
                   delta_t: float) -> Dict[str, Any]:
        """Step simulation using NumPy fallback."""
        result = {'planks': {}, 'time': self.time + delta_t, 'engine': 'numpy'}
        
        for plank_id, plank_data in self.plank_entities.items():
            # Calculate forces
            forces = self._calculate_forces_numpy(plank_id, plank_data, ocean_state)
            
            # Euler integration
            acceleration = forces['total_force'] / plank_data['mass']
            angular_acceleration = np.linalg.solve(
                plank_data['inertia_tensor'], 
                forces['total_torque']
            )
            
            # Update velocities
            plank_data['linear_velocity'] += acceleration * delta_t
            plank_data['angular_velocity'] += angular_acceleration * delta_t
            
            # Update positions
            plank_data['position'] += plank_data['linear_velocity'] * delta_t
            
            # Update orientation (simplified quaternion integration)
            omega = plank_data['angular_velocity']
            if np.linalg.norm(omega) > 1e-10:
                angle = np.linalg.norm(omega) * delta_t
                axis = omega / np.linalg.norm(omega)
                dq = np.array([
                    np.cos(angle/2),
                    axis[0] * np.sin(angle/2),
                    axis[1] * np.sin(angle/2), 
                    axis[2] * np.sin(angle/2)
                ])
                plank_data['orientation'] = self._quaternion_multiply(
                    plank_data['orientation'], dq
                )
                plank_data['orientation'] /= np.linalg.norm(plank_data['orientation'])
            
            result['planks'][plank_id] = {
                'position': plank_data['position'].copy(),
                'orientation': plank_data['orientation'].copy(),
                'linear_velocity': plank_data['linear_velocity'].copy(),
                'angular_velocity': plank_data['angular_velocity'].copy()
            }
        
        self.time += delta_t
        result['time'] = self.time
        return result
    
    def _calculate_forces_genesis(self, plank_id: str, ocean_state: Dict) -> Dict:
        """Calculate forces for Genesis simulation."""
        # Simplified force calculation for Genesis
        # In a full implementation, this would calculate buoyancy, drag, etc.
        return {
            'total_force': np.array([0, 0, 0]),
            'total_torque': np.array([0, 0, 0])
        }
    
    def _calculate_forces_numpy(self, plank_id: str, plank_data: Dict, 
                               ocean_state: Dict) -> Dict:
        """Calculate forces for NumPy simulation."""
        # Gravity
        gravity_force = plank_data['mass'] * self.gravity
        
        # Simple buoyancy (assumes half-submerged for demo)
        submerged_fraction = 0.5  # Simplified
        volume = np.prod(plank_data['dimensions'])
        buoyancy_force = self.water_density * volume * submerged_fraction * (-self.gravity)
        
        # Simple drag (proportional to velocity)
        drag_coefficient = 0.1
        drag_force = -drag_coefficient * plank_data['linear_velocity']
        
        total_force = gravity_force + buoyancy_force + drag_force
        total_torque = np.array([0, 0, 0])  # Simplified: no torques
        
        return {
            'total_force': total_force,
            'total_torque': total_torque,
            'gravity': gravity_force,
            'buoyancy': buoyancy_force,
            'drag': drag_force
        }
    
    def _quaternion_multiply(self, q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
        """Multiply two quaternions."""
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2
        return np.array([
            w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2
        ])
    
    def get_plank_state(self, plank_id: str) -> Optional[Dict]:
        """Get current state of a plank."""
        if plank_id not in self.plank_entities:
            return None
            
        if self.use_genesis:
            entity = self.plank_entities[plank_id]['entity']
            try:
                return {
                    'position': np.array(entity.get_pos()) if hasattr(entity, 'get_pos') else [0, 0, 0],
                    'orientation': np.array(entity.get_quat()) if hasattr(entity, 'get_quat') else [1, 0, 0, 0],
                    'linear_velocity': np.array(entity.get_vel()) if hasattr(entity, 'get_vel') else [0, 0, 0],
                    'angular_velocity': np.array(entity.get_ang_vel()) if hasattr(entity, 'get_ang_vel') else [0, 0, 0]
                }
            except AttributeError:
                logger.warning(f"State access methods not available for plank {plank_id}")
                return {
                    'position': [0, 0, 0],
                    'orientation': [1, 0, 0, 0],
                    'linear_velocity': [0, 0, 0],
                    'angular_velocity': [0, 0, 0]
                }
        else:
            plank_data = self.plank_entities[plank_id]
            return {
                'position': plank_data['position'].copy(),
                'orientation': plank_data['orientation'].copy(), 
                'linear_velocity': plank_data['linear_velocity'].copy(),
                'angular_velocity': plank_data['angular_velocity'].copy()
            }
    
    def get_engine_info(self) -> Dict:
        """Get information about the physics engine."""
        if self.use_genesis:
            return {
                'engine': 'Genesis',
                'version': gs.__version__ if gs else 'unknown',
                'backend': 'metal' if self.gpu else 'cpu',
                'status': 'initialized',
                'planks_count': len(self.plank_entities)
            }
        else:
            return {
                'engine': 'NumPy',
                'status': 'fallback',
                'planks_count': len(self.plank_entities)
            }
    
    def get_ocean_properties(self) -> Dict:
        """Get ocean properties."""
        return {
            'water_density': getattr(self, 'water_density', 1025.0),
            'gravity': getattr(self, 'gravity', np.array([0, -9.81, 0])).tolist(),
            'time': self.time
        }
    
    def cleanup(self):
        """Clean up resources."""
        if self.use_genesis and self.scene is not None:
            # Genesis cleanup would go here
            pass
        self.plank_entities.clear()

# Factory function for easy instantiation
def create_genesis_adapter(use_genesis: bool = True, gpu: bool = False, show_viewer: bool = True) -> GenesisAdapter:
    """Create a Genesis adapter instance."""
    return GenesisAdapter(use_genesis=use_genesis, gpu=gpu, show_viewer=show_viewer)