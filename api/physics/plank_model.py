"""
Plank Model - Implementation of the Plank concept.

This module manages the state and behavior of floating planks in the simulation.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Callable, Any
from dataclasses import dataclass
import json


@dataclass
class PlankState:
    """Data class representing the complete state of a plank."""
    position: np.ndarray
    orientation: np.ndarray  # quaternion [w, x, y, z]
    linear_velocity: np.ndarray
    angular_velocity: np.ndarray
    mass: float
    dimensions: np.ndarray  # [length, width, thickness]
    density: float
    center_of_mass: np.ndarray
    moment_of_inertia: np.ndarray  # 3x3 matrix
    submerged_volume: float = 0.0
    wetted_surface_area: float = 0.0


class PlankModel:
    """Implementation of the Plank concept for state management."""
    
    def __init__(self):
        """Initialize the plank model."""
        self.planks: Dict[str, PlankState] = {}
        self._plank_counter = 0
    
    def create(self, position: np.ndarray, dimensions: np.ndarray, 
               density: float, plank_id: Optional[str] = None) -> str:
        """
        Create a new plank with specified properties.
        
        Args:
            position: Initial position [x, y, z]
            dimensions: Plank dimensions [length, width, thickness]
            density: Wood density in kg/m³ (typical: 500-800)
            plank_id: Optional unique identifier
            
        Returns:
            Plank identifier string
        """
        if plank_id is None:
            plank_id = f"plank_{self._plank_counter}"
            self._plank_counter += 1
        
        # Calculate derived properties
        volume = np.prod(dimensions)
        mass = density * volume
        
        # Center of mass (geometric center for uniform density)
        center_of_mass = np.array([0.0, 0.0, 0.0])
        
        # Moment of inertia tensor for rectangular solid about center
        Ixx = mass / 12 * (dimensions[1]**2 + dimensions[2]**2)
        Iyy = mass / 12 * (dimensions[0]**2 + dimensions[2]**2)
        Izz = mass / 12 * (dimensions[0]**2 + dimensions[1]**2)
        moment_of_inertia = np.diag([Ixx, Iyy, Izz])
        
        # Create plank state
        plank_state = PlankState(
            position=position.copy(),
            orientation=np.array([1.0, 0.0, 0.0, 0.0]),  # Identity quaternion
            linear_velocity=np.zeros(3),
            angular_velocity=np.zeros(3),
            mass=mass,
            dimensions=dimensions.copy(),
            density=density,
            center_of_mass=center_of_mass,
            moment_of_inertia=moment_of_inertia
        )
        
        self.planks[plank_id] = plank_state
        return plank_id
    
    def update_state(self, plank_id: str, position: np.ndarray, 
                    orientation: np.ndarray, linear_vel: np.ndarray,
                    angular_vel: np.ndarray) -> bool:
        """
        Update kinematic state of the plank.
        
        Args:
            plank_id: Plank identifier
            position: New position [x, y, z]
            orientation: New orientation quaternion [w, x, y, z]
            linear_vel: New linear velocity [vx, vy, vz]
            angular_vel: New angular velocity [wx, wy, wz]
            
        Returns:
            True if successful, False if plank not found
        """
        if plank_id not in self.planks:
            return False
        
        plank = self.planks[plank_id]
        plank.position = position.copy()
        plank.orientation = orientation.copy()
        plank.linear_velocity = linear_vel.copy()
        plank.angular_velocity = angular_vel.copy()
        
        return True
    
    def calculate_submerged_volume(self, plank_id: str, 
                                  water_surface_height: Callable[[np.ndarray], float],
                                  resolution: int = 10) -> Tuple[bool, float]:
        """
        Calculate the volume of plank below water surface.
        
        Args:
            plank_id: Plank identifier
            water_surface_height: Function that returns water height at position
            resolution: Number of subdivisions per dimension for volume calculation
            
        Returns:
            Tuple of (success, submerged_volume)
        """
        if plank_id not in self.planks:
            return False, 0.0
        
        plank = self.planks[plank_id]
        subvolume_centers = self.get_subvolume_centers(plank_id, resolution)
        
        if subvolume_centers is None:
            return False, 0.0
        
        subvolume_size = np.prod(plank.dimensions) / (resolution ** 3)
        submerged_volume = 0.0
        
        for center in subvolume_centers:
            water_height = water_surface_height(center[:2])  # x, y coordinates
            if center[2] < water_height:  # z < water surface
                submerged_volume += subvolume_size
        
        plank.submerged_volume = submerged_volume
        return True, submerged_volume
    
    def calculate_wetted_area(self, plank_id: str,
                             water_surface_height: Callable[[np.ndarray], float]) -> Tuple[bool, float]:
        """
        Calculate surface area of plank in contact with water.
        
        Args:
            plank_id: Plank identifier
            water_surface_height: Function that returns water height at position
            
        Returns:
            Tuple of (success, wetted_area)
        """
        if plank_id not in self.planks:
            return False, 0.0
        
        plank = self.planks[plank_id]
        
        # Simplified calculation: assume bottom face is wetted if partially submerged
        # Full implementation would consider intersection with water surface
        corners = self.get_corners(plank_id)
        if corners is None:
            return False, 0.0
        
        # Check if any corners are below water
        submerged_corners = 0
        for corner in corners:
            water_height = water_surface_height(corner[:2])
            if corner[2] < water_height:
                submerged_corners += 1
        
        if submerged_corners == 0:
            wetted_area = 0.0
        elif submerged_corners == 8:
            # Fully submerged - all faces wetted
            l, w, h = plank.dimensions
            wetted_area = 2 * (l*w + l*h + w*h)
        else:
            # Partially submerged - simplified calculation
            l, w = plank.dimensions[0], plank.dimensions[1]
            wetted_area = l * w  # Bottom face
        
        plank.wetted_surface_area = wetted_area
        return True, wetted_area
    
    def get_subvolume_centers(self, plank_id: str, resolution: int) -> Optional[np.ndarray]:
        """
        Get center positions of plank sub-volumes for force calculations.
        
        Args:
            plank_id: Plank identifier
            resolution: Number of subdivisions per dimension
            
        Returns:
            Array of sub-volume center positions in world coordinates
        """
        if plank_id not in self.planks:
            return None
        
        plank = self.planks[plank_id]
        
        # Create grid of sub-volume centers in local coordinates
        l, w, h = plank.dimensions
        x_coords = np.linspace(-l/2, l/2, resolution)
        y_coords = np.linspace(-w/2, w/2, resolution)
        z_coords = np.linspace(-h/2, h/2, resolution)
        
        centers = []
        for x in x_coords:
            for y in y_coords:
                for z in z_coords:
                    local_center = np.array([x, y, z])
                    
                    # Transform to world coordinates
                    world_center = self._transform_to_world(
                        local_center, plank.position, plank.orientation
                    )
                    centers.append(world_center)
        
        return np.array(centers)
    
    def get_corners(self, plank_id: str) -> Optional[np.ndarray]:
        """
        Get world positions of plank's 8 corners.
        
        Args:
            plank_id: Plank identifier
            
        Returns:
            Array of corner positions in world coordinates
        """
        if plank_id not in self.planks:
            return None
        
        plank = self.planks[plank_id]
        l, w, h = plank.dimensions
        
        # Local corner positions
        local_corners = np.array([
            [-l/2, -w/2, -h/2], [l/2, -w/2, -h/2],
            [-l/2,  w/2, -h/2], [l/2,  w/2, -h/2],
            [-l/2, -w/2,  h/2], [l/2, -w/2,  h/2],
            [-l/2,  w/2,  h/2], [l/2,  w/2,  h/2]
        ])
        
        # Transform to world coordinates
        world_corners = []
        for corner in local_corners:
            world_corner = self._transform_to_world(
                corner, plank.position, plank.orientation
            )
            world_corners.append(world_corner)
        
        return np.array(world_corners)
    
    def apply_force(self, plank_id: str, force: np.ndarray, 
                   point: np.ndarray) -> bool:
        """
        Apply force at specified point on plank.
        
        Note: This method records the force application but doesn't
        integrate it. Integration is handled by the physics engine.
        
        Args:
            plank_id: Plank identifier
            force: Force vector [fx, fy, fz]
            point: Point of application in world coordinates
            
        Returns:
            True if successful, False if plank not found
        """
        if plank_id not in self.planks:
            return False
        
        plank = self.planks[plank_id]
        
        # Calculate torque about center of mass
        r = point - plank.position
        torque = np.cross(r, force)
        
        # Store for use by physics engine
        if not hasattr(plank, 'applied_forces'):
            plank.applied_forces = []
        plank.applied_forces.append({
            'force': force,
            'point': point,
            'torque': torque
        })
        
        return True
    
    def get_plank_state(self, plank_id: str) -> Optional[PlankState]:
        """Get current state of a plank."""
        return self.planks.get(plank_id)
    
    def get_all_planks(self) -> Dict[str, PlankState]:
        """Get states of all planks."""
        return self.planks.copy()
    
    def remove_plank(self, plank_id: str) -> bool:
        """Remove a plank from the simulation."""
        if plank_id in self.planks:
            del self.planks[plank_id]
            return True
        return False
    
    def _transform_to_world(self, local_point: np.ndarray, 
                           position: np.ndarray, orientation: np.ndarray) -> np.ndarray:
        """
        Transform point from local to world coordinates.
        
        Args:
            local_point: Point in local coordinates
            position: World position of object
            orientation: Orientation quaternion [w, x, y, z]
            
        Returns:
            Point in world coordinates
        """
        # Rotate point by quaternion
        rotated_point = self._rotate_by_quaternion(local_point, orientation)
        
        # Translate by position
        world_point = rotated_point + position
        
        return world_point
    
    def _rotate_by_quaternion(self, point: np.ndarray, quat: np.ndarray) -> np.ndarray:
        """
        Rotate a point by a quaternion.
        
        Args:
            point: 3D point to rotate
            quat: Quaternion [w, x, y, z]
            
        Returns:
            Rotated point
        """
        w, x, y, z = quat
        
        # Quaternion rotation matrix
        R = np.array([
            [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
            [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
            [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]
        ])
        
        return R @ point
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize plank model to dictionary."""
        result = {}
        for plank_id, plank in self.planks.items():
            result[plank_id] = {
                'position': plank.position.tolist(),
                'orientation': plank.orientation.tolist(),
                'linear_velocity': plank.linear_velocity.tolist(),
                'angular_velocity': plank.angular_velocity.tolist(),
                'mass': plank.mass,
                'dimensions': plank.dimensions.tolist(),
                'density': plank.density,
                'center_of_mass': plank.center_of_mass.tolist(),
                'moment_of_inertia': plank.moment_of_inertia.tolist(),
                'submerged_volume': plank.submerged_volume,
                'wetted_surface_area': plank.wetted_surface_area
            }
        return result
    
    def from_dict(self, data: Dict[str, Any]):
        """Load plank model from dictionary."""
        self.planks.clear()
        for plank_id, plank_data in data.items():
            plank_state = PlankState(
                position=np.array(plank_data['position']),
                orientation=np.array(plank_data['orientation']),
                linear_velocity=np.array(plank_data['linear_velocity']),
                angular_velocity=np.array(plank_data['angular_velocity']),
                mass=plank_data['mass'],
                dimensions=np.array(plank_data['dimensions']),
                density=plank_data['density'],
                center_of_mass=np.array(plank_data['center_of_mass']),
                moment_of_inertia=np.array(plank_data['moment_of_inertia']),
                submerged_volume=plank_data['submerged_volume'],
                wetted_surface_area=plank_data['wetted_surface_area']
            )
            self.planks[plank_id] = plank_state
