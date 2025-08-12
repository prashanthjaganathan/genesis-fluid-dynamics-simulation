"""
Force Calculator - Implementation of Forces concept.

This module calculates all physical forces acting on floating objects in the marine environment.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import math

from .plank_model import PlankState
from .ocean_model import OceanState, WaveSystemState


class ForceCalculator:
    """Implementation of Forces concept for calculating physical forces."""
    
    def __init__(self):
        """Initialize the force calculator."""
        self.gravity_acceleration = 9.81  # m/s²
        self.air_density = 1.225  # kg/m³
        
        # Drag coefficients for different scenarios
        self.drag_coefficients = {
            'submerged_box': 2.0,  # Fully submerged rectangular object
            'surface_object': 1.5,  # Object at surface
            'streamlined': 0.3,     # Streamlined object
        }
    
    def calculate_buoyancy(self, plank: PlankState, ocean: OceanState,
                          submerged_volume: float) -> np.ndarray:
        """
        Calculate buoyant force using Archimedes' principle.
        
        Args:
            plank: Plank state
            ocean: Ocean state
            submerged_volume: Volume of plank below water surface
            
        Returns:
            Buoyant force vector [fx, fy, fz]
        """
        if submerged_volume <= 0:
            return np.zeros(3)
        
        # Buoyant force = weight of displaced water
        force_magnitude = ocean.water_density * self.gravity_acceleration * submerged_volume
        
        # Force acts upward through center of buoyancy
        buoyant_force = np.array([0.0, force_magnitude, 0.0])
        
        return buoyant_force
    
    def calculate_gravity(self, plank: PlankState) -> np.ndarray:
        """
        Calculate gravitational force.
        
        Args:
            plank: Plank state
            
        Returns:
            Gravitational force vector [fx, fy, fz]
        """
        force_magnitude = plank.mass * self.gravity_acceleration
        gravity_force = np.array([0.0, -force_magnitude, 0.0])
        
        return gravity_force
    
    def calculate_drag(self, plank: PlankState, ocean: OceanState,
                      water_velocity: np.ndarray, wetted_area: float,
                      submerged_volume: float) -> np.ndarray:
        """
        Calculate drag force opposing relative motion.
        
        Args:
            plank: Plank state
            ocean: Ocean state
            water_velocity: Water velocity at plank position
            wetted_area: Wetted surface area
            submerged_volume: Submerged volume
            
        Returns:
            Drag force vector [fx, fy, fz]
        """
        if wetted_area <= 0:
            return np.zeros(3)
        
        # Relative velocity of plank with respect to water
        relative_velocity = plank.linear_velocity - water_velocity
        relative_speed = np.linalg.norm(relative_velocity)
        
        if relative_speed < 1e-6:
            return np.zeros(3)
        
        # Choose drag coefficient based on submersion
        total_volume = np.prod(plank.dimensions)
        submersion_ratio = submerged_volume / total_volume
        
        if submersion_ratio > 0.9:
            cd = self.drag_coefficients['submerged_box']
        elif submersion_ratio > 0.1:
            cd = self.drag_coefficients['surface_object']
        else:
            cd = self.drag_coefficients['streamlined']
        
        # Drag force: F_d = 0.5 * ρ * v² * C_d * A
        drag_magnitude = (0.5 * ocean.water_density * relative_speed**2 * 
                         cd * wetted_area)
        
        # Drag opposes motion
        drag_direction = -relative_velocity / relative_speed
        drag_force = drag_magnitude * drag_direction
        
        return drag_force
    
    def calculate_wave_forces(self, plank: PlankState, waves: WaveSystemState,
                             ocean: OceanState, time: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate forces and torques due to wave-induced water motion.
        
        Uses Morison equation for wave forces on floating objects.
        
        Args:
            plank: Plank state
            waves: Wave system state
            ocean: Ocean state
            time: Current time
            
        Returns:
            Tuple of (force_vector, torque_vector)
        """
        if not waves.wave_components:
            return np.zeros(3), np.zeros(3)
        
        # Calculate forces at multiple points on the plank
        force_points = self._get_force_calculation_points(plank)
        total_force = np.zeros(3)
        total_torque = np.zeros(3)
        
        for point in force_points:
            # Get water kinematics at this point
            water_velocity = self._get_water_velocity_at_point(waves, point, time)
            water_acceleration = self._get_water_acceleration_at_point(waves, point, time)
            
            # Check if point is submerged
            water_height = self._get_water_height_at_point(waves, point[:2], time)
            if point[2] > water_height:
                continue  # Point is above water
            
            # Morison equation: F = F_drag + F_inertia
            # F_drag = 0.5 * ρ * C_d * A * |v_rel| * v_rel
            # F_inertia = ρ * V * C_m * a_water
            
            relative_velocity = plank.linear_velocity - water_velocity
            rel_speed = np.linalg.norm(relative_velocity)
            
            # Drag component
            if rel_speed > 1e-6:
                drag_force_local = (0.5 * ocean.water_density * 
                                  self.drag_coefficients['submerged_box'] *
                                  rel_speed * relative_velocity)
            else:
                drag_force_local = np.zeros(3)
            
            # Inertia component (added mass effect)
            added_mass_coefficient = 1.0  # Simplified
            point_volume = np.prod(plank.dimensions) / len(force_points)
            inertia_force_local = (ocean.water_density * point_volume * 
                                 added_mass_coefficient * water_acceleration)
            
            point_force = drag_force_local + inertia_force_local
            total_force += point_force
            
            # Calculate torque about center of mass
            r = point - plank.position
            total_torque += np.cross(r, point_force)
        
        return total_force, total_torque
    
    def calculate_pressure_forces(self, plank: PlankState, ocean: OceanState,
                                 subvolume_centers: np.ndarray,
                                 water_heights: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate hydrostatic pressure forces on submerged parts.
        
        Args:
            plank: Plank state
            ocean: Ocean state
            subvolume_centers: Centers of plank sub-volumes
            water_heights: Water surface heights at sub-volume positions
            
        Returns:
            Tuple of (force_vector, torque_vector)
        """
        total_force = np.zeros(3)
        total_torque = np.zeros(3)
        
        subvolume_size = np.prod(plank.dimensions) / len(subvolume_centers)
        
        for i, center in enumerate(subvolume_centers):
            water_height = water_heights[i]
            
            # Check if sub-volume is submerged
            if center[2] >= water_height:
                continue
            
            # Depth below surface
            depth = water_height - center[2]
            
            # Hydrostatic pressure: P = ρ * g * h
            pressure = ocean.water_density * self.gravity_acceleration * depth
            
            # Force on sub-volume (pressure acts normal to surfaces)
            # Simplified: assume force acts upward
            pressure_force = np.array([0.0, pressure * subvolume_size, 0.0])
            
            total_force += pressure_force
            
            # Torque about center of mass
            r = center - plank.position
            total_torque += np.cross(r, pressure_force)
        
        return total_force, total_torque
    
    def calculate_total_forces(self, plank: PlankState, ocean: OceanState,
                              waves: WaveSystemState, time: float,
                              subvolume_centers: np.ndarray,
                              water_heights: np.ndarray,
                              submerged_volume: float,
                              wetted_area: float) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        """
        Calculate all forces and torques acting on plank.
        
        Args:
            plank: Plank state
            ocean: Ocean state
            waves: Wave system state
            time: Current time
            subvolume_centers: Centers of plank sub-volumes
            water_heights: Water heights at sub-volume positions
            submerged_volume: Total submerged volume
            wetted_area: Wetted surface area
            
        Returns:
            Tuple of (total_force, total_torque, force_breakdown)
        """
        # Calculate individual force components
        gravity_force = self.calculate_gravity(plank)
        buoyancy_force = self.calculate_buoyancy(plank, ocean, submerged_volume)
        
        # Get water velocity at plank position
        plank_pos_2d = plank.position[:2]
        water_velocity = np.zeros(3)
        if waves.wave_components:
            water_velocity = self._get_water_velocity_at_point(waves, plank.position, time)
        water_velocity += ocean.current_velocity
        
        drag_force = self.calculate_drag(plank, ocean, water_velocity, 
                                       wetted_area, submerged_volume)
        
        wave_force, wave_torque = self.calculate_wave_forces(plank, waves, ocean, time)
        
        pressure_force, pressure_torque = self.calculate_pressure_forces(
            plank, ocean, subvolume_centers, water_heights)
        
        # Sum all forces and torques
        total_force = (gravity_force + buoyancy_force + drag_force + 
                      wave_force + pressure_force)
        total_torque = wave_torque + pressure_torque
        
        # Force breakdown for analysis
        force_breakdown = {
            'gravity': gravity_force,
            'buoyancy': buoyancy_force,
            'drag': drag_force,
            'wave': wave_force,
            'pressure': pressure_force,
            'total': total_force
        }
        
        return total_force, total_torque, force_breakdown
    
    def apply_forces(self, plank: PlankState, force: np.ndarray,
                    torque: np.ndarray, delta_t: float) -> PlankState:
        """
        Integrate forces and torques to update plank state.
        
        Uses simple Euler integration.
        
        Args:
            plank: Current plank state
            force: Total force vector
            torque: Total torque vector
            delta_t: Time step
            
        Returns:
            Updated plank state
        """
        # Linear motion: F = ma, v = v0 + at, x = x0 + vt
        acceleration = force / plank.mass
        plank.linear_velocity += acceleration * delta_t
        plank.position += plank.linear_velocity * delta_t
        
        # Angular motion: τ = Iα, ω = ω0 + αt
        try:
            angular_acceleration = np.linalg.solve(plank.moment_of_inertia, torque)
            plank.angular_velocity += angular_acceleration * delta_t
            
            # Update orientation (simplified quaternion integration)
            omega = plank.angular_velocity
            omega_magnitude = np.linalg.norm(omega)
            
            if omega_magnitude > 1e-10:
                # Quaternion update for rotation
                angle = omega_magnitude * delta_t
                axis = omega / omega_magnitude
                
                # Convert to quaternion rotation
                dq = np.array([
                    np.cos(angle/2),
                    axis[0] * np.sin(angle/2),
                    axis[1] * np.sin(angle/2),
                    axis[2] * np.sin(angle/2)
                ])
                
                # Multiply quaternions: q_new = q_old * dq
                plank.orientation = self._quaternion_multiply(plank.orientation, dq)
                plank.orientation /= np.linalg.norm(plank.orientation)
                
        except np.linalg.LinAlgError:
            # If inertia tensor is singular, skip angular update
            pass
        
        return plank
    
    def _get_force_calculation_points(self, plank: PlankState, 
                                    num_points: int = 8) -> np.ndarray:
        """Get points on plank for distributed force calculations."""
        # Use plank corners for simplicity
        l, w, h = plank.dimensions
        local_points = np.array([
            [-l/2, -w/2, -h/2], [l/2, -w/2, -h/2],
            [-l/2,  w/2, -h/2], [l/2,  w/2, -h/2],
            [-l/2, -w/2,  h/2], [l/2, -w/2,  h/2],
            [-l/2,  w/2,  h/2], [l/2,  w/2,  h/2]
        ])
        
        # Transform to world coordinates
        world_points = []
        for point in local_points:
            world_point = self._transform_to_world(point, plank.position, plank.orientation)
            world_points.append(world_point)
        
        return np.array(world_points)
    
    def _get_water_velocity_at_point(self, waves: WaveSystemState,
                                   point: np.ndarray, time: float) -> np.ndarray:
        """Get water velocity at a specific point due to waves."""
        velocity = np.zeros(3)
        x, y, z = point[0], point[1], point[2]
        
        for wave in waves.wave_components:
            k = wave.wave_number
            
            # Phase
            k_dot_r = k * (wave.direction[0] * x + wave.direction[1] * y)
            phase = k_dot_r - 2 * np.pi * wave.frequency * time + wave.phase
            
            # Depth attenuation
            depth_factor = np.exp(k * z) if z < 0 else 1.0
            
            # Velocity components
            omega = 2 * np.pi * wave.frequency
            u_amp = omega * wave.amplitude * depth_factor
            
            velocity[0] += u_amp * wave.direction[0] * np.cos(phase)
            velocity[1] += u_amp * wave.direction[1] * np.cos(phase)
            velocity[2] += u_amp * np.sin(phase)
        
        return velocity
    
    def _get_water_acceleration_at_point(self, waves: WaveSystemState,
                                       point: np.ndarray, time: float) -> np.ndarray:
        """Get water acceleration at a specific point due to waves."""
        acceleration = np.zeros(3)
        x, y, z = point[0], point[1], point[2]
        
        for wave in waves.wave_components:
            k = wave.wave_number
            
            # Phase
            k_dot_r = k * (wave.direction[0] * x + wave.direction[1] * y)
            phase = k_dot_r - 2 * np.pi * wave.frequency * time + wave.phase
            
            # Depth attenuation
            depth_factor = np.exp(k * z) if z < 0 else 1.0
            
            # Acceleration components
            omega = 2 * np.pi * wave.frequency
            a_amp = omega**2 * wave.amplitude * depth_factor
            
            acceleration[0] += a_amp * wave.direction[0] * np.sin(phase)
            acceleration[1] += a_amp * wave.direction[1] * np.sin(phase)
            acceleration[2] -= a_amp * np.cos(phase)
        
        return acceleration
    
    def _get_water_height_at_point(self, waves: WaveSystemState,
                                  point_2d: np.ndarray, time: float) -> float:
        """Get water surface height at a 2D point."""
        height = 0.0
        x, y = point_2d[0], point_2d[1]
        
        for wave in waves.wave_components:
            k_dot_r = wave.wave_number * (wave.direction[0] * x + wave.direction[1] * y)
            phase = k_dot_r - 2 * np.pi * wave.frequency * time + wave.phase
            height += wave.amplitude * np.cos(phase)
        
        return height
    
    def _transform_to_world(self, local_point: np.ndarray,
                           position: np.ndarray, orientation: np.ndarray) -> np.ndarray:
        """Transform point from local to world coordinates."""
        rotated_point = self._rotate_by_quaternion(local_point, orientation)
        return rotated_point + position
    
    def _rotate_by_quaternion(self, point: np.ndarray, quat: np.ndarray) -> np.ndarray:
        """Rotate a point by a quaternion."""
        w, x, y, z = quat
        
        # Quaternion rotation matrix
        R = np.array([
            [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
            [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
            [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]
        ])
        
        return R @ point
    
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
