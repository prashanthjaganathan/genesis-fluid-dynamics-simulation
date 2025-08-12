"""
Reference Data - Generates and loads ground truth data for simulation validation.

This module provides analytical solutions and reference datasets for benchmarking
the plank-ocean simulation accuracy.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Callable
import math


class ReferenceDataGenerator:
    """Generator for analytical and reference solutions."""
    
    def __init__(self):
        """Initialize the reference data generator."""
        self.g = 9.81  # gravity
        self.water_density = 1025.0  # kg/m³
    
    def floating_equilibrium_position(self, plank_density: float, 
                                    plank_dimensions: np.ndarray) -> Dict[str, float]:
        """
        Calculate equilibrium position for a floating plank in still water.
        
        Based on Archimedes' principle for a floating rectangular object.
        
        Args:
            plank_density: Density of the plank (kg/m³)
            plank_dimensions: [length, width, thickness] in meters
            
        Returns:
            Dictionary with equilibrium data
        """
        length, width, thickness = plank_dimensions
        plank_volume = length * width * thickness
        plank_mass = plank_density * plank_volume
        
        # For floating equilibrium: buoyant force = weight
        # ρ_water * g * V_submerged = ρ_plank * g * V_total
        # V_submerged / V_total = ρ_plank / ρ_water
        
        submerged_fraction = plank_density / self.water_density
        
        # If density > water density, object sinks
        if submerged_fraction >= 1.0:
            submerged_fraction = 1.0
            equilibrium_height = -thickness / 2  # Fully submerged at bottom
        else:
            # Height of center of mass above water surface
            submerged_thickness = thickness * submerged_fraction
            equilibrium_height = thickness / 2 - submerged_thickness
        
        return {
            'equilibrium_height': equilibrium_height,
            'submerged_fraction': submerged_fraction,
            'submerged_volume': plank_volume * submerged_fraction,
            'buoyant_force': self.water_density * self.g * plank_volume * submerged_fraction,
            'weight': plank_mass * self.g,
            'is_floating': submerged_fraction < 1.0
        }
    
    def simple_harmonic_motion(self, plank_density: float, plank_dimensions: np.ndarray,
                              displacement: float, time_points: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Calculate motion for small vertical oscillations about equilibrium.
        
        For small displacements, the restoring force is approximately linear,
        leading to simple harmonic motion.
        
        Args:
            plank_density: Density of the plank (kg/m³)
            plank_dimensions: [length, width, thickness] in meters
            displacement: Initial displacement from equilibrium (m)
            time_points: Array of time points to evaluate (s)
            
        Returns:
            Dictionary with position, velocity, acceleration arrays
        """
        length, width, thickness = plank_dimensions
        cross_sectional_area = length * width
        plank_mass = plank_density * np.prod(plank_dimensions)
        
        # For small vertical displacement δy, the additional buoyant force is:
        # F_restoring = -ρ_water * g * A * δy
        # This gives spring constant k = ρ_water * g * A
        
        k = self.water_density * self.g * cross_sectional_area
        omega = np.sqrt(k / plank_mass)  # Natural frequency
        period = 2 * np.pi / omega
        
        # Simple harmonic motion: y(t) = A * cos(ωt + φ)
        # With initial conditions: y(0) = displacement, v(0) = 0
        position = displacement * np.cos(omega * time_points)
        velocity = -displacement * omega * np.sin(omega * time_points)
        acceleration = -displacement * omega**2 * np.cos(omega * time_points)
        
        return {
            'time': time_points,
            'position': position,
            'velocity': velocity,
            'acceleration': acceleration,
            'natural_frequency': omega,
            'period': period,
            'spring_constant': k
        }
    
    def damped_oscillation(self, plank_density: float, plank_dimensions: np.ndarray,
                          displacement: float, damping_coefficient: float,
                          time_points: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Calculate damped oscillation motion including viscous effects.
        
        Args:
            plank_density: Density of the plank (kg/m³)
            plank_dimensions: [length, width, thickness] in meters
            displacement: Initial displacement from equilibrium (m)
            damping_coefficient: Damping coefficient (kg/s)
            time_points: Array of time points to evaluate (s)
            
        Returns:
            Dictionary with damped motion data
        """
        length, width, thickness = plank_dimensions
        cross_sectional_area = length * width
        plank_mass = plank_density * np.prod(plank_dimensions)
        
        # Spring constant from buoyancy
        k = self.water_density * self.g * cross_sectional_area
        omega_0 = np.sqrt(k / plank_mass)  # Natural frequency
        
        # Damping ratio
        zeta = damping_coefficient / (2 * np.sqrt(k * plank_mass))
        
        if zeta < 1.0:  # Underdamped
            omega_d = omega_0 * np.sqrt(1 - zeta**2)  # Damped frequency
            
            position = (displacement * np.exp(-zeta * omega_0 * time_points) * 
                       np.cos(omega_d * time_points))
            
            velocity = (-displacement * np.exp(-zeta * omega_0 * time_points) * 
                       (zeta * omega_0 * np.cos(omega_d * time_points) + 
                        omega_d * np.sin(omega_d * time_points)))
            
            motion_type = 'underdamped'
            
        elif zeta == 1.0:  # Critically damped
            position = displacement * (1 + omega_0 * time_points) * np.exp(-omega_0 * time_points)
            velocity = -displacement * omega_0**2 * time_points * np.exp(-omega_0 * time_points)
            motion_type = 'critically_damped'
            
        else:  # Overdamped
            r1 = -omega_0 * (zeta + np.sqrt(zeta**2 - 1))
            r2 = -omega_0 * (zeta - np.sqrt(zeta**2 - 1))
            
            C1 = displacement * r2 / (r2 - r1)
            C2 = -displacement * r1 / (r2 - r1)
            
            position = C1 * np.exp(r1 * time_points) + C2 * np.exp(r2 * time_points)
            velocity = C1 * r1 * np.exp(r1 * time_points) + C2 * r2 * np.exp(r2 * time_points)
            motion_type = 'overdamped'
        
        acceleration = np.gradient(velocity, time_points)
        
        return {
            'time': time_points,
            'position': position,
            'velocity': velocity,
            'acceleration': acceleration,
            'natural_frequency': omega_0,
            'damped_frequency': omega_d if zeta < 1.0 else None,
            'damping_ratio': zeta,
            'motion_type': motion_type
        }
    
    def wave_response_rao(self, plank_density: float, plank_dimensions: np.ndarray,
                         wave_frequencies: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Calculate Response Amplitude Operator (RAO) for plank in waves.
        
        The RAO describes how the plank responds to regular waves of different frequencies.
        
        Args:
            plank_density: Density of the plank (kg/m³)
            plank_dimensions: [length, width, thickness] in meters
            wave_frequencies: Array of wave frequencies to analyze (rad/s)
            
        Returns:
            Dictionary with RAO data
        """
        length, width, thickness = plank_dimensions
        cross_sectional_area = length * width
        plank_mass = plank_density * np.prod(plank_dimensions)
        
        # Spring constant from buoyancy
        k = self.water_density * self.g * cross_sectional_area
        omega_0 = np.sqrt(k / plank_mass)
        
        # Added mass (simplified for rectangular object)
        added_mass = 0.5 * self.water_density * cross_sectional_area * thickness
        
        # Total effective mass
        total_mass = plank_mass + added_mass
        
        # Damping (simplified viscous damping)
        damping = 2 * np.sqrt(k * total_mass) * 0.1  # 10% critical damping
        
        # RAO calculation
        rao_amplitude = np.zeros_like(wave_frequencies)
        rao_phase = np.zeros_like(wave_frequencies)
        
        for i, omega in enumerate(wave_frequencies):
            # Complex response function
            H = k / (k - total_mass * omega**2 + 1j * damping * omega)
            
            rao_amplitude[i] = abs(H)
            rao_phase[i] = np.angle(H)
        
        return {
            'frequencies': wave_frequencies,
            'rao_amplitude': rao_amplitude,
            'rao_phase': rao_phase,
            'natural_frequency': omega_0,
            'added_mass': added_mass,
            'damping_coefficient': damping
        }
    
    def regular_wave_response(self, plank_density: float, plank_dimensions: np.ndarray,
                             wave_amplitude: float, wave_frequency: float,
                             time_points: np.ndarray, phase: float = 0.0) -> Dict[str, np.ndarray]:
        """
        Calculate plank response to regular sinusoidal waves.
        
        Args:
            plank_density: Density of the plank (kg/m³)
            plank_dimensions: [length, width, thickness] in meters
            wave_amplitude: Wave amplitude (m)
            wave_frequency: Wave frequency (rad/s)
            time_points: Array of time points (s)
            phase: Phase shift (rad)
            
        Returns:
            Dictionary with wave response data
        """
        # Get RAO at this frequency
        rao_data = self.wave_response_rao(plank_density, plank_dimensions, 
                                        np.array([wave_frequency]))
        
        rao_amp = rao_data['rao_amplitude'][0]
        rao_phase = rao_data['rao_phase'][0]
        
        # Wave elevation
        wave_elevation = wave_amplitude * np.sin(wave_frequency * time_points + phase)
        
        # Plank response
        plank_amplitude = wave_amplitude * rao_amp
        plank_response = plank_amplitude * np.sin(wave_frequency * time_points + 
                                                phase + rao_phase)
        
        # Velocities and accelerations
        plank_velocity = (plank_amplitude * wave_frequency * 
                         np.cos(wave_frequency * time_points + phase + rao_phase))
        
        plank_acceleration = (-plank_amplitude * wave_frequency**2 * 
                            np.sin(wave_frequency * time_points + phase + rao_phase))
        
        return {
            'time': time_points,
            'wave_elevation': wave_elevation,
            'plank_position': plank_response,
            'plank_velocity': plank_velocity,
            'plank_acceleration': plank_acceleration,
            'response_amplitude': plank_amplitude,
            'rao_amplitude': rao_amp,
            'rao_phase': rao_phase
        }
    
    def taylor_series_expansion(self, equilibrium_state: Dict[str, float],
                               displacement: float, order: int = 3) -> Dict[str, Any]:
        """
        Generate Taylor series expansion of forces around equilibrium.
        
        Useful for verifying linearization assumptions in the simulation.
        
        Args:
            equilibrium_state: Equilibrium state from floating_equilibrium_position
            displacement: Small displacement for expansion
            order: Order of Taylor expansion
            
        Returns:
            Dictionary with Taylor series coefficients
        """
        # This is a simplified example - full implementation would derive
        # higher-order terms from the nonlinear force equations
        
        submerged_fraction = equilibrium_state['submerged_fraction']
        
        # Linear coefficient (restoring force)
        k1 = self.water_density * self.g  # Force per unit volume displaced
        
        # Quadratic coefficient (nonlinear effects)
        k2 = 0.0  # For small displacements, quadratic term is often negligible
        
        # Cubic coefficient (higher-order nonlinearity)
        k3 = 0.0  # Similarly, cubic terms are small for small displacements
        
        return {
            'linear_coefficient': k1,
            'quadratic_coefficient': k2,
            'cubic_coefficient': k3,
            'equilibrium_force': equilibrium_state['buoyant_force'] - equilibrium_state['weight'],
            'displacement_range': [-displacement, displacement],
            'expansion_order': order
        }


class ExperimentalDataLoader:
    """Loader for experimental and literature data."""
    
    def __init__(self):
        """Initialize the experimental data loader."""
        pass
    
    def load_model_test_data(self, test_name: str) -> Optional[Dict[str, Any]]:
        """
        Load model test data from literature or experiments.
        
        Args:
            test_name: Name of the test case
            
        Returns:
            Dictionary with experimental data or None if not found
        """
        # Placeholder for loading experimental data
        # In a real implementation, this would load from files or databases
        
        test_cases = {
            'floating_box_calm_water': {
                'description': 'Rectangular box floating in calm water',
                'conditions': {
                    'plank_dimensions': [0.2, 0.1, 0.05],  # m
                    'plank_density': 500,  # kg/m³
                    'water_density': 1000,  # kg/m³
                    'temperature': 20  # °C
                },
                'measurements': {
                    'equilibrium_height': 0.025,  # m above water
                    'natural_period': 0.85,  # s
                    'damping_ratio': 0.12
                },
                'source': 'Laboratory measurement'
            },
            
            'wave_tank_regular_waves': {
                'description': 'Model test in regular waves',
                'conditions': {
                    'plank_dimensions': [0.5, 0.15, 0.08],  # m
                    'plank_density': 600,  # kg/m³
                    'wave_amplitude': 0.05,  # m
                    'wave_period': 1.5,  # s
                },
                'measurements': {
                    'rao_heave': [0.8, 1.2, 1.5, 1.1, 0.7],  # Response amplitudes
                    'wave_frequencies': [0.5, 1.0, 1.5, 2.0, 2.5],  # rad/s
                    'phase_lag': [0.1, 0.3, 1.2, 2.0, 2.8]  # rad
                },
                'source': 'Wave tank facility'
            }
        }
        
        return test_cases.get(test_name)
    
    def get_available_test_cases(self) -> List[str]:
        """Get list of available test cases."""
        return [
            'floating_box_calm_water',
            'wave_tank_regular_waves'
        ]


def generate_benchmark_suite(plank_density: float = 600.0,
                           plank_dimensions: np.ndarray = np.array([2.0, 0.3, 0.1])) -> Dict[str, Any]:
    """
    Generate a complete benchmark suite for a given plank configuration.
    
    Args:
        plank_density: Density of the plank (kg/m³)
        plank_dimensions: [length, width, thickness] in meters
        
    Returns:
        Dictionary containing all benchmark data
    """
    generator = ReferenceDataGenerator()
    
    # Time array for dynamic analyses
    time_points = np.linspace(0, 10, 1000)  # 10 seconds, 1000 points
    
    # Frequency array for RAO analysis
    frequencies = np.linspace(0.1, 3.0, 100)  # 0.1 to 3.0 rad/s
    
    benchmark_suite = {
        'configuration': {
            'plank_density': plank_density,
            'plank_dimensions': plank_dimensions.tolist(),
            'water_density': generator.water_density,
            'gravity': generator.g
        },
        
        'static_equilibrium': generator.floating_equilibrium_position(
            plank_density, plank_dimensions),
        
        'free_oscillation': generator.simple_harmonic_motion(
            plank_density, plank_dimensions, 0.05, time_points),
        
        'damped_oscillation': generator.damped_oscillation(
            plank_density, plank_dimensions, 0.05, 10.0, time_points),
        
        'rao_analysis': generator.wave_response_rao(
            plank_density, plank_dimensions, frequencies),
        
        'regular_wave_1m_period': generator.regular_wave_response(
            plank_density, plank_dimensions, 0.1, 2*np.pi/1.0, time_points),
        
        'regular_wave_2m_period': generator.regular_wave_response(
            plank_density, plank_dimensions, 0.1, 2*np.pi/2.0, time_points),
        
        'taylor_expansion': generator.taylor_series_expansion(
            generator.floating_equilibrium_position(plank_density, plank_dimensions),
            0.05, order=3)
    }
    
    return benchmark_suite
