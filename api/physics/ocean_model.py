"""
Ocean Model - Implementation of Ocean and Waves concepts.

This module manages ocean properties and wave dynamics for the simulation.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import json
import math


@dataclass
class WaveComponent:
    """Individual wave component with physical properties."""
    amplitude: float
    wavelength: float
    frequency: float
    direction: np.ndarray  # 2D unit vector [x, y]
    phase: float
    wave_number: float = 0.0
    
    def __post_init__(self):
        """Calculate derived properties."""
        self.wave_number = 2 * np.pi / self.wavelength


@dataclass
class OceanState:
    """Complete state of the ocean environment."""
    water_density: float
    water_temperature: float
    salinity: float
    current_velocity: np.ndarray
    viscosity: float
    surface_tension: float


@dataclass
class WaveSystemState:
    """Complete state of the wave system."""
    wave_components: List[WaveComponent]
    sea_state: str
    significant_wave_height: float
    peak_period: float
    time: float


class OceanModel:
    """Implementation of Ocean concept for marine environment properties."""
    
    def __init__(self):
        """Initialize the ocean model."""
        self.ocean_state: Optional[OceanState] = None
    
    def create(self, density: float = 1025.0, temperature: float = 15.0, 
               salinity: float = 35.0) -> bool:
        """
        Create ocean with specified physical properties.
        
        Args:
            density: Water density in kg/m³ (default: seawater)
            temperature: Water temperature in °C
            salinity: Salinity in parts per thousand (ppt)
            
        Returns:
            True if successful
        """
        # Calculate viscosity from temperature (empirical formula)
        viscosity = self._calculate_viscosity(temperature, salinity)
        
        self.ocean_state = OceanState(
            water_density=density,
            water_temperature=temperature,
            salinity=salinity,
            current_velocity=np.zeros(3),
            viscosity=viscosity,
            surface_tension=0.073  # N/m for water at 20°C
        )
        
        return True
    
    def set_current(self, velocity: np.ndarray) -> bool:
        """
        Set ocean current velocity.
        
        Args:
            velocity: Current velocity vector [vx, vy, vz]
            
        Returns:
            True if successful
        """
        if self.ocean_state is None:
            return False
        
        self.ocean_state.current_velocity = velocity.copy()
        return True
    
    def update_properties(self, temperature: float, salinity: float) -> bool:
        """
        Update temperature and salinity, recalculating dependent properties.
        
        Args:
            temperature: New water temperature in °C
            salinity: New salinity in ppt
            
        Returns:
            True if successful
        """
        if self.ocean_state is None:
            return False
        
        self.ocean_state.water_temperature = temperature
        self.ocean_state.salinity = salinity
        
        # Recalculate density and viscosity
        self.ocean_state.water_density = self._calculate_density(temperature, salinity)
        self.ocean_state.viscosity = self._calculate_viscosity(temperature, salinity)
        
        return True
    
    def get_density_at(self, position: np.ndarray) -> float:
        """
        Get water density at specified position.
        
        Args:
            position: Position [x, y, z]
            
        Returns:
            Water density in kg/m³
        """
        if self.ocean_state is None:
            return 1025.0  # Default seawater density
        
        # For now, return constant density
        # In full implementation, could vary with depth
        return self.ocean_state.water_density
    
    def get_current_at(self, position: np.ndarray) -> np.ndarray:
        """
        Get current velocity at specified position.
        
        Args:
            position: Position [x, y, z]
            
        Returns:
            Current velocity vector [vx, vy, vz]
        """
        if self.ocean_state is None:
            return np.zeros(3)
        
        # For now, return uniform current
        # In full implementation, could vary spatially
        return self.ocean_state.current_velocity.copy()
    
    def get_ocean_state(self) -> Optional[OceanState]:
        """Get current ocean state."""
        return self.ocean_state
    
    def _calculate_density(self, temperature: float, salinity: float) -> float:
        """
        Calculate seawater density from temperature and salinity.
        
        Uses UNESCO equation of state (simplified).
        
        Args:
            temperature: Temperature in °C
            salinity: Salinity in ppt
            
        Returns:
            Density in kg/m³
        """
        # Simplified UNESCO equation of state
        rho0 = 999.842594
        a = [8.24493e-1, -4.0899e-3, 7.6438e-5, -8.2467e-7, 5.3875e-9]
        b = [-5.72466e-3, 1.0227e-4, -1.6546e-6]
        c = 4.8314e-4
        
        T = temperature
        S = salinity
        
        rho_w = rho0 + a[0]*T + a[1]*T**2 + a[2]*T**3 + a[3]*T**4 + a[4]*T**5
        rho = rho_w + S*(b[0] + b[1]*T + b[2]*T**2) + c*S**(3/2)
        
        return rho
    
    def _calculate_viscosity(self, temperature: float, salinity: float) -> float:
        """
        Calculate dynamic viscosity from temperature and salinity.
        
        Args:
            temperature: Temperature in °C
            salinity: Salinity in ppt
            
        Returns:
            Dynamic viscosity in Pa·s
        """
        # Empirical formula for seawater viscosity
        T = temperature + 273.15  # Convert to Kelvin
        
        # Base viscosity of pure water (Vogel equation)
        mu_w = 1.002e-3 * np.exp(1.3272 * (293.15 - T) / (T - 168.15))
        
        # Salinity correction (simplified)
        mu = mu_w * (1 + 0.00185 * salinity)
        
        return mu


class WavesModel:
    """Implementation of Waves concept for wave dynamics."""
    
    def __init__(self):
        """Initialize the waves model."""
        self.wave_system: Optional[WaveSystemState] = None
    
    def create(self, sea_state: str = "calm") -> bool:
        """
        Create wave system with specified sea state.
        
        Args:
            sea_state: Description of sea conditions
            
        Returns:
            True if successful
        """
        self.wave_system = WaveSystemState(
            wave_components=[],
            sea_state=sea_state,
            significant_wave_height=0.0,
            peak_period=0.0,
            time=0.0
        )
        
        return True
    
    def add_wave(self, amplitude: float, wavelength: float, 
                direction: np.ndarray, phase: Optional[float] = None) -> bool:
        """
        Add individual wave component.
        
        Args:
            amplitude: Wave amplitude in meters
            wavelength: Wavelength in meters
            direction: Wave direction as 2D unit vector
            phase: Initial phase (random if None)
            
        Returns:
            True if successful
        """
        if self.wave_system is None:
            return False
        
        if phase is None:
            phase = np.random.uniform(0, 2 * np.pi)
        
        # Calculate frequency using deep water dispersion relation
        g = 9.81  # gravity
        k = 2 * np.pi / wavelength
        frequency = np.sqrt(g * k) / (2 * np.pi)
        
        # Normalize direction
        direction = direction / np.linalg.norm(direction)
        
        wave_component = WaveComponent(
            amplitude=amplitude,
            wavelength=wavelength,
            frequency=frequency,
            direction=direction,
            phase=phase
        )
        
        self.wave_system.wave_components.append(wave_component)
        return True
    
    def generate_sea_state(self, significant_height: float, peak_period: float,
                          num_components: int = 20) -> bool:
        """
        Generate realistic wave spectrum.
        
        Uses JONSWAP spectrum to create multiple wave components.
        
        Args:
            significant_height: Significant wave height (H_s) in meters
            peak_period: Peak period (T_p) in seconds
            num_components: Number of wave components to generate
            
        Returns:
            True if successful
        """
        if self.wave_system is None:
            return False
        
        self.wave_system.significant_wave_height = significant_height
        self.wave_system.peak_period = peak_period
        self.wave_system.wave_components.clear()
        
        # JONSWAP spectrum parameters
        g = 9.81
        alpha = 0.0081  # Phillips constant
        gamma = 3.3     # Peak enhancement factor
        
        # Frequency range
        f_p = 1.0 / peak_period
        f_min = 0.5 * f_p
        f_max = 3.0 * f_p
        frequencies = np.linspace(f_min, f_max, num_components)
        
        for f in frequencies:
            # JONSWAP spectrum
            if f <= f_p:
                sigma = 0.07
            else:
                sigma = 0.09
            
            S_f = (alpha * g**2 / (2 * np.pi)**4 / f**5 * 
                   np.exp(-1.25 * (f_p / f)**4) *
                   gamma**np.exp(-0.5 * ((f - f_p) / (sigma * f_p))**2))
            
            # Convert to amplitude
            df = (f_max - f_min) / num_components
            amplitude = np.sqrt(2 * S_f * df)
            
            # Calculate wavelength
            wavelength = g / (2 * np.pi * f**2)
            
            # Random direction (can be modified for directional seas)
            direction = np.array([1.0, 0.0])  # Uniform direction for simplicity
            
            self.add_wave(amplitude, wavelength, direction)
        
        return True
    
    def advance_time(self, delta_t: float) -> bool:
        """
        Advance wave system time.
        
        Args:
            delta_t: Time step in seconds
            
        Returns:
            True if successful
        """
        if self.wave_system is None:
            return False
        
        self.wave_system.time += delta_t
        return True
    
    def get_height_at(self, position: np.ndarray, time: Optional[float] = None) -> float:
        """
        Calculate wave elevation at specified position and time.
        
        Args:
            position: Position [x, y] or [x, y, z]
            time: Time (uses system time if None)
            
        Returns:
            Wave elevation above mean sea level
        """
        if self.wave_system is None:
            return 0.0
        
        if time is None:
            time = self.wave_system.time
        
        height = 0.0
        x, y = position[0], position[1]
        
        for wave in self.wave_system.wave_components:
            # Wave phase
            k_dot_r = wave.wave_number * (wave.direction[0] * x + wave.direction[1] * y)
            phase = k_dot_r - 2 * np.pi * wave.frequency * time + wave.phase
            
            # Add wave contribution
            height += wave.amplitude * np.cos(phase)
        
        return height
    
    def get_velocity_at(self, position: np.ndarray, 
                       time: Optional[float] = None) -> np.ndarray:
        """
        Calculate water particle velocity at position and time.
        
        Args:
            position: Position [x, y, z]
            time: Time (uses system time if None)
            
        Returns:
            Velocity vector [vx, vy, vz]
        """
        if self.wave_system is None:
            return np.zeros(3)
        
        if time is None:
            time = self.wave_system.time
        
        velocity = np.zeros(3)
        x, y, z = position[0], position[1], position[2]
        
        for wave in self.wave_system.wave_components:
            k = wave.wave_number
            
            # Phase
            k_dot_r = k * (wave.direction[0] * x + wave.direction[1] * y)
            phase = k_dot_r - 2 * np.pi * wave.frequency * time + wave.phase
            
            # Depth attenuation (exponential decay)
            depth_factor = np.exp(k * z) if z < 0 else 1.0
            
            # Velocity components (Airy wave theory)
            omega = 2 * np.pi * wave.frequency
            u_amp = omega * wave.amplitude * depth_factor
            
            velocity[0] += u_amp * wave.direction[0] * np.cos(phase)  # u
            velocity[1] += u_amp * wave.direction[1] * np.cos(phase)  # v
            velocity[2] += u_amp * np.sin(phase)                      # w
        
        return velocity
    
    def get_acceleration_at(self, position: np.ndarray,
                           time: Optional[float] = None) -> np.ndarray:
        """
        Calculate water particle acceleration at position and time.
        
        Args:
            position: Position [x, y, z]
            time: Time (uses system time if None)
            
        Returns:
            Acceleration vector [ax, ay, az]
        """
        if self.wave_system is None:
            return np.zeros(3)
        
        if time is None:
            time = self.wave_system.time
        
        acceleration = np.zeros(3)
        x, y, z = position[0], position[1], position[2]
        
        for wave in self.wave_system.wave_components:
            k = wave.wave_number
            
            # Phase
            k_dot_r = k * (wave.direction[0] * x + wave.direction[1] * y)
            phase = k_dot_r - 2 * np.pi * wave.frequency * time + wave.phase
            
            # Depth attenuation
            depth_factor = np.exp(k * z) if z < 0 else 1.0
            
            # Acceleration components
            omega = 2 * np.pi * wave.frequency
            a_amp = omega**2 * wave.amplitude * depth_factor
            
            acceleration[0] += a_amp * wave.direction[0] * np.sin(phase)  # ax
            acceleration[1] += a_amp * wave.direction[1] * np.sin(phase)  # ay
            acceleration[2] -= a_amp * np.cos(phase)                      # az
        
        return acceleration
    
    def get_wave_system_state(self) -> Optional[WaveSystemState]:
        """Get current wave system state."""
        return self.wave_system
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize wave system to dictionary."""
        if self.wave_system is None:
            return {}
        
        wave_components = []
        for wave in self.wave_system.wave_components:
            wave_components.append({
                'amplitude': wave.amplitude,
                'wavelength': wave.wavelength,
                'frequency': wave.frequency,
                'direction': wave.direction.tolist(),
                'phase': wave.phase,
                'wave_number': wave.wave_number
            })
        
        return {
            'wave_components': wave_components,
            'sea_state': self.wave_system.sea_state,
            'significant_wave_height': self.wave_system.significant_wave_height,
            'peak_period': self.wave_system.peak_period,
            'time': self.wave_system.time
        }
    
    def from_dict(self, data: Dict[str, Any]):
        """Load wave system from dictionary."""
        wave_components = []
        for wave_data in data['wave_components']:
            wave = WaveComponent(
                amplitude=wave_data['amplitude'],
                wavelength=wave_data['wavelength'],
                frequency=wave_data['frequency'],
                direction=np.array(wave_data['direction']),
                phase=wave_data['phase']
            )
            wave.wave_number = wave_data['wave_number']
            wave_components.append(wave)
        
        self.wave_system = WaveSystemState(
            wave_components=wave_components,
            sea_state=data['sea_state'],
            significant_wave_height=data['significant_wave_height'],
            peak_period=data['peak_period'],
            time=data['time']
        )
