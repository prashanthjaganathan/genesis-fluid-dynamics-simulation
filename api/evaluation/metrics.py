"""
Metrics - Functions for calculating simulation validation metrics.

This module provides various metrics to compare simulated data against reference data,
calculating accuracy and performance measures for the plank-ocean simulation.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Union
import warnings

# Optional scipy import with fallback
try:
    from scipy import signal, stats, integrate
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    warnings.warn("scipy not available, some advanced metrics will be unavailable")
    
    # Create dummy modules for basic compatibility
    class DummyStats:
        @staticmethod
        def pearsonr(x, y):
            return 0.0, 1.0
    
    class DummySignal:
        @staticmethod
        def find_peaks(x, **kwargs):
            return [], {}
    
    class DummyIntegrate:
        @staticmethod
        def trapz(y, x=None):
            if x is None:
                return np.sum(y[:-1] + y[1:]) * 0.5
            return np.sum((y[:-1] + y[1:]) * np.diff(x)) * 0.5
    
    stats = DummyStats()
    signal = DummySignal()
    integrate = DummyIntegrate()


class SimulationMetrics:
    """Calculator for simulation validation metrics."""
    
    def __init__(self):
        """Initialize the metrics calculator."""
        pass
    
    def calculate_rmse_position(self, sim_data: np.ndarray, 
                               ref_data: np.ndarray) -> float:
        """
        Calculate Root Mean Square Error for position data.
        
        Args:
            sim_data: Simulated position array (N, 3) or (N,)
            ref_data: Reference position array (N, 3) or (N,)
            
        Returns:
            RMSE value
        """
        if sim_data.shape != ref_data.shape:
            raise ValueError("Simulation and reference data must have the same shape")
        
        if len(sim_data) != len(ref_data):
            raise ValueError("Simulation and reference data must have the same length")
        
        mse = np.mean((sim_data - ref_data) ** 2)
        rmse = np.sqrt(mse)
        
        return float(rmse)
    
    def calculate_l2_norm_orientation(self, sim_quat: np.ndarray,
                                    ref_quat: np.ndarray) -> float:
        """
        Calculate L2 norm for orientation differences using quaternions.
        
        Args:
            sim_quat: Simulated quaternions (N, 4) [w, x, y, z]
            ref_quat: Reference quaternions (N, 4) [w, x, y, z]
            
        Returns:
            L2 norm of orientation errors
        """
        if sim_quat.shape != ref_quat.shape:
            raise ValueError("Quaternion arrays must have the same shape")
        
        if sim_quat.shape[1] != 4 or ref_quat.shape[1] != 4:
            raise ValueError("Quaternions must be 4-dimensional [w, x, y, z]")
        
        # Calculate quaternion differences
        # For unit quaternions, the angular error can be computed as:
        # θ = 2 * arccos(|q1 · q2|)
        
        angular_errors = []
        for i in range(len(sim_quat)):
            q_sim = sim_quat[i] / np.linalg.norm(sim_quat[i])  # Normalize
            q_ref = ref_quat[i] / np.linalg.norm(ref_quat[i])  # Normalize
            
            # Dot product (scalar part of quaternion product)
            dot_product = np.abs(np.dot(q_sim, q_ref))
            
            # Clamp to avoid numerical issues
            dot_product = np.clip(dot_product, 0.0, 1.0)
            
            # Angular error
            angular_error = 2 * np.arccos(dot_product)
            angular_errors.append(angular_error)
        
        angular_errors = np.array(angular_errors)
        l2_norm = np.sqrt(np.sum(angular_errors ** 2))
        
        return float(l2_norm)
    
    def calculate_mae(self, sim_data: np.ndarray, ref_data: np.ndarray) -> float:
        """
        Calculate Mean Absolute Error.
        
        Args:
            sim_data: Simulated data array
            ref_data: Reference data array
            
        Returns:
            MAE value
        """
        if sim_data.shape != ref_data.shape:
            raise ValueError("Arrays must have the same shape")
        
        mae = np.mean(np.abs(sim_data - ref_data))
        return float(mae)
    
    def calculate_correlation_coefficient(self, sim_data: np.ndarray,
                                        ref_data: np.ndarray) -> float:
        """
        Calculate Pearson correlation coefficient.
        
        Args:
            sim_data: Simulated data array (1D)
            ref_data: Reference data array (1D)
            
        Returns:
            Correlation coefficient (-1 to 1)
        """
        if sim_data.ndim != 1 or ref_data.ndim != 1:
            # Flatten if multidimensional
            sim_data = sim_data.flatten()
            ref_data = ref_data.flatten()
        
        if len(sim_data) != len(ref_data):
            raise ValueError("Arrays must have the same length")
        
        correlation, _ = stats.pearsonr(sim_data, ref_data)
        return float(correlation)
    
    def calculate_phase_error(self, sim_signal: np.ndarray, ref_signal: np.ndarray,
                             time: np.ndarray) -> Dict[str, float]:
        """
        Calculate phase error between oscillatory signals.
        
        Args:
            sim_signal: Simulated oscillatory signal
            ref_signal: Reference oscillatory signal  
            time: Time array
            
        Returns:
            Dictionary with phase error metrics
        """
        if len(sim_signal) != len(ref_signal) or len(sim_signal) != len(time):
            raise ValueError("All arrays must have the same length")
        
        # Use Hilbert transform to get instantaneous phase
        try:
            sim_analytic = signal.hilbert(sim_signal)
            ref_analytic = signal.hilbert(ref_signal)
            
            sim_phase = np.unwrap(np.angle(sim_analytic))
            ref_phase = np.unwrap(np.angle(ref_analytic))
            
            phase_diff = sim_phase - ref_phase
            
            # Calculate metrics
            mean_phase_error = np.mean(phase_diff)
            rms_phase_error = np.sqrt(np.mean(phase_diff ** 2))
            max_phase_error = np.max(np.abs(phase_diff))
            
            return {
                'mean_phase_error': float(mean_phase_error),
                'rms_phase_error': float(rms_phase_error),
                'max_phase_error': float(max_phase_error),
                'phase_difference_std': float(np.std(phase_diff))
            }
            
        except Exception as e:
            warnings.warn(f"Phase error calculation failed: {e}")
            return {
                'mean_phase_error': np.nan,
                'rms_phase_error': np.nan,
                'max_phase_error': np.nan,
                'phase_difference_std': np.nan
            }
    
    def calculate_frequency_domain_metrics(self, sim_signal: np.ndarray,
                                          ref_signal: np.ndarray,
                                          sampling_rate: float) -> Dict[str, Any]:
        """
        Calculate frequency domain comparison metrics.
        
        Args:
            sim_signal: Simulated signal
            ref_signal: Reference signal
            sampling_rate: Sampling rate (Hz)
            
        Returns:
            Dictionary with frequency domain metrics
        """
        if len(sim_signal) != len(ref_signal):
            raise ValueError("Signals must have the same length")
        
        # Calculate power spectral densities
        f_sim, psd_sim = signal.periodogram(sim_signal, fs=sampling_rate)
        f_ref, psd_ref = signal.periodogram(ref_signal, fs=sampling_rate)
        
        # Ensure frequency arrays are the same
        if not np.allclose(f_sim, f_ref):
            # Interpolate to common frequency grid
            f_common = f_ref
            psd_sim = np.interp(f_common, f_sim, psd_sim)
            f_ref = f_common
        
        # Calculate metrics
        psd_rmse = np.sqrt(np.mean((psd_sim - psd_ref) ** 2))
        psd_correlation, _ = stats.pearsonr(psd_sim, psd_ref)
        
        # Find dominant frequencies
        sim_peak_idx = np.argmax(psd_sim)
        ref_peak_idx = np.argmax(psd_ref)
        
        sim_peak_freq = f_sim[sim_peak_idx]
        ref_peak_freq = f_ref[ref_peak_idx]
        
        freq_error = abs(sim_peak_freq - ref_peak_freq)
        
        # Spectral energy metrics
        sim_total_energy = integrate.trapz(psd_sim, f_sim)
        ref_total_energy = integrate.trapz(psd_ref, f_ref)
        energy_ratio = sim_total_energy / ref_total_energy if ref_total_energy > 0 else np.nan
        
        return {
            'psd_rmse': float(psd_rmse),
            'psd_correlation': float(psd_correlation),
            'peak_frequency_error': float(freq_error),
            'sim_peak_frequency': float(sim_peak_freq),
            'ref_peak_frequency': float(ref_peak_freq),
            'energy_ratio': float(energy_ratio),
            'frequencies': f_sim.tolist(),
            'sim_psd': psd_sim.tolist(),
            'ref_psd': psd_ref.tolist()
        }
    
    def calculate_dynamic_response_metrics(self, sim_time: np.ndarray,
                                          sim_response: np.ndarray,
                                          ref_time: np.ndarray,
                                          ref_response: np.ndarray) -> Dict[str, float]:
        """
        Calculate metrics for dynamic response comparison.
        
        Args:
            sim_time: Simulation time array
            sim_response: Simulation response signal
            ref_time: Reference time array
            ref_response: Reference response signal
            
        Returns:
            Dictionary with dynamic response metrics
        """
        # Interpolate to common time grid if necessary
        if not np.allclose(sim_time, ref_time):
            # Use the finer time grid
            if len(sim_time) > len(ref_time):
                common_time = sim_time
                ref_response_interp = np.interp(common_time, ref_time, ref_response)
                sim_response_interp = sim_response
            else:
                common_time = ref_time
                sim_response_interp = np.interp(common_time, sim_time, sim_response)
                ref_response_interp = ref_response
        else:
            common_time = sim_time
            sim_response_interp = sim_response
            ref_response_interp = ref_response
        
        # Basic error metrics
        rmse = self.calculate_rmse_position(sim_response_interp, ref_response_interp)
        mae = self.calculate_mae(sim_response_interp, ref_response_interp)
        correlation = self.calculate_correlation_coefficient(sim_response_interp, ref_response_interp)
        
        # Peak detection and comparison
        sim_peaks, _ = signal.find_peaks(sim_response_interp)
        ref_peaks, _ = signal.find_peaks(ref_response_interp)
        
        # Maximum response values
        sim_max = np.max(np.abs(sim_response_interp))
        ref_max = np.max(np.abs(ref_response_interp))
        max_response_error = abs(sim_max - ref_max) / ref_max if ref_max > 0 else np.nan
        
        # Settling time (time to reach 2% of final value)
        try:
            sim_final = sim_response_interp[-1]
            ref_final = ref_response_interp[-1]
            
            sim_settling_idx = np.where(np.abs(sim_response_interp - sim_final) <= 0.02 * abs(sim_final))[0]
            ref_settling_idx = np.where(np.abs(ref_response_interp - ref_final) <= 0.02 * abs(ref_final))[0]
            
            sim_settling_time = common_time[sim_settling_idx[0]] if len(sim_settling_idx) > 0 else np.nan
            ref_settling_time = common_time[ref_settling_idx[0]] if len(ref_settling_idx) > 0 else np.nan
            
            settling_time_error = abs(sim_settling_time - ref_settling_time) if not np.isnan(sim_settling_time) and not np.isnan(ref_settling_time) else np.nan
            
        except:
            sim_settling_time = np.nan
            ref_settling_time = np.nan
            settling_time_error = np.nan
        
        return {
            'rmse': rmse,
            'mae': mae,
            'correlation': correlation,
            'max_response_error': float(max_response_error),
            'sim_max_response': float(sim_max),
            'ref_max_response': float(ref_max),
            'sim_num_peaks': len(sim_peaks),
            'ref_num_peaks': len(ref_peaks),
            'settling_time_error': float(settling_time_error),
            'sim_settling_time': float(sim_settling_time),
            'ref_settling_time': float(ref_settling_time)
        }
    
    def calculate_equilibrium_metrics(self, sim_data: np.ndarray,
                                    ref_equilibrium: float,
                                    time: np.ndarray,
                                    settling_threshold: float = 0.02) -> Dict[str, float]:
        """
        Calculate metrics for equilibrium convergence.
        
        Args:
            sim_data: Simulation data array
            ref_equilibrium: Reference equilibrium value
            time: Time array
            settling_threshold: Threshold for considering equilibrium reached (fraction)
            
        Returns:
            Dictionary with equilibrium metrics
        """
        if len(sim_data) != len(time):
            raise ValueError("Data and time arrays must have the same length")
        
        # Final value from simulation
        sim_final_value = np.mean(sim_data[-int(len(sim_data)*0.1):])  # Average last 10%
        
        # Equilibrium error
        equilibrium_error = abs(sim_final_value - ref_equilibrium)
        relative_equilibrium_error = equilibrium_error / abs(ref_equilibrium) if ref_equilibrium != 0 else np.nan
        
        # Time to reach equilibrium
        tolerance = settling_threshold * abs(ref_equilibrium)
        settled_indices = np.where(np.abs(sim_data - ref_equilibrium) <= tolerance)[0]
        
        if len(settled_indices) > 0:
            settling_time = time[settled_indices[0]]
            is_settled = True
        else:
            settling_time = np.nan
            is_settled = False
        
        # Overshoot
        if ref_equilibrium > 0:
            overshoot = np.max(sim_data) - ref_equilibrium
        else:
            overshoot = ref_equilibrium - np.min(sim_data)
        
        relative_overshoot = overshoot / abs(ref_equilibrium) if ref_equilibrium != 0 else np.nan
        
        # Steady-state variance (measure of oscillation around equilibrium)
        if is_settled:
            steady_state_data = sim_data[settled_indices[0]:]
            steady_state_variance = np.var(steady_state_data)
        else:
            steady_state_variance = np.var(sim_data[-int(len(sim_data)*0.2):])  # Last 20%
        
        return {
            'equilibrium_error': float(equilibrium_error),
            'relative_equilibrium_error': float(relative_equilibrium_error),
            'settling_time': float(settling_time),
            'is_settled': is_settled,
            'overshoot': float(overshoot),
            'relative_overshoot': float(relative_overshoot),
            'steady_state_variance': float(steady_state_variance),
            'sim_final_value': float(sim_final_value),
            'ref_equilibrium': float(ref_equilibrium)
        }
    
    def calculate_comprehensive_metrics(self, simulation_frames: List[Dict[str, Any]],
                                      reference_data: Dict[str, Any],
                                      metrics_config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Calculate comprehensive validation metrics for complete simulation.
        
        Args:
            simulation_frames: List of simulation frame dictionaries
            reference_data: Reference data dictionary
            metrics_config: Configuration for metrics calculation
            
        Returns:
            Dictionary with all calculated metrics
        """
        if not simulation_frames:
            return {'error': 'No simulation data provided'}
        
        # Extract time series data
        times = np.array([frame['timestamp'] for frame in simulation_frames])
        positions = np.array([frame['plank_position'] for frame in simulation_frames])
        velocities = np.array([frame['plank_velocity'] for frame in simulation_frames])
        
        # Default configuration
        if metrics_config is None:
            metrics_config = {
                'sampling_rate': 1.0 / (times[1] - times[0]) if len(times) > 1 else 100.0,
                'position_components': ['x', 'y', 'z'],
                'primary_component': 'y',  # Typically heave (vertical) motion
                'calculate_frequency_metrics': True,
                'calculate_phase_metrics': True
            }
        
        results = {
            'simulation_info': {
                'num_frames': len(simulation_frames),
                'duration': float(times[-1] - times[0]) if len(times) > 1 else 0.0,
                'sampling_rate': metrics_config['sampling_rate']
            }
        }
        
        # Position metrics
        if 'position' in reference_data:
            ref_positions = np.array(reference_data['position'])
            ref_times = np.array(reference_data['time'])
            
            # Interpolate reference to simulation times if needed
            if not np.allclose(times, ref_times):
                if ref_positions.ndim == 1:
                    ref_positions_interp = np.interp(times, ref_times, ref_positions)
                else:
                    ref_positions_interp = np.array([
                        np.interp(times, ref_times, ref_positions[:, i])
                        for i in range(ref_positions.shape[1])
                    ]).T
            else:
                ref_positions_interp = ref_positions
            
            # Calculate position metrics
            if positions.ndim == 1 or ref_positions_interp.ndim == 1:
                # 1D case
                results['position_metrics'] = self.calculate_dynamic_response_metrics(
                    times, positions.flatten(), times, ref_positions_interp.flatten()
                )
            else:
                # 3D case - calculate for each component
                results['position_metrics'] = {}
                components = metrics_config['position_components']
                
                for i, comp in enumerate(components):
                    if i < positions.shape[1] and i < ref_positions_interp.shape[1]:
                        comp_metrics = self.calculate_dynamic_response_metrics(
                            times, positions[:, i], times, ref_positions_interp[:, i]
                        )
                        results['position_metrics'][comp] = comp_metrics
                
                # Overall 3D position error
                results['position_metrics']['overall'] = {
                    'rmse_3d': self.calculate_rmse_position(positions, ref_positions_interp),
                    'mae_3d': self.calculate_mae(positions, ref_positions_interp)
                }
        
        # Equilibrium metrics
        if 'equilibrium' in reference_data:
            primary_idx = metrics_config['position_components'].index(metrics_config['primary_component'])
            if primary_idx < positions.shape[1]:
                eq_metrics = self.calculate_equilibrium_metrics(
                    positions[:, primary_idx],
                    reference_data['equilibrium'],
                    times
                )
                results['equilibrium_metrics'] = eq_metrics
        
        # Frequency domain metrics
        if metrics_config['calculate_frequency_metrics'] and 'position' in reference_data:
            primary_idx = metrics_config['position_components'].index(metrics_config['primary_component'])
            if primary_idx < positions.shape[1]:
                freq_metrics = self.calculate_frequency_domain_metrics(
                    positions[:, primary_idx],
                    ref_positions_interp[:, primary_idx] if ref_positions_interp.ndim > 1 else ref_positions_interp,
                    metrics_config['sampling_rate']
                )
                results['frequency_metrics'] = freq_metrics
        
        # Phase metrics for oscillatory motion
        if metrics_config['calculate_phase_metrics'] and 'position' in reference_data:
            primary_idx = metrics_config['position_components'].index(metrics_config['primary_component'])
            if primary_idx < positions.shape[1]:
                phase_metrics = self.calculate_phase_error(
                    positions[:, primary_idx],
                    ref_positions_interp[:, primary_idx] if ref_positions_interp.ndim > 1 else ref_positions_interp,
                    times
                )
                results['phase_metrics'] = phase_metrics
        
        return results


def quick_validation(simulation_data: List[Dict[str, Any]], 
                    reference_data: Dict[str, Any]) -> Dict[str, float]:
    """
    Quick validation with essential metrics only.
    
    Args:
        simulation_data: List of simulation frames
        reference_data: Reference data dictionary
        
    Returns:
        Dictionary with essential validation metrics
    """
    metrics = SimulationMetrics()
    
    if not simulation_data or 'position' not in reference_data:
        return {'error': 'Insufficient data for validation'}
    
    # Extract position data (assume vertical motion is primary)
    sim_positions = np.array([frame['plank_position'][1] for frame in simulation_data])  # y-component
    sim_times = np.array([frame['timestamp'] for frame in simulation_data])
    
    ref_positions = np.array(reference_data['position'])
    ref_times = np.array(reference_data['time'])
    
    # Interpolate reference to simulation times
    ref_positions_interp = np.interp(sim_times, ref_times, ref_positions)
    
    # Calculate essential metrics
    rmse = metrics.calculate_rmse_position(sim_positions, ref_positions_interp)
    correlation = metrics.calculate_correlation_coefficient(sim_positions, ref_positions_interp)
    mae = metrics.calculate_mae(sim_positions, ref_positions_interp)
    
    return {
        'rmse': rmse,
        'correlation': correlation,
        'mae': mae,
        'data_points': len(simulation_data)
    }
