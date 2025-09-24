import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional
import warnings

class HopfieldNetwork:
    """
    A Hopfield Network implementation for pattern storage and recall.
    
    The network stores patterns as energy minima and can recall them from
    noisy or partial input through iterative updates.
    """
    
    def __init__(self, n_neurons: int):
        """
        Initialize the Hopfield network.
        
        Args:
            n_neurons: Number of neurons in the network (must match pattern size)
        """
        self.n_neurons = n_neurons
        self.weights = np.zeros((n_neurons, n_neurons))
        self.stored_patterns = []
        
    def _pattern_to_vector(self, pattern: np.ndarray) -> np.ndarray:
        """
        Convert a 2D pattern to a 1D binary vector.
        
        Args:
            pattern: 2D array where 1=black, 0=white
            
        Returns:
            1D binary vector where 1=black, -1=white
        """
        # Flatten the pattern and convert 0->-1, 1->+1
        vector = pattern.flatten()
        return 2 * vector - 1  # Convert 0,1 to -1,+1
        
    def _vector_to_pattern(self, vector: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
        """
        Convert a 1D binary vector back to a 2D pattern.
        
        Args:
            vector: 1D binary vector where -1=white, +1=black
            shape: Target 2D shape (height, width)
            
        Returns:
            2D pattern where 0=white, 1=black
        """
        # Convert -1,+1 back to 0,1 and reshape
        pattern = (vector + 1) // 2
        return pattern.reshape(shape)
        
    def store_pattern(self, pattern: np.ndarray) -> None:
        """
        Store a pattern in the network using Hebbian learning.
        
        Args:
            pattern: 2D binary array (0=white, 1=black)
        """
        if pattern.ndim != 2:
            raise ValueError("Pattern must be 2D")
            
        if pattern.size != self.n_neurons:
            raise ValueError(f"Pattern size {pattern.size} doesn't match network size {self.n_neurons}")
            
        # Convert to vector
        vector = self._pattern_to_vector(pattern)
        self.stored_patterns.append(pattern.copy())
        
        # Update weights using Hebbian rule: w_ij += (1/N) * s_i * s_j
        for i in range(self.n_neurons):
            for j in range(self.n_neurons):
                if i != j:  # No self-connections
                    self.weights[i, j] += (1.0 / self.n_neurons) * vector[i] * vector[j]

    def recall(self, noisy_pattern: np.ndarray, max_iterations: int = 100,
               convergence_threshold: float = 1e-6) -> Tuple[np.ndarray, List[np.ndarray]]:
        """
        Recall a stored pattern from noisy input.
        
        Args:
            noisy_pattern: 2D binary array (0=white, 1=black)
            max_iterations: Maximum number of update iterations
            convergence_threshold: Stop when energy change is below this threshold
            
        Returns:
            Tuple of (final_pattern, convergence_history)
        """
        if noisy_pattern.size != self.n_neurons:
            raise ValueError(f"Pattern size {noisy_pattern.size} doesn't match network size {self.n_neurons}")
            
        # Convert to vector
        current_state = self._pattern_to_vector(noisy_pattern)
        convergence_history = [noisy_pattern.copy()]
        
        for iteration in range(max_iterations):
            old_state = current_state.copy()
            
            # Update each neuron
            for i in range(self.n_neurons):
                # Calculate weighted sum of all other neurons
                weighted_sum = np.sum(self.weights[i, :] * current_state)
                current_state[i] = 1 if weighted_sum > 0 else (-1 if weighted_sum < 0 else current_state[i])
            
            # Convert back to pattern for history
            pattern_shape = noisy_pattern.shape
            current_pattern = self._vector_to_pattern(current_state, pattern_shape)
            convergence_history.append(current_pattern.copy())
            
            # Check for convergence
            if np.allclose(current_state, old_state, atol=convergence_threshold):
                break
                
        return current_pattern, convergence_history
        
    def calculate_energy(self, pattern: np.ndarray) -> float:
        """
        Calculate the energy of a given pattern.
        
        Args:
            pattern: 2D binary array (0=white, 1=black)
            
        Returns:
            Energy value (lower = more stable)
        """
        vector = self._pattern_to_vector(pattern)
        energy = -0.5 * np.sum(self.weights * np.outer(vector, vector))
        return energy
        
    def get_stored_patterns(self) -> List[np.ndarray]:
        """
        Get all stored patterns.
        
        Returns:
            List of stored patterns
        """
        return self.stored_patterns.copy()