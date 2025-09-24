"""
Energy Landscape Analysis

This script analyzes the energy landscape of the Hopfield network
to understand how patterns are stored and retrieved.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import matplotlib.pyplot as plt
from hopfield import HopfieldNetwork
from pattern_utils import create_letter_patterns, add_noise

def analyze_energy_landscape():
    print("📊 Energy Landscape Analysis")
    print("=" * 40)
    
    # Create network and store patterns
    patterns = create_letter_patterns()
    network = HopfieldNetwork(n_neurons=25)
    
    for letter, pattern in patterns.items():
        network.store_pattern(pattern)
    
    # Test different noise levels
    noise_levels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    test_letter = 'A'
    original = patterns[test_letter]
    
    print(f"\nTesting letter '{test_letter}' with different noise levels:")
    print("Noise Level | Original Energy | Noisy Energy | Recalled Energy | Success")
    print("-" * 70)
    
    for noise_level in noise_levels:
        noisy = add_noise(original, noise_level)
        recalled, _ = network.recall(noisy)
        
        orig_energy = network.calculate_energy(original)
        noisy_energy = network.calculate_energy(noisy)
        recalled_energy = network.calculate_energy(recalled)
        
        success = np.array_equal(recalled, original)
        
        print(f"{noise_level:11.1f} | {orig_energy:13.2f} | {noisy_energy:11.2f} | {recalled_energy:13.2f} | {'✅' if success else '❌'}")
    
    # Analyze weight matrix
    print(f"\nWeight matrix analysis:")
    print(f"Weight matrix shape: {network.weights.shape}")
    print(f"Min weight: {network.weights.min():.3f}")
    print(f"Max weight: {network.weights.max():.3f}")
    print(f"Mean weight: {network.weights.mean():.3f}")
    
    # Visualize weight matrix
    plt.figure(figsize=(10, 8))
    plt.imshow(network.weights, cmap='RdBu_r', aspect='equal')
    plt.colorbar(label='Weight Value')
    plt.title('Hopfield Network Weight Matrix')
    plt.xlabel('Neuron j')
    plt.ylabel('Neuron i')
    plt.show()

if __name__ == "__main__":
    analyze_energy_landscape()