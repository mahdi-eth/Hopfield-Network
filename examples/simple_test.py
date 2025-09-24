"""
Simple Hopfield Network Test

A minimal example to quickly test the network functionality.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
from hopfield import HopfieldNetwork
from pattern_utils import create_letter_patterns, add_noise

def simple_test():
    print("�� Simple Hopfield Test")
    print("=" * 30)
    
    # Create patterns
    patterns = create_letter_patterns()
    
    # Initialize network
    network = HopfieldNetwork(n_neurons=25)  # 5x5 patterns
    
    # Store patterns
    for letter, pattern in patterns.items():
        network.store_pattern(pattern)
        print(f"Stored letter '{letter}'")
    
    # Test recall
    test_letter = 'A'
    original = patterns[test_letter]
    noisy = add_noise(original, noise_level=0.2)
    
    print(f"\nTesting recall of letter '{test_letter}' with 20% noise...")
    
    recalled, history = network.recall(noisy)
    
    # Check success
    success = np.array_equal(recalled, original)
    print(f"Recall successful: {'✅' if success else '❌'}")
    print(f"Converged in {len(history)} steps")
    
    # Show energy values
    print(f"Original energy: {network.calculate_energy(original):.2f}")
    print(f"Noisy energy: {network.calculate_energy(noisy):.2f}")
    print(f"Recalled energy: {network.calculate_energy(recalled):.2f}")

if __name__ == "__main__":
    simple_test()