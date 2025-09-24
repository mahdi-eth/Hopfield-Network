"""
Hopfield Network Demo - Example

This demo shows how to:
1. Create and store patterns (letters A, B, C)
2. Add noise to patterns
3. Recall original patterns from noisy input
4. Visualize the entire process
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import matplotlib.pyplot as plt
from hopfield import HopfieldNetwork
from pattern_utils import create_letter_patterns, add_noise, visualize_patterns, visualize_convergence

def main():
    print("�� Hopfield Network Demo")
    print("=" * 50)
    
    # Step 1: Create patterns
    print("\n�� Step 1: Creating letter patterns...")
    patterns = create_letter_patterns()
    print(f"Created patterns for letters: {list(patterns.keys())}")
    
    # Visualize stored patterns
    visualize_patterns(patterns, "Stored Letter Patterns")
    
    # Step 2: Initialize network
    print("\n🔧 Step 2: Initializing Hopfield network...")
    pattern_size = patterns['A'].size  # 5x5 = 25 neurons
    network = HopfieldNetwork(n_neurons=pattern_size)
    print(f"Network initialized with {pattern_size} neurons")
    
    # Step 3: Store patterns
    print("\n�� Step 3: Storing patterns in the network...")
    for letter, pattern in patterns.items():
        network.store_pattern(pattern)
        energy = network.calculate_energy(pattern)
        print(f"Stored letter '{letter}' - Energy: {energy:.2f}")
    
    # Step 4: Test recall with noise
    print("\n🔍 Step 4: Testing pattern recall...")
    
    # Test each stored pattern
    for letter, original_pattern in patterns.items():
        print(f"\n--- Testing letter '{letter}' ---")
        
        # Add noise
        noise_level = 0.3  # 30% of pixels flipped
        noisy_pattern = add_noise(original_pattern, noise_level)
        
        # Calculate energies
        original_energy = network.calculate_energy(original_pattern)
        noisy_energy = network.calculate_energy(noisy_pattern)
        
        print(f"Original energy: {original_energy:.2f}")
        print(f"Noisy energy: {noisy_energy:.2f}")
        
        # Recall the pattern
        recalled_pattern, history = network.recall(noisy_pattern)
        recalled_energy = network.calculate_energy(recalled_pattern)
        
        print(f"Recalled energy: {recalled_energy:.2f}")
        print(f"Converged in {len(history)} steps")
        
        # Check if recall was successful
        success = np.array_equal(recalled_pattern, original_pattern)
        print(f"Recall successful: {'✅' if success else '❌'}")
        
        # Visualize the process
        visualize_convergence(original_pattern, noisy_pattern, recalled_pattern, history)
    
    # Step 5: Test with partial patterns
    print("\n�� Step 5: Testing with partial patterns...")
    
    # Create a partial pattern (mask some pixels)
    test_letter = 'A'
    original = patterns[test_letter].copy()
    partial = original.copy()
    
    # Mask the bottom half
    partial[3:, :] = 0  # Set bottom rows to white
    partial_energy = network.calculate_energy(partial)
    
    print(f"Testing partial '{test_letter}' (bottom half masked)")
    print(f"Partial energy: {partial_energy:.2f}")
    
    # Recall from partial pattern
    recalled_partial, history_partial = network.recall(partial)
    recalled_partial_energy = network.calculate_energy(recalled_partial)
    
    print(f"Recalled energy: {recalled_partial_energy:.2f}")
    print(f"Converged in {len(history_partial)} steps")
    
    success_partial = np.array_equal(recalled_partial, original)
    print(f"Partial recall successful: {'✅' if success_partial else '❌'}")
    
    # Visualize partial recall
    visualize_convergence(original, partial, recalled_partial, history_partial)
    
    # Step 6: Energy landscape analysis
    print("\n📊 Step 6: Energy landscape analysis...")
    
    # Calculate energies for all stored patterns
    print("\nEnergy values for stored patterns:")
    for i, pattern in enumerate(network.get_stored_patterns()):
        energy = network.calculate_energy(pattern)
        print(f"Pattern {i+1}: {energy:.2f}")
    
    # Test random patterns
    print("\nEnergy values for random patterns:")
    for i in range(3):
        random_pattern = np.random.randint(0, 2, size=original.shape)
        energy = network.calculate_energy(random_pattern)
        print(f"Random {i+1}: {energy:.2f}")
    
    print("\n🎉 Demo completed!")
    print("\nKey insights:")
    print("- Stored patterns have lower energy (more stable)")
    print("- Network converges to nearest stored pattern")
    print("- Noise increases energy, recall decreases it")
    print("- Partial patterns can still be recalled successfully")

if __name__ == "__main__":
    main()