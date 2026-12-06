# Hopfield Network

Personal research project exploring associative memory through Hopfield networks.

## Overview

This project implements and analyzes Hopfield networks for pattern storage and recall. The network demonstrates how distributed memory systems can store patterns as energy minima and retrieve them from noisy or partial input.

## Architecture

### Core Components

- **HopfieldNetwork**: Main network implementation with Hebbian learning
- **Pattern Utils**: Pattern generation, noise injection, and visualization
- **Energy Analysis**: Deep dive into the network's energy landscape

### Pattern Storage

The network uses Hebbian learning to create weight matrices that encode pattern correlations:

`
w_ij += (1/N) * s_i * s_j
`

Where patterns are stored as energy minima in the network's state space.

## Experiments

The examples print recall outcomes for the selected patterns and compare their energy with noisy states. Noise is sampled at run time, so outcomes vary between runs.

## Usage

Use Python 3.10 with the pinned dependencies.

`ash
# Install dependencies
pip install -r requirements.txt

# Run basic test
python -X utf8 examples/simple_test.py

# Full analysis
python -X utf8 examples/demo.py

# Energy landscape analysis
python -X utf8 examples/energy_analysis.py
```

## Technical Details

- **Network Size**: 25 neurons for the 5 × 5 letter patterns
- **Pattern Capacity**: Depends on the pattern distribution and retrieval criterion
- **Update Rule**: Asynchronous neuron updates
- **Convergence**: Energy minimization through iterative updates

## Research Insights

1. **Distributed Memory**: No single location stores a pattern - it's encoded across all weights
2. **Fault Tolerance**: Network naturally corrects errors through energy minimization
3. **Pattern Completion**: Partial input triggers completion of stored patterns
4. **Biological Plausibility**: Mimics how neural networks store and retrieve memories

## Future Work

- Extend to larger pattern sizes
- Implement continuous-valued neurons
- Explore capacity limits and interference
- Apply to real-world pattern recognition tasks

## References

- Hopfield, J. J. (1982). [Neural networks and physical systems with emergent collective computational abilities](https://doi.org/10.1073/pnas.79.8.2554).
- Hebb, D. O. (1949). The Organization of Behavior: A Neuropsychological Theory.
