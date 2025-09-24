import numpy as np
import matplotlib.pyplot as plt


def create_letter_patterns() -> dict:
    """
    Create simple 5x5 bitmap patterns for letters A, B, C.

    Returns:
        Dictionary mapping letter names to 2D binary arrays
    """
    patterns = {}

    # Letter A
    patterns["A"] = np.array(
        [
            [0, 1, 1, 1, 0],
            [1, 0, 0, 0, 1],
            [1, 1, 1, 1, 1],
            [1, 0, 0, 0, 1],
            [1, 0, 0, 0, 1],
        ]
    )

    # Letter B
    patterns["B"] = np.array(
        [
            [1, 1, 1, 1, 0],
            [1, 0, 0, 0, 1],
            [1, 1, 1, 1, 0],
            [1, 0, 0, 0, 1],
            [1, 1, 1, 1, 0],
        ]
    )

    # Letter C
    patterns["C"] = np.array(
        [
            [0, 1, 1, 1, 1],
            [1, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [0, 1, 1, 1, 1],
        ]
    )

    return patterns


def add_noise(pattern: np.ndarray, noise_level: float = 0.3) -> np.ndarray:
    """
    Add random noise to a pattern by flipping bits.

    Args:
        pattern: 2D binary array (0=white, 1=black)
        noise_level: Fraction of bits to flip (0.0 to 1.0)

    Returns:
        Noisy version of the pattern
    """
    noisy = pattern.copy()
    n_pixels = pattern.size
    n_flips = int(noise_level * n_pixels)

    # Randomly select pixels to flip
    flip_indices = np.random.choice(n_pixels, n_flips, replace=False)
    flat_noisy = noisy.flatten()
    flat_noisy[flip_indices] = 1 - flat_noisy[flip_indices]

    return flat_noisy.reshape(pattern.shape)


def visualize_patterns(patterns: dict, title: str = "Stored Patterns") -> None:
    """
    Visualize multiple patterns in a grid.

    Args:
        patterns: Dictionary mapping names to 2D binary arrays
        title: Title for the plot
    """
    n_patterns = len(patterns)
    fig, axes = plt.subplots(1, n_patterns, figsize=(n_patterns * 3, 3))

    if n_patterns == 1:
        axes = [axes]

    for i, (name, pattern) in enumerate(patterns.items()):
        axes[i].imshow(pattern, cmap="gray", vmin=0, vmax=1)
        axes[i].set_title(f"Letter {name}")
        axes[i].axis("off")

    plt.suptitle(title)
    plt.tight_layout()
    plt.show()


def visualize_convergence(
    original: np.ndarray, noisy: np.ndarray, recalled: np.ndarray, history: list
) -> None:
    """
    Visualize the convergence process.

    Args:
        original: Original clean pattern
        noisy: Noisy input pattern
        recalled: Final recalled pattern
        history: List of patterns during convergence
    """
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    # Original pattern
    axes[0, 0].imshow(original, cmap="gray", vmin=0, vmax=1)
    axes[0, 0].set_title("Original")
    axes[0, 0].axis("off")

    # Noisy pattern
    axes[0, 1].imshow(noisy, cmap="gray", vmin=0, vmax=1)
    axes[0, 1].set_title("Noisy Input")
    axes[0, 1].axis("off")

    # Recalled pattern
    axes[0, 2].imshow(recalled, cmap="gray", vmin=0, vmax=1)
    axes[0, 2].set_title("Recalled")
    axes[0, 2].axis("off")

    # Convergence steps (show every 5th step)
    step_indices = range(0, len(history), max(1, len(history) // 3))
    for i, step_idx in enumerate(step_indices):
        if i < 3:
            axes[1, i].imshow(history[step_idx], cmap="gray", vmin=0, vmax=1)
            axes[1, i].set_title(f"Step {step_idx}")
            axes[1, i].axis("off")

    plt.tight_layout()
    plt.show()
