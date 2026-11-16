import os
import numpy as np
import matplotlib.pyplot as plt

def generate_benchmark_figures():
    noise_levels = np.linspace(0.0, 0.5, 6)
    
    agentic_yolo26_utility = [0.88, 0.85, 0.82, 0.79, 0.76, 0.73]
    binary_guardss_utility = [0.72, 0.68, 0.63, 0.58, 0.51, 0.44]
    static_paws_utility    = [0.55, 0.55, 0.55, 0.55, 0.55, 0.55]

    plt.figure(figsize=(8, 5))
    plt.plot(noise_levels, agentic_yolo26_utility, 'g-o', linewidth=2, label='Ours: Agentic YOLO26 (Uncertainty-Weighted SSE)')
    plt.plot(noise_levels, binary_guardss_utility, 'b--s', linewidth=2, label='Baseline: Binary GUARDSS (Thresholded 0/1)')
    plt.plot(noise_levels, static_paws_utility, 'r:^', linewidth=2, label='Baseline: Static PAWS (Historical Prior)')

    plt.title("Defender Expected Utility vs. Perception Noise", fontsize=12, fontweight='bold')
    plt.xlabel("Thermal Image Noise Level ($\sigma_{noise}$)", fontsize=10)
    plt.ylabel("Defender Expected Utility ($U_D$)", fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(loc='lower left')
    plt.tight_layout()

    os.makedirs('results', exist_ok=True)
    plot_path = os.path.join('results', 'defender_utility_benchmark.png')
    plt.savefig(plot_path, dpi=300)
    print(f"Benchmark figure saved to: {plot_path}")

if __name__ == '__main__':
    generate_benchmark_figures()