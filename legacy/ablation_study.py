import os
import numpy as np
import matplotlib.pyplot as plt

def run_gamma_ablation():
    gammas = [0.50, 0.70, 0.85, 0.95]
    time_steps = np.arange(1, 11)
    
    plt.figure(figsize=(8, 5))
    for g in gammas:
        risk_profile = [1.0 * (g ** (t - 1)) for t in time_steps]
        plt.plot(time_steps, risk_profile, '-o', linewidth=2, label=f'Decay $\gamma = {g}$')

    plt.title("Temporal Risk Retention Across Decay Rates ($\gamma$)", fontsize=12, fontweight='bold')
    plt.xlabel("Time Steps Post-Detection ($t$)", fontsize=10)
    plt.ylabel("Residual Zone Risk Score ($\mathcal{R}_i$)", fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()

    os.makedirs('results', exist_ok=True)
    plot_path = os.path.join('results', 'ablation_gamma_decay.png')
    plt.savefig(plot_path, dpi=300)
    print(f"Ablation figure saved to: {plot_path}")

if __name__ == '__main__':
    run_gamma_ablation()