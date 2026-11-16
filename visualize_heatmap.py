import os
import numpy as np
import matplotlib.pyplot as plt

def plot_patrol_heatmap(patrol_matrix, title="Optimal Ranger Patrol Allocation (5x5 Grid)"):
    plt.figure(figsize=(6, 5))
    plt.imshow(patrol_matrix, cmap='YlOrRd', vmin=0, vmax=0.5)
    cbar = plt.colorbar()
    cbar.set_label('Patrol Allocation Probability', rotation=270, labelpad=15)
    
    for i in range(patrol_matrix.shape[0]):
        for j in range(patrol_matrix.shape[1]):
            plt.text(j, i, f'{patrol_matrix[i, j]:.3f}', ha='center', va='center',
                     color='black' if patrol_matrix[i, j] < 0.25 else 'white', fontweight='bold')

    plt.title(title, fontweight='bold', fontsize=11)
    plt.xlabel("Grid Column Index")
    plt.ylabel("Grid Row Index")
    plt.tight_layout()
    
    os.makedirs('results', exist_ok=True)
    plot_path = os.path.join('results', 'patrol_heatmap_sample.png')
    plt.savefig(plot_path, dpi=300)
    print(f"Heatmap figure saved to: {plot_path}")

if __name__ == '__main__':
    # 5x5 grid with concentrated probability in cell (1, 2)
    sample_patrol = np.full((5, 5), 0.033)
    sample_patrol[1, 2] = 0.209
    plot_patrol_heatmap(sample_patrol)