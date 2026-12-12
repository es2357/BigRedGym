# Create a distance matrix of all the different gaits
# Just as a diagnostic tool

import torch
import matplotlib.pyplot as plt

from measure_gains_responses import GAIT_OFFSETS, gait_distance



if __name__ == "__main__":
    gait_names = list(GAIT_OFFSETS.keys())
    num_gaits = len(gait_names)

    distances = torch.zeros(num_gaits, num_gaits)

    for gait_1 in range(num_gaits):
        print(f"{100 * gait_1 / num_gaits:.1f}% done")
        for gait_2 in range(num_gaits):
            dist = gait_distance(GAIT_OFFSETS[gait_names[gait_1]], GAIT_OFFSETS[gait_names[gait_2]])
            distances[gait_1, gait_2] = dist

    plt.imshow(distances, cmap='viridis', interpolation='nearest', aspect='auto')
    cbar = plt.colorbar()
    cbar.set_label("Distance", rotation=270, labelpad=15)

    plt.xticks(range(num_gaits), gait_names)
    plt.gca().tick_params("x", rotation=45, rotation_mode="xtick")
    plt.yticks(range(num_gaits), gait_names)
    plt.gca().tick_params("y", rotation=45, rotation_mode="ytick")

    plt.title("Prototypical Gait Distances Matrix")

    plt.show()

