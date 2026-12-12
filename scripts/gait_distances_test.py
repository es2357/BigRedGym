# Create a distance matrix of all the different gaits
# Just as a diagnostic tool

# Lesson:
# Pace, Trot, Bound, and Pronk are all equally far away from one another
# They kind of cover everything else
# So we can say things like "walking is sort of a bound-pronk"
# And "galloping is like pronking with pacing and trotting thrown in"
# And "canter is sort of pacing and bounding"
# The big four are 0.7 units away from one another, so that's near the maximum that you could go
# 0.5 might be a reasonable cutoff, or it might be a little high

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

