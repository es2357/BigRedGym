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

from measure_gains_responses import GAIT_OFFSETS, GAIT_ORDER, gait_distance



if __name__ == "__main__":
    num_gaits = len(GAIT_ORDER)

    distances = torch.zeros(num_gaits, num_gaits)

    gaits_tensor = torch.zeros(num_gaits, 3)
    for g in range(num_gaits):
        for i in range(3):
            gaits_tensor[g,i] = GAIT_OFFSETS[GAIT_ORDER[g]][i]

    for g in range(num_gaits):
        print(f"Gait {GAIT_ORDER[g]}: {100 * g / num_gaits:.1f}% done")
        new_gait = torch.zeros_like(gaits_tensor)
        for i in range(3):
            new_gait[:,i] = GAIT_OFFSETS[GAIT_ORDER[g]][i]
        distances[:,g] = gait_distance(gaits_tensor, new_gait)

    print(distances)

    plt.imshow(distances, cmap='viridis', interpolation='nearest', aspect='auto')
    cbar = plt.colorbar()
    cbar.set_label("Distance", rotation=270, labelpad=15)

    plt.xticks(range(num_gaits), GAIT_ORDER)
    plt.gca().tick_params("x", rotation=45, rotation_mode="xtick")
    plt.yticks(range(num_gaits), GAIT_ORDER)
    plt.gca().tick_params("y", rotation=45, rotation_mode="ytick")

    plt.title("Prototypical Gait Distances Matrix")

    plt.show()

