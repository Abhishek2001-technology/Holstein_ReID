"""
view_images.py

Shows what your input images actually look like: the RGB photo, its matching
thermal photo, and a breakdown of the 6 channels that get stacked together
and fed into the model.

Pulls images straight from the zip -- no extraction needed.

Usage (run from repo root):
    python scripts/view_images.py                  # default cow/image (0513, 0513_8_1.jpg)
    python scripts/view_images.py 0089 0089_9_1.jpg
"""

import io
import sys
import zipfile

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ZIP_PATH = "data/Preprocessed.zip"


def main():
    cow = sys.argv[1] if len(sys.argv) > 1 else "0513"
    filename = sys.argv[2] if len(sys.argv) > 2 else "0513_8_1.jpg"

    rgb_name = f"Preprocessed/RGB/{cow}/{filename}"
    thermal_name = f"Preprocessed/Thermal/{cow}/{filename}"

    with zipfile.ZipFile(ZIP_PATH) as z:
        rgb = Image.open(io.BytesIO(z.read(rgb_name))).convert("RGB")
        thermal = Image.open(io.BytesIO(z.read(thermal_name))).convert("RGB")

    rgb_arr = np.array(rgb)          # shape (224, 224, 3)
    thermal_arr = np.array(thermal)  # shape (224, 224, 3)

    # ---- Figure 1: the two source images side by side ----
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    axes[0].imshow(rgb_arr)
    axes[0].set_title(f"RGB photo\n{filename}")
    axes[0].axis("off")
    axes[1].imshow(thermal_arr)
    axes[1].set_title(f"Thermal photo\n{filename}")
    axes[1].axis("off")
    fig.suptitle(f"Cow {cow} -- RGB and Thermal (same filename, different folder)", fontsize=13)
    plt.tight_layout()
    plt.savefig("pair_view.png", dpi=90, bbox_inches="tight")
    print("Saved pair_view.png")

    # ---- Figure 2: the 6 individual channels that get stacked ----
    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    channel_titles = ["RGB - Red", "RGB - Green", "RGB - Blue",
                       "Thermal - ch1", "Thermal - ch2", "Thermal - ch3"]
    channels = [rgb_arr[:, :, 0], rgb_arr[:, :, 1], rgb_arr[:, :, 2],
                thermal_arr[:, :, 0], thermal_arr[:, :, 1], thermal_arr[:, :, 2]]
    cmaps = ["Reds", "Greens", "Blues", "inferno", "inferno", "inferno"]

    for ax, ch, title, cmap in zip(axes.flat, channels, channel_titles, cmaps):
        ax.imshow(ch, cmap=cmap)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.suptitle("The 6 channels stacked into the model input (224 x 224 x 6)", fontsize=13)
    plt.tight_layout()
    plt.savefig("six_channels.png", dpi=90, bbox_inches="tight")
    print("Saved six_channels.png")

    # In a notebook, also show inline
    plt.show()

    print(f"\nRGB shape: {rgb_arr.shape} (height, width, 3 channels)")
    print(f"Thermal shape: {thermal_arr.shape} (height, width, 3 channels)")
    print(f"Stacked would be: (224, 224, 6) -- what the model receives")


if __name__ == "__main__":
    main()
