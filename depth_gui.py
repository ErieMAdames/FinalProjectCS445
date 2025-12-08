#!/usr/bin/env python3
"""
Interactive depth-based foreground / midground / background masking GUI.

Requirements:
    pip install numpy opencv-python matplotlib
Usage:
    python depth_gui.py --image path/to/image.png --depth path/to/depth.npy
    # or depth as png/jpg:
    python depth_gui.py --image img.png --depth depth.png
"""

import argparse
import os

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, CheckButtons


def load_image(image_path):
    """Load an RGB image (using OpenCV under the hood)."""
    img_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return img_rgb


def load_depth(depth_path, target_shape=None):
    """
    Load depth map from .npy or image file and normalize it to [0, 1].

    MiDaS output saved as .npy is supported directly.
    Single-channel images (or 3-channel converted to gray) are also supported.
    """
    ext = os.path.splitext(depth_path)[1].lower()
    if ext == ".npy":
        depth = np.load(depth_path)
    else:
        depth_raw = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        if depth_raw is None:
            raise FileNotFoundError(f"Could not read depth map: {depth_path}")
        if depth_raw.ndim == 3:
            depth_raw = cv2.cvtColor(depth_raw, cv2.COLOR_BGR2GRAY)
        depth = depth_raw.astype(np.float32)

    depth = np.asarray(depth, dtype=np.float32)

    # Resize to match the image if needed
    if target_shape is not None and depth.shape != target_shape:
        # target_shape is (H, W)
        depth = cv2.resize(
            depth,
            (target_shape[1], target_shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    # Normalize to [0, 1]
    d_min = np.min(depth)
    d_max = np.max(depth)
    if d_max > d_min:
        depth_norm = (depth - d_min) / (d_max - d_min)
    else:
        depth_norm = np.zeros_like(depth, dtype=np.float32)

    return depth_norm


def compute_masks(depth_norm, t1, t2, invert_depth=False):
    """
    Compute boolean masks for foreground, midground, background.

    depth_norm: depth values in [0, 1]
    t1: foreground/mid split
    t2: mid/background split
    invert_depth: if True, treats (1 - depth) as depth,
                  useful if near/far are reversed for your MiDaS output.
    """
    # Ensure t1 <= t2
    if t1 > t2:
        t1, t2 = t2, t1

    if invert_depth:
        depth_used = depth_norm
    else:
        depth_used = 1.0 - depth_norm

    fg_mask = depth_used <= t1
    mg_mask = (depth_used > t1) & (depth_used <= t2)
    bg_mask = depth_used > t2

    return fg_mask, mg_mask, bg_mask


def make_overlay(image_rgb, fg_mask, mg_mask, bg_mask, alpha=0.5):
    """
    Make an RGB overlay where:
        foreground   = red
        midground    = green
        background   = blue
    blended with the original image using alpha.
    """
    # colors in RGB
    color_fg = np.array([1.0, 0.0, 0.0], dtype=np.float32)  # red
    color_mg = np.array([0.0, 1.0, 0.0], dtype=np.float32)  # green
    color_bg = np.array([0.0, 0.0, 1.0], dtype=np.float32)  # blue

    base = image_rgb.astype(np.float32) / 255.0
    overlay = base.copy()

    overlay[fg_mask] = (1 - alpha) * overlay[fg_mask] + alpha * color_fg
    overlay[mg_mask] = (1 - alpha) * overlay[mg_mask] + alpha * color_mg
    overlay[bg_mask] = (1 - alpha) * overlay[bg_mask] + alpha * color_bg

    overlay = np.clip(overlay, 0.0, 1.0)
    return overlay


def main():
    parser = argparse.ArgumentParser(
        description="Interactive depth-based foreground/midground/background masking GUI."
    )
    parser.add_argument("--image", required=True, help="Path to RGB image.")
    parser.add_argument(
        "--depth",
        required=True,
        help="Path to depth map (MiDaS output as .npy, or single-channel image).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Overlay strength (0-1, default 0.5).",
    )
    args = parser.parse_args()

    # Load data
    image_rgb = load_image(args.image)
    depth_norm = load_depth(args.depth, target_shape=image_rgb.shape[:2])

    # Initial thresholds in normalized depth space
    t1_init = 0.3
    t2_init = 0.7

    fg_mask, mg_mask, bg_mask = compute_masks(
        depth_norm, t1_init, t2_init, invert_depth=False
    )
    overlay = make_overlay(image_rgb, fg_mask, mg_mask, bg_mask, alpha=args.alpha)

    # Set up figure and axes
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    plt.subplots_adjust(left=0.1, bottom=0.25)

    ax_img, ax_depth, ax_seg = axes

    # Original image
    ax_img.set_title("Original image")
    ax_img.axis("off")
    ax_img.imshow(image_rgb)

    # Depth map
    ax_depth.set_title("Depth map (normalized)")
    ax_depth.axis("off")
    depth_im = ax_depth.imshow(depth_norm, cmap="magma")
    fig.colorbar(depth_im, ax=ax_depth, fraction=0.046, pad=0.04)

    # Segmentation overlay
    ax_seg.set_title("Segmentation overlay")
    ax_seg.axis("off")
    seg_im = ax_seg.imshow(overlay)

    # Sliders for thresholds
    ax_t1 = plt.axes([0.1, 0.15, 0.8, 0.03])
    ax_t2 = plt.axes([0.1, 0.10, 0.8, 0.03])

    slider_t1 = Slider(ax_t1, "Foreground / Mid", 0.0, 1.0, valinit=t1_init)
    slider_t2 = Slider(ax_t2, "Mid / Background", 0.0, 1.0, valinit=t2_init)

    # Checkbox to invert depth (in case near/far feel swapped)
    ax_check = plt.axes([0.01, 0.40, 0.1, 0.15])
    check = CheckButtons(ax_check, ["Invert depth"], [False])

    state = {"invert": False}

    def update(_):
        t1 = slider_t1.val
        t2 = slider_t2.val
        invert = state["invert"]

        fg, mg, bg = compute_masks(depth_norm, t1, t2, invert_depth=invert)
        new_overlay = make_overlay(image_rgb, fg, mg, bg, alpha=args.alpha)
        seg_im.set_data(new_overlay)
        fig.canvas.draw_idle()

    def toggle_invert(_label):
        state["invert"] = not state["invert"]
        update(None)

    slider_t1.on_changed(update)
    slider_t2.on_changed(update)
    check.on_clicked(toggle_invert)

    # Optional: save masks with current thresholds using key 's'
    base_name = os.path.splitext(os.path.basename(args.image))[0]
    dir_name = "./masks"

    def on_key(event):
        if event.key == "s":
            t1 = slider_t1.val
            t2 = slider_t2.val
            fg, mg, bg = compute_masks(
                depth_norm, t1, t2, invert_depth=state["invert"]
            )

            fg_u8 = fg.astype(np.uint8) * 255
            mg_u8 = mg.astype(np.uint8) * 255
            bg_u8 = bg.astype(np.uint8) * 255

            fg_path = os.path.join(dir_name, f"{base_name}_fg_mask.png")
            mg_path = os.path.join(dir_name, f"{base_name}_mg_mask.png")
            bg_path = os.path.join(dir_name, f"{base_name}_bg_mask.png")

            cv2.imwrite(fg_path, fg_u8)
            cv2.imwrite(mg_path, mg_u8)
            cv2.imwrite(bg_path, bg_u8)

            print("Saved masks to:")
            print(f"  {fg_path}")
            print(f"  {mg_path}")
            print(f"  {bg_path}")

    fig.canvas.mpl_connect("key_press_event", on_key)

    print("Controls:")
    print("  - Use sliders to adjust depth thresholds for foreground / midground / background.")
    print("  - Tick 'Invert depth' if near/far appear reversed.")
    print("  - Press 's' while the window is focused to save binary masks as PNGs.")

    plt.show()


if __name__ == "__main__":
    main()
