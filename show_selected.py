import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from matplotlib.widgets import Slider


def show_selected(micrograph, detected_coordinates, patch_rad=10,
                  contrast_limits=None):
    micrograph = np.asarray(micrograph)
    slice_count, height, width = micrograph.shape
    initial_slice = 0
    x_index = width // 2
    y_index = height // 2

    vmin, vmax = contrast_limits if contrast_limits is not None else (None, None)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    plt.subplots_adjust(bottom=0.2, wspace=0.3)
    ax_z, ax_y, ax_x = axes
    image_z = ax_z.imshow(micrograph[initial_slice], cmap="gray", vmin=vmin, vmax=vmax)
    image_y = ax_y.imshow(micrograph[:, y_index, :], cmap="gray", vmin=vmin, vmax=vmax)
    image_x = ax_x.imshow(micrograph[:, :, x_index], cmap="gray", vmin=vmin, vmax=vmax)
    
    ax_z.set_title(f"XY (Z={initial_slice})")
    ax_y.set_title(f"XZ (Y={y_index})")
    ax_x.set_title(f"YZ (X={x_index})")
    ax_z.set_xlabel("X")
    ax_z.set_ylabel("Y")
    ax_y.set_xlabel("X")
    ax_y.set_ylabel("Z")
    ax_x.set_xlabel("Y")
    ax_x.set_ylabel("Z")

    points_z = ax_z.scatter([], [], color="green", s=20, zorder=3)
    centers_y = ax_y.scatter(
        [coordinate.x for coordinate in detected_coordinates],
        [coordinate.z for coordinate in detected_coordinates],
        color="green", s=15, zorder=3,
    )
    centers_x = ax_x.scatter(
        [coordinate.y for coordinate in detected_coordinates],
        [coordinate.z for coordinate in detected_coordinates],
        color="green", s=15, zorder=3,
    )
    z_line_y = ax_y.axhline(initial_slice, color="cyan", linewidth=1)
    z_line_x = ax_x.axhline(initial_slice, color="cyan", linewidth=1)
    sphere_patches = []

    def update_slice(value):
        slice_index = int(value)
        image_z.set_data(micrograph[slice_index])
        points_z.set_offsets(
            [(coordinate.x, coordinate.y)
             for coordinate in detected_coordinates
             if coordinate.z == slice_index]
            or np.empty((0, 2))
        )

        for axis, patch in sphere_patches:
            patch.remove()
        sphere_patches.clear()
        for coordinate in detected_coordinates:
            dz = slice_index - coordinate.z
            if abs(dz) < patch_rad:
                radius_xy = np.sqrt(patch_rad**2 - dz**2)
                patch = Circle(
                    (coordinate.x, coordinate.y), radius_xy,
                    fill=False, edgecolor="green", linewidth=1.5,
                )
                ax_z.add_patch(patch)
                sphere_patches.append((ax_z, patch))

            for axis, center, offset in (
                (ax_y, (coordinate.x, coordinate.z),
                 y_index - coordinate.y),
                (ax_x, (coordinate.y, coordinate.z),
                 x_index - coordinate.x),
            ):
                if abs(offset) < patch_rad:
                    section_radius = np.sqrt(patch_rad**2 - offset**2)
                    patch = Circle(
                        center, section_radius, fill=False,
                        edgecolor="green", linewidth=1.5,
                    )
                    axis.add_patch(patch)
                    sphere_patches.append((axis, patch))

        ax_z.set_title(f"XY (Z={slice_index})")
        z_line_y.set_ydata([slice_index, slice_index])
        z_line_x.set_ydata([slice_index, slice_index])
        fig.canvas.draw_idle()

    slider_ax = fig.add_axes([0.2, 0.08, 0.65, 0.04])
    slice_slider = Slider(
        slider_ax, "Z Slide", 0, slice_count - 1,
        valinit=initial_slice, valstep=1,
    )
    slice_slider.on_changed(update_slice)
    update_slice(initial_slice)
    plt.show()
