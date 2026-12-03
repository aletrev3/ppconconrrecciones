import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import RectangleSelector, Slider
from matplotlib.patches import Circle, Rectangle


from variantextraction_diffreq_3d import VariantExtraction
from selectcoorddiffreq import Coord
from negativeparts_3d import get_negative


class select_particles:

    def show_image(image_data, z, contrast_limits=None):
        z_count, y_count, x_count = image_data.shape
        output_path = "selected_particles.pos"
        fig, axes = plt.subplots(1, 3, figsize=(15, 5)) 
        plt.subplots_adjust(bottom=0.18, wspace=0.3)
        ax_z, ax_y, ax_x = axes
        x_index = x_count // 2 
        y_index = y_count // 2 

        vmin, vmax = contrast_limits if contrast_limits is not None else (None, None) 
        image_z = ax_z.imshow(image_data[z, :, :], cmap="gray", vmin=vmin, vmax=vmax)
        image_y = ax_y.imshow(image_data[:, y_index, :], cmap="gray", vmin=vmin, vmax=vmax)
        image_x = ax_x.imshow(image_data[:, :, x_index], cmap="gray", vmin=vmin, vmax=vmax)
        ax_z.set_title("XY (Z)")
        ax_y.set_title(f"XZ (Y={y_index})")
        ax_x.set_title(f"YZ (X={x_index})")
        ax_z.set_xlabel("X")
        ax_z.set_ylabel("Y")
        ax_y.set_xlabel("X")
        ax_y.set_ylabel("Z")
        ax_x.set_xlabel("Y")
        ax_x.set_ylabel("Z")

        z_line_y = ax_y.axhline(z, color="cyan", linewidth=1)
        z_line_x = ax_x.axhline(z, color="cyan", linewidth=1)
        x_line_y = ax_y.axvline(x_index, color="yellow", linewidth=1)
        y_line_x = ax_x.axvline(y_index, color="yellow", linewidth=1)
        ax_z.set_title(f"XY (Z={z})")

        state = {
            "z": int(z),
            "rect": None,
            "coordinates": [],
            "negatives": [],
            "x": x_index,
            "y": y_index,
            "confirmed": False,
            "done": False,
            "closed": False,
        }

        return (
            output_path, fig, ax_z, image_z, state,
            image_y, image_x, ax_y, ax_x,
            z_line_y, z_line_x, x_line_y, y_line_x,
        )

    def rectangle_create(image_data, ax, fig, image, state, patch_rad,
                         number_select, image_y, image_x, ax_y, ax_x,
                         z_line_y, z_line_x, x_line_y, y_line_x):
        min_z = patch_rad
        max_z = image_data.shape[0] - patch_rad - 1
        if min_z > max_z:
            raise ValueError("The volume is too small for the selected patch radius!")

        initial_z = min(max(state["z"], min_z), max_z)
        state["z"] = initial_z
        image.set_data(image_data[initial_z, :, :])

        slider_ax = fig.add_axes([0.2, 0.07, 0.65, 0.035])
        z_slider = Slider(
            slider_ax, "Z Slide", min_z, max_z,
            valinit=initial_z, valstep=1,
        )

        selector = RectangleSelector( 
            ax,
            lambda start, end: select_particles.on_release(
                start, end, state
            ),
            useblit=True,
            button=[1],
            spancoords="data",
            interactive=True,
            props=dict(edgecolor="yellow", fill=False, linewidth=2),
        )
        points = ax.scatter([], [], color="lime", s=20)
        center_xy_points = ax.scatter([], [], color="lime", s=12)
        neg_points = ax.scatter([], [], color="red", marker="x", s=40) #user negatives
        def draw_negatives():
            current = [(x, y) for x, y, z in state["negatives"] if z == state["z"]]
            neg_points.set_offsets(current if current else np.empty((0, 2)))


        center_y_points = ax_y.scatter([], [], color="lime", s=20)
        center_x_points = ax_x.scatter([], [], color="lime", s=20)
        sphere_patches = []

        def update_sphere_overlays():
            for axis, patch in sphere_patches:
                patch.remove()
            sphere_patches.clear()
            centers_xy = []
            centers_xz = []
            centers_yz = []

            for x, y, z in state["coordinates"]:
                dz = state["z"] - z
                if abs(dz) < patch_rad:
                    section_radius = np.sqrt(patch_rad**2 - dz**2)
                    patch = Circle(
                        (x, y), section_radius, fill=False,
                        edgecolor="lime", linewidth=1.5,
                    )
                    ax.add_patch(patch)
                    sphere_patches.append((ax, patch))
                    if dz == 0:
                        centers_xy.append((x, y))

                dy = state["y"] - y
                if abs(dy) < patch_rad:
                    section_radius = np.sqrt(patch_rad**2 - dy**2)
                    patch = Circle(
                        (x, z), section_radius, fill=False,
                        edgecolor="lime", linewidth=1.5,
                    )
                    ax_y.add_patch(patch)
                    sphere_patches.append((ax_y, patch))
                    if dy == 0:
                        centers_xz.append((x, z))

                dx = state["x"] - x
                if abs(dx) < patch_rad:
                    section_radius = np.sqrt(patch_rad**2 - dx**2)
                    patch = Circle(
                        (y, z), section_radius, fill=False,
                        edgecolor="lime", linewidth=1.5,
                    )
                    ax_x.add_patch(patch)
                    sphere_patches.append((ax_x, patch))
                    if dx == 0:
                        centers_yz.append((y, z))

            center_xy_points.set_offsets(
                centers_xy if centers_xy else np.empty((0, 2))
            )
            center_y_points.set_offsets(
                centers_xz if centers_xz else np.empty((0, 2))
            )
            center_x_points.set_offsets(
                centers_yz if centers_yz else np.empty((0, 2))
            )
            fig.canvas.draw_idle()

        def update_slice(value):
            state["z"] = int(value)
            image.set_data(image_data[state["z"], :, :])
            ax.set_title(f"XY (Z={state['z']})")
            z_line_y.set_ydata([state["z"], state["z"]])
            z_line_x.set_ydata([state["z"], state["z"]])
            current_points = [
                (x, y) for x, y, z in state["coordinates"]
                if z == state["z"]
            ]
            points.set_offsets(
                current_points if current_points else np.empty((0, 2))
            )
            update_sphere_overlays()
            draw_negatives()
            fig.canvas.draw_idle()

        def on_key(event):
            if event.key in ("enter", "return") and not state["confirmed"]:
                if state["rect"] is None:
                    ax.set_title("DRAW RECTANGLE AND PRESS ENTER")
                    update_sphere_overlays()
                    fig.canvas.draw_idle()
                    return

                xmin, xmax, ymin, ymax = state["rect"]
                selector.set_active(False)
                selector.set_visible(False)
                ax.add_patch(Rectangle(
                    (xmin, ymin), xmax - xmin, ymax - ymin,
                    edgecolor="blue", fill=False, linewidth=2,
                ))
                state["confirmed"] = True
                ax.set_title(
                    f"Selecciona {number_select} Particles inside "
                    "rectangle "
                )
                fig.canvas.draw_idle()

            elif event.key in ("enter", "return") and len(state["coordinates"]) == number_select:
                state["done"] = True #ENTER AFTER SELECTION

        def on_particle_click(event):
            if (not state["confirmed"] or state["done"] or
                    event.inaxes is not ax or
                    event.xdata is None or event.ydata is None):
                return

            xmin, xmax, ymin, ymax = state["rect"]
            if not (xmin <= event.xdata <= xmax and
                    ymin <= event.ydata <= ymax):
                return
            x, y = event.xdata, event.ydata
            if event.button == 3: 
                Z, H, W = image_data.shape
                near = [k for k, (nx, ny, nz) in enumerate(state["negatives"])
                        if nz == state["z"] and np.hypot(nx - x, ny - y) <= patch_rad]
                if near:
                    state["negatives"].pop(near[0])
                elif patch_rad <= x < W - patch_rad and patch_rad <= y < H - patch_rad: 
                    state["negatives"].append((x, y, state["z"]))
                draw_negatives()
                ax.set_title(f"Selected {len(state['coordinates'])}/{number_select} | negatives: {len(state['negatives'])}")
                fig.canvas.draw_idle()
                return

            if len(state["coordinates"]) >= number_select: #if the user selcts more particles thatn the number of particles to be selected, they wont count 
                return
            state["coordinates"].append((x, y, state["z"]))


            
            current_points = [
                (px, py) for px, py, pz in state["coordinates"]
                if pz == state["z"]
            ]
            points.set_offsets(current_points)
            update_sphere_overlays()
            count = len(state["coordinates"])
            if count == number_select:
                ax.set_title(f"{count} Particles selected. ENTER TO CONTINUE")
            else:
                ax.set_title(
                    f"Selected {count}/{number_select}; "
                )
            fig.canvas.draw_idle()

        def on_close(_event):
            state["closed"] = True

        z_slider.on_changed(update_slice)
        fig.canvas.mpl_connect("key_press_event", on_key)
        fig.canvas.mpl_connect("button_press_event", on_particle_click)
        fig.canvas.mpl_connect("close_event", on_close)
        plt.show(block=False)

        while not state["done"] and not state["closed"]:
            plt.pause(0.1)

        if state["closed"] and len(state["coordinates"]) < number_select:
            raise ValueError(
                f"Selection ended with {len(state['coordinates'])}/"
                f"{number_select} particles."
            )

        selector.set_active(False)
        plt.close(fig)
        rect = state["rect"]
        return state["coordinates"], rect, state["negatives"]

    def on_release(eclick, erelease, state):
        if (eclick.xdata is None or eclick.ydata is None or
                erelease.xdata is None or erelease.ydata is None):
            return

        xmin, xmax = sorted((int(round(eclick.xdata)),
                             int(round(erelease.xdata)))
                            )
        ymin, ymax = sorted((int(round(eclick.ydata)),
                             int(round(erelease.ydata)))
                            )
        state["rect"] = (xmin, xmax, ymin, ymax)

    def give_coord(coordinates_inrect, output_path, number_select, z=None):
        if len(coordinates_inrect) != number_select:
            raise ValueError(
                f"Expected {number_select} particle clicks, got "
                f"{len(coordinates_inrect)}."
            )

        with open(output_path, "w", encoding="utf-8") as pos_file:
            pos_file.write(
                "data_particles\nloop_\n_xcoor\n_ycoor\n_zcoor\n"
            )
            for coordinate in coordinates_inrect:
                if len(coordinate) == 3:
                    x, y, particle_z = coordinate
                elif len(coordinate) == 2 and z is not None:
                    x, y = coordinate
                    particle_z = z
                else:
                    raise ValueError(
                        "Coordinates must include x, y, and z."
                    )
                pos_file.write(
                    f"{round(x)} {round(y)} {round(particle_z)}\n"
                )

        return output_path

    def select_coordinates(image_data, patch_rad, number_select, z,
                           contrast_limits=None):
        (output_path, fig, ax, image, state, image_y, image_x,
         ax_y, ax_x, z_line_y, z_line_x, x_line_y, y_line_x) = (
            select_particles.show_image(
                image_data, z=z, contrast_limits=contrast_limits
            )
        )
        coordinates, rect, user_neg = select_particles.rectangle_create(
            image_data, ax, fig, image, state,
            patch_rad=patch_rad, number_select=number_select,
            image_y=image_y, image_x=image_x, ax_y=ax_y, ax_x=ax_x,
            z_line_y=z_line_y, z_line_x=z_line_x,
            x_line_y=x_line_y, y_line_x=y_line_x,
        )
        return coordinates, rect, output_path, user_neg

    def process_coordinates(image_data, filtered_images, coordinates, rect,
                            output_path, patch_rad, number_select,
                            output_shape, L, thetas, phis, user_negs = ()):
        pos_path = select_particles.give_coord(
            coordinates, output_path, number_select=number_select
        ) 
        user_selected_coordinates = Coord.coord_l(image_pos=pos_path)
        polar_patches = VariantExtraction.ExctPatches(
            filtered_images=filtered_images,
            pos_coord=user_selected_coordinates,
            patch_rad=patch_rad,
            polar=True,
            output_shape=output_shape,
            thetas=thetas,
            phis=phis,)

        negative_groups = []  
        z_slices = {coord.z for coord in user_selected_coordinates} | {int(nz) for _, _, nz in user_negs} #for slices where you found a negative but not a positive 
        for selected_z in sorted(z_slices): 
            coords_at_z = [
                coord for coord in user_selected_coordinates
                if coord.z == selected_z
            ]
            negative_groups.append(get_negative(
                coord=user_selected_coordinates,
                image_data=image_data,
                particle_rad=patch_rad,
                number_coords=len(coords_at_z),
                rect=rect,
                seed=None,
                z=selected_z,
                user_neg=[n for n in user_negs if int(n[2]) == selected_z],  #user selected coordinates add for the total
            )) 
        not_particles = np.concatenate(negative_groups).view(np.recarray)
        negative_patches = VariantExtraction.ExctPatches(filtered_images=filtered_images, pos_coord=not_particles, patch_rad=patch_rad, polar=True, output_shape=output_shape, thetas=thetas, phis=phis,)

        xcorr_pos = VariantExtraction.XCorr(sphere_patches=polar_patches, L=L)
        xcorr_neg = VariantExtraction.XCorr(sphere_patches=negative_patches, L=L)
        cartesian_patches_pos = VariantExtraction.ExctPatches(filtered_images=image_data,pos_coord=user_selected_coordinates,patch_rad=patch_rad,polar=False,output_shape=output_shape,)
        cartesian_patches_neg = VariantExtraction.ExctPatches( filtered_images=image_data, pos_coord=not_particles, patch_rad=patch_rad, polar=False,output_shape=output_shape,)

        return (xcorr_neg, xcorr_pos, cartesian_patches_neg, cartesian_patches_pos,)

    def user_select_coordinates(image_data, filtered_images, patch_rad, number_select, output_shape, z, L, thetas, phis, contrast_limits=None):
        coordinates, rect, output_path, user_negs = select_particles.select_coordinates( 
            image_data, patch_rad=patch_rad, 
            number_select=number_select, z=z,
            contrast_limits=contrast_limits,)
        
        return select_particles.process_coordinates(image_data, filtered_images, coordinates, rect, output_path, patch_rad=patch_rad, number_select=number_select, output_shape=output_shape, L=L, thetas=thetas, phis=phis, user_negs=user_negs)