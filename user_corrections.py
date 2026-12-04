import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from matplotlib.patches import Circle

def user_corrections (micrograph, detected_coordinates, patch_rad, z, contrast_limits = None):

    detected_list = np.array([(c.x, c.y, c.z) for c in detected_coordinates], dtype=float)
    non_parts = set()
    new_parts = [] 
    circles = []
    state = { "z": int(z),}
    seen = {int(z)}
    vmin, vmax = contrast_limits if contrast_limits is not None else (None, None)


    fig, axes = plt.subplots(1,2, figsize =(15,5) )
    plt.subplots_adjust(bottom=0.2, wspace=0.3)
    ax_det, ax_clean  = axes
    initial_slice = micrograph.shape[0]

    image_empty = ax_clean.imshow(micrograph[state["z"]], cmap="gray", vmin=vmin, vmax=vmax)
    image_with = ax_det.imshow(micrograph[state["z"]], cmap="gray", vmin=vmin, vmax=vmax)
    ax_det.set_title("LEFT CLICK = NOT A PARTICLE | RIGHT CLICK = ADD NEW PARTICLE")

    def update_slice (value): 
        state["z"] = int(value)
        seen.add(state["z"])
        image_empty.set_data(micrograph[state["z"]])
        image_with.set_data(micrograph[state["z"]])
        draw_circles()

        fig.canvas.draw_idle()

    slider_ax = fig.add_axes([0.2, 0.08, 0.65, 0.04])
    slice_slider = Slider(slider_ax, "Z Slide", 0, initial_slice - 1, valinit=state["z"], valstep=1)
    slice_slider.on_changed(update_slice)

    def draw_circles():

        for circle_d in circles:
            circle_d.remove()
        circles.clear()


        for i, (x,y, z_det) in enumerate(detected_list):
            color = "red" if i in non_parts else  "lime"
            dz = state["z"] - z_det

            if abs(dz) < patch_rad:
                section_radius = np.sqrt(patch_rad**2 - dz**2)
                circle_d = Circle((x, y), section_radius, fill=False,
                                  edgecolor=color, linewidth=1.5)
                ax_det.add_patch(circle_d)                 
                circles.append(circle_d)                   

        for (x, y, z_n) in new_parts: 
            dz = state["z"] - z_n
            if abs(dz) < patch_rad:
                circle_d = Circle((x, y), np.sqrt(patch_rad**2 - dz**2), fill=False,
                                  edgecolor="white", linewidth=2)
                ax_det.add_patch(circle_d)
                circles.append(circle_d)

        fig.canvas.draw_idle()
    draw_circles()

    def on_click (event):
        if (event.inaxes is not ax_det or event.xdata is None or event.ydata is None):
                return
        x, y = event.xdata, event.ydata
        ct_p = np.array([x, y, state["z"]], dtype=float)
        distances = np.linalg.norm(detected_list - ct_p, axis=1) if len(detected_list) else np.array([np.inf])
        i = np.argmin(distances)

        if event.button == 3: #right click
            Z, H, W = micrograph.shape
            near = [k for k, p in enumerate(new_parts) if np.linalg.norm(np.array(p, dtype=float) - ct_p) <= patch_rad]
            if near:
                new_parts.pop(near[0]) 
            elif distances[i] > patch_rad and patch_rad <= x < W - patch_rad and patch_rad <= y < H - patch_rad \
                    and patch_rad <= state["z"] < Z - patch_rad: 
                new_parts.append((int(round(x)), int(round(y)), state["z"]))
            draw_circles()
            return

        if distances[i] <= patch_rad:
            if i in non_parts:
                non_parts.remove(i)
            else:
                non_parts.add(i)

        draw_circles() 

    fig.canvas.mpl_connect("button_press_event", on_click)

    plt.show()

    negative_corrected = [detected_coordinates[nps] for nps in non_parts]
    from selectcoorddiffreq import Coord
    new_positives = [Coord(id=k, x=x, y=y, z=z_n, cost=1) for k, (x, y, z_n) in enumerate(new_parts)]

    accepted_pos = [c for i, c in enumerate(detected_coordinates) if i not in non_parts and any(abs(v - c.z) < patch_rad for v in seen)] #only accept the ones that are not false pos and z slide that has been seen 


    return negative_corrected, new_positives, accepted_pos