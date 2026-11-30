
import mrcfile
import numpy as np
from gpu import to_gpu, to_cpu


def read_binned(filename, factor, batch_cut=8): 
    
    if not filename.endswith(".mrc"):
        raise ValueError(f"unsupported filetype: {filename}")

    with mrcfile.mmap(filename, mode="r", permissive=True) as mrc: #mmap binns per batches, reads in memory
        data = mrc.data
        Z, Y, X = data.shape
        print(filename)
        print("original shape ", (Z, Y, X), f"(mode {int(mrc.header.mode)}, {data.dtype})", flush=True)

        if factor == 1: #no binning
            volume = np.array(data, dtype=np.float32)
        else:
            Zb, Yb, Xb = Z // factor, Y // factor, X // factor 
            volume = np.empty((Zb, Yb, Xb), dtype=np.float32)
            for zb0 in range(0, Zb, batch_cut):
                zb1 = min(zb0 + batch_cut, Zb) 
                batch_ind = np.asarray(data[zb0 * factor:zb1 * factor, :Yb * factor, :Xb * factor], dtype=np.float32) 
                volume[zb0:zb1] = to_cpu(to_gpu(batch_ind).reshape(zb1 - zb0, factor, Yb, factor, Xb, factor).mean(axis=(1, 3, 5))) 

    print(f"binned shape x{factor}", volume.shape,
          f"({volume.nbytes / 1e9:.2f} GB)", flush=True)
    return volume 


def to_original_coords(coordinates, factor):
    
    shift = (factor - 1) / 2
    return [(c.x * factor + shift,
             c.y * factor + shift,
             c.z * factor + shift) for c in coordinates]


def save_original_pos(coordinates, output_path, factor): 
    with open(output_path, "w", encoding="utf-8") as pos_file:
        pos_file.write("data_particles\nloop_\n_xcoor\n_ycoor\n_zcoor\n")
        for x, y, z in to_original_coords(coordinates, factor):
            pos_file.write(f"{round(x)} {round(y)} {round(z)}\n")
    print(f"{len(coordinates)} particles stored at {output_path} "
          f"(original tomogram coords)", flush=True)
    return output_path