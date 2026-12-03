import numpy as np
def get_negative(coord, image_data, particle_rad, number_coords, rect, z,
                 seed=None, max_try=10000, user_neg = ()):
    s, h, w = image_data.shape
    xmin, xmax, ymin, ymax = rect
    x0 = max(xmin + 2 * particle_rad, particle_rad)
    x1 = min(xmax - 2 * particle_rad, w - particle_rad)
    y0 = max(ymin + 2 * particle_rad, particle_rad)
    y1 = min(ymax - 2 * particle_rad, h - particle_rad)
    if x0 >= x1 or y0 >= y1:
        raise ValueError("RECTANGLE TOO SMALL") 

    pos = np.array([(c.x, c.y, c.z) for c in coord], dtype=float)  
    negatives_num =3 * number_coords
    dist_min = 2 * particle_rad 
    rng = np.random.default_rng(seed)
    negatives = [(int(round(x)), int(round(y)), int(z)) for x, y, _ in user_neg] #regardless of how many the user selects, the total ammount has to be the same 

    for _ in range(max_try): #limited number of neg search spaces
        if len(negatives) >= negatives_num:
            break
        x, y = rng.integers(x0, x1), rng.integers(y0, y1)
        ct_p = np.array([x, y, z], dtype=float)
        if np.linalg.norm(pos - ct_p, axis=1).min() <= dist_min:
            continue
        if negatives and np.linalg.norm(np.array(negatives, dtype=float) - ct_p, axis=1).min() <= dist_min: #negatives must also have a radial distance
            continue
        negatives.append((x, y, z))
    else:
        raise ValueError(f"Only {len(negatives)}/{negatives_num} negatives found, "
                         "Draw a larger rectangle!")

    negative_patches = np.array([(i,int(x), int(y), int(z), 2.0) for i, (x, y, z) in enumerate(negatives)],
                                dtype=[("id", np.int64),
                                       ("x", np.int64),
                                       ("y", np.int64),
                                       ("z", np.int64),
                                       ("cost", np.float64),
                                       ],).view(np.recarray)

    return negative_patches
       
       