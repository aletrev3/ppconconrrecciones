import scipy
from scipy.signal import correlate
import numpy as np
from scipy.ndimage import maximum_filter
from gpu import xp, ndi, signal, to_gpu, to_cpu  # GPU


from datasetbuild import datasetBuild
from selectcoorddiffreq import Coord


class ParticleDetection:

    def BuildTemplate(average, circular_mask): #radial average from aligned average
        from variantextraction_diffreq_3d import VariantExtraction

        average = np.asarray(average, dtype=np.float64)
        mean = average[circular_mask].mean()
        std = average[circular_mask].std() or 1.0
        template = (average - mean) / std 

        template_final, _ = VariantExtraction.radial_average(template)
        return template_final #average radial 

    def XCorrTM (template, micrograph): 
        convolveRes = to_cpu(signal.correlate(to_gpu(micrograph), to_gpu(template), mode="same", method="fft")) 
        #print("CONVOLUTION CORRELATION", convolveRes.shape, np.unravel_index(convolveRes.argmax(), convolveRes.shape))
        #print("ORIG SHAPE", micrograph.shape)

        return convolveRes

    def BuildSearchSpace(convolveRes, particle_radius):

        c = to_gpu(np.asarray(convolveRes)) #GPU
        p, h, w = c.shape
        r = particle_radius
        neightbourh = xp.ones((3, 3, 3), dtype=bool) #26 neightbours to find best
        neightbourh[1, 1, 1] = False 

        max_neigh_corrs = ndi.maximum_filter(c, footprint=neightbourh, mode="constant", cval=-np.inf) 
        neigh_maxima = c > max_neigh_corrs
        interior = xp.zeros_like(neigh_maxima)
        interior[r:p - r, r:h - r, r:w -r] = True 
        zs, ys, xs = xp.nonzero(neigh_maxima & interior) 
        costs = c[zs, ys, xs] #y costs
        order = xp.argsort(-costs, kind="stable") 
        return to_cpu(xs[order]), to_cpu(ys[order]), to_cpu(zs[order]), to_cpu(costs[order]) 

    
    def candidateCoord( Coord, selected_xs, selected_ys, selected_zs, selected_costs): 
        candidates = [Coord (id = i, x=int(x), y=int(y), z=int(z), cost=float(c))
              for i, (x, y, z, c) in enumerate(zip(selected_xs, selected_ys, selected_zs, selected_costs))]
        print("NUMBER OF DETERMINED CANDIDATES", len(candidates))

        return candidates


    def posibleParts(probabilitiescand, xs_sel, ys_sel, zs_sel, classes, threshold):
        idx_pos = list(classes).index(1.0)
        p_pos = probabilitiescand[:, idx_pos]
        mask = p_pos >= threshold

        xs_pos = xs_sel[mask]
        ys_pos = ys_sel[mask]
        zs_pos = zs_sel[mask]
        probs_pos = p_pos[mask]
        #print("POSIBLE AT DETECTION.PY", mask.sum(), len(xs_pos), len(ys_pos), len(zs_pos), len(probs_pos))

        return xs_pos, ys_pos, zs_pos, probs_pos
    
    def distanceDelete(coord_candidates, particle_radius): 
        ordered_candidates = sorted(coord_candidates, key=lambda candidate: candidate.cost, reverse=True) 
        for candidate in ordered_candidates:
            candidate.status = 1 

        spatial_bins = {}
        for index, candidate in enumerate(ordered_candidates):
            bin_x = int(candidate.x // particle_radius)
            bin_y = int(candidate.y // particle_radius)
            bin_z = int(candidate.z // particle_radius)
            spatial_bins.setdefault((bin_x, bin_y, bin_z), []).append(index) 

        for index, candidate in enumerate(ordered_candidates):
            if candidate.status == -1: 
                continue

            bin_x = int(candidate.x // particle_radius)
            bin_y = int(candidate.y // particle_radius)
            bin_z = int(candidate.z // particle_radius)
            for nearby_x in range(bin_x - 1, bin_x + 2):
                for nearby_y in range(bin_y - 1, bin_y + 2):
                    for nearby_z in range(bin_z - 1, bin_z + 2):
                        for neighbour_index in spatial_bins.get(
                                (nearby_x, nearby_y, nearby_z), ()):
                            if neighbour_index <= index:
                                continue
                            neighbour = ordered_candidates[neighbour_index]
                            if (abs(neighbour.x - candidate.x) < particle_radius and
                                    abs(neighbour.y - candidate.y) < particle_radius and
                                    abs(neighbour.z - candidate.z) < particle_radius):
                                neighbour.status = -1

        return [candidate for candidate in ordered_candidates
            if candidate.status == 1] 


    def predictions(model, features, X_min, X_max, selected_xs, selected_ys, selected_zs, threshold, patch_rad):
        candidate_norm, _, _ = datasetBuild.Normalization(X=features, y=None, X_min=X_min, X_max=X_max) #candidates dataset normalization
        probabilitiescand = model.predict_proba(candidate_norm) 

        parts_coord = ParticleDetection.posibleParts(probabilitiescand=probabilitiescand, xs_sel=selected_xs, ys_sel=selected_ys, zs_sel=selected_zs, classes=model.classes_, threshold=threshold)


        coord_candidateds = ParticleDetection.candidateCoord(Coord = Coord, selected_xs=parts_coord[0], selected_ys=parts_coord[1], selected_zs=parts_coord[2], selected_costs=parts_coord[3])
        detected_coords = ParticleDetection.distanceDelete(coord_candidates=coord_candidateds, particle_radius=patch_rad)

        return coord_candidateds, detected_coords