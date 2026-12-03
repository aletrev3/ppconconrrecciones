
import os
import numpy as np
import jax.numpy as jnp

from binning import read_binned, save_original_pos
from filterbank_diffreq_3d import FourierFilterBank
from variantextraction_diffreq_3d import VariantExtraction
from datasetbuild import datasetBuild
from detection import ParticleDetection
from supportvector import SVMtraining
from user_corrections import user_corrections
import show_selected


def other_toms(other, filename, model, X_min, X_max, pos_total, neg_total,
                  average_aligns_pos, mask, models, flat_eigen,
                  factor_bin, patch_rad, Nh, DR, delR, proc_prec, max_candidates, Ni, L, output_shape,
                  thetas, phis, threshold, z, max_accepted):
    for oth_tom in other:

        if os.path.abspath(oth_tom) == os.path.abspath(filename):
            continue
        print("\n WORKING ON", oth_tom, flush=True)
        img = read_binned(oth_tom, factor=factor_bin)
        img = (img - img.mean()) / img.std() 
        slice_z = img[img.shape[0] // 2]
        lim = (float(slice_z.min()), float(slice_z.max()))
        mesh_o, filt_o = FourierFilterBank.subband_filter(img, Nh=Nh, DR=DR, delR=delR)
        filt_o = [np.asarray(f) for f in filt_o]
        cand_o, xs_o, ys_o, zs_o = VariantExtraction.get_candidates(img, mesh_o, average_aligns_pos, mask, patch_rad=patch_rad, proc_prec=proc_prec, max_candidates=max_candidates)
        del mesh_o
        feats_o = datasetBuild.candidate_features(img, cand_o, filt_o, models, flat_eigen, patch_rad=patch_rad, Ni=Ni, L=L, output_shape=output_shape, mask=mask, thetas=thetas, phis=phis)
        _, det_o = ParticleDetection.predictions(model, feats_o, X_min, X_max, xs_o, ys_o, zs_o, threshold=threshold, patch_rad=patch_rad)
        print("DETECTED PARTICLES:", len(det_o), flush=True)
        correct_all = True

        if correct_all == True: 
            show_selected.show_selected(micrograph=img, detected_coordinates=det_o, patch_rad=patch_rad, contrast_limits=lim)
            neg_c, pos_n, acc = user_corrections(micrograph=img, detected_coordinates=det_o, patch_rad=patch_rad, z=z, contrast_limits=lim)
            print("FALSE POSITIVES:", len(neg_c), "ADDED", len(pos_n), flush=True)
            acc = acc[:max_accepted] #highest probability first
            print("ACCEPTED USED AS POSITIVES:", len(acc), flush=True)
            if len(neg_c) > 0 or len(pos_n) > 0 or len(acc) > 0:
                if len(neg_c) > 0:
                    neg_total = jnp.vstack([neg_total, datasetBuild.candidate_features(img, neg_c, filt_o, models, flat_eigen, patch_rad=patch_rad, Ni=Ni, L=L, output_shape=output_shape, mask=mask, thetas=thetas, phis=phis)])
                if len(pos_n) > 0:
                    pos_total = jnp.vstack([pos_total, datasetBuild.candidate_features(img, pos_n, filt_o, models, flat_eigen, patch_rad=patch_rad, Ni=Ni, L=L, output_shape=output_shape, mask=mask, thetas=thetas, phis=phis)])
                if len(acc) > 0: 
                    pos_total = jnp.vstack([pos_total, datasetBuild.candidate_features(img, acc, filt_o, models, flat_eigen, patch_rad=patch_rad, Ni=Ni, L=L, output_shape=output_shape, mask=mask, thetas=thetas, phis=phis)])
                X = datasetBuild.Stack(negativos=neg_total, positivos=pos_total)
                y = datasetBuild.Labeling(n_pos=pos_total.shape[0], n_neg=neg_total.shape[0])
                X_norm, X_min, X_max = datasetBuild.Normalization(X=X, y=y)
                model = SVMtraining(X_norm=np.asarray(X_norm), y=np.asarray(y))
                _, det_o = ParticleDetection.predictions(model, feats_o, X_min, X_max, xs_o, ys_o, zs_o, threshold=threshold, patch_rad=patch_rad)
                print("DETECTED PARTICLES AFTER CORRECTION:", len(det_o), flush=True)
                show_selected.show_selected(micrograph=img, detected_coordinates=det_o, patch_rad=patch_rad, contrast_limits=lim)

        nombre = os.path.splitext(os.path.basename(oth_tom))[0]
        save_original_pos(det_o, f"detected_particles_{nombre}.pos", factor_bin)
        del img, filt_o, feats_o 
        

    return model, X_min, X_max, pos_total, neg_total 