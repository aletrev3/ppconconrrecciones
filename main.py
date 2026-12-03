"""
IMPORTS
****************
libraries:
"""
import gpu  # GPU
from gpu import flag_t
import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from matplotlib.colors import SymLogNorm
import s2fft
import jax.numpy as jnp 
from sklearn.model_selection import cross_val_score, LeaveOneOut
from sklearn.svm import SVC
from datasetbuild import datasetBuild

"""
****************
files:
"""
from binning import read_binned, save_original_pos
from tofourier_3d import TransformToFourier
from filterbank_diffreq_3d import FourierFilterBank
from variantextraction_diffreq_3d import VariantExtraction
from intensity import ParticleIntensity, intensity_features
from particlealignment_3d import ParticleAlign
from pca_build_3d import pca_building
from negativeparts_3d import get_negative
from transformNegative import NegTransform
from datasetbuild import datasetBuild
from supportvector import SVMtraining, train_svm
from detection import ParticleDetection
from select_by_user import select_particles
import show_selected
from particlealignment_3d import spherical_mask
from user_corrections import user_corrections




parser = argparse.ArgumentParser()
parser.add_argument("-i", "--input", required=True, help="Input MRC file")

parser.add_argument("-a", "--batch", nargs="*", default=[], help="TOMOGRAM BATCH")

parser.add_argument("--bin", type=int, default=3, help="BIINNING FACTOR --1 = no binning-- --default: 3 --")
parser.add_argument("--radius", type=float, default=15, help="PARTICLE RADIUS (ORIGINAL TOMOGRAM SIZE)  --default: 15 --")
parser.add_argument("--threshold", type=float, default=0.6, help="SVM PROBABILITY THRESHOLD  --default: 0.6 --")
parser.add_argument("--n_particles", type=int, default=20, help="NUMBER OF PARTICLES TO SELECT BY USER  --default: 20 --")
parser.add_argument("--nh", type=int, default=6, help="SUBBAND FILTERS NUMBER OF HIGHPASS FILTERS  --default: 6 --")
parser.add_argument("--dr", type=float, default=0.025, help="SUBBAND FILTERS WIDTH OF TRANSITION  --default: 0.025 --")
parser.add_argument("--delr", type=float, default=0.02, help="SUBBAND FILTERS WIDTH OF BAND  --default: 0.02 --")
parser.add_argument("--ni", type=int, default=10, help="NUMBER OF INTENCITY PERCENTILES TO USE AS FEATURES  --default: 10 --")
parser.add_argument("--proc_prec", type=float, default=10, help="CANDIDATE PERCENTAGE OF MAXIMUM CORRELATION TO PROCCESS THROUGH SVM  --default: 10 --")
parser.add_argument("--max_candidates", type=int, default=None, help="MAXIMUM NUMBER OF CANDIDATES TO PROCCESS THROUGH SVM  --default: None --")
parser.add_argument("--max_accepted", type=int, default=50, help="MAXIMUM ACCEPTED DETECTIONS USED AS POSITIVES --0 = do not use-- --default: 50 --")


output_shape = (16, 48, 96) 
L = 16 #angular freq
z = 10 #z slide

transforms = TransformToFourier() 
thetas = s2fft.sampling.s2_samples.thetas(L, sampling="mw") 
phis = s2fft.sampling.s2_samples.phis_equiang(L, sampling="mw") 

def main(filename, other_t=()):
    """
    READING MICROGRAPHS
    """
    image_data = read_binned(filename, factor=factor_bin) 
    image_data = (image_data - image_data.mean()) / image_data.std() #to have the same contrast on all tomograms
    initial_slice = np.asarray(image_data[image_data.shape[0] // 2])
    contrast_limits = (float(initial_slice.min()), float(initial_slice.max()))
    flag_t("READING AND BINNING")
    """
    1.1 FILTERED IMAGES (SUBBANDS) FULL VOLUME
    """
    mesh_shape, filtered_images = FourierFilterBank.subband_filter(image_data, Nh=Nh, DR=DR, delR=delR)
    filtered_images = [np.asarray(f) for f in filtered_images] 
    flag_t("subbands")
    """
    PARTICLE SELECTION AND CORRELATIONS
    """
    xcorr_neg, xcorr_pos, cartesian_patches_neg, cartesian_patches_pos = (select_particles.user_select_coordinates(image_data, filtered_images, patch_rad=patch_rad, number_select=number_select, output_shape=output_shape, z=z, L=L, thetas=thetas, phis=phis, contrast_limits=contrast_limits,))
 
    flag_t("USER SELECTION + NEG AND POS FT")
    """
    ROTATIONAL INVARIANCE AND INTENSITY FEATURES
    """
    average_aligns_pos,_= ParticleAlign(patches=cartesian_patches_pos, center=center, patch_rad=patch_rad, output_shape=output_shape, thetas=thetas, phis=phis, L=L)
    IntensityFeatures_pos, IntensityFeatures_neg = intensity_features(cartesian_patches_pos, cartesian_patches_neg, Ni)  

    rotational_images = VariantExtraction.AverageRotation3D(average_aligns_pos) 
    eigenvols, _ = VariantExtraction.ComparisonMatrix (rotational_invariant_images=rotational_images, mask= spherical_mask(average_aligns_pos.shape), n_comp=20)
    del rotational_images
    flag_t("alignment + eigenimages")

    """
    PCA BUILDING: SUB BAND AND ROTATIONAL INVARIANCE PCA
    """
    models, positive_subband_features, negative_subband_features = pca_building.subband_pca(xcorr_pos, xcorr_neg)

    mask = spherical_mask(average_aligns_pos.shape)
    flat_eigen = jnp.stack([e[mask] for e in eigenvols])  
    eigen_pos, eigen_neg = NegTransform.rotational_pca(cartesian_patches_pos, cartesian_patches_neg, flat_eigen, mask)

    """
    DATASET CREATION AND SVM TRAINING
    """
    model, X_min, X_max = train_svm(positive_subband_features, IntensityFeatures_pos, eigen_pos, negative_subband_features, IntensityFeatures_neg, eigen_neg)

    pos = datasetBuild.columnsPerGroup(positive_subband_features, IntensityFeatures_pos, eigen_pos)
    neg = datasetBuild.columnsPerGroup(negative_subband_features, IntensityFeatures_neg, eigen_neg)
    X = datasetBuild.Stack(negativos=neg, positivos=pos)
    y = datasetBuild.Labeling(pos.shape[0], neg.shape[0])
    X_norm, _, _ = datasetBuild.Normalization(X, y)

   # scores = cross_val_score(SVC(kernel="rbf", C=8.0, gamma=0.125),
    #                        np.asarray(X_norm), np.asarray(y), cv=LeaveOneOut())
    #print("LOO accuracy:", scores.mean())
    flag_t("PCA + SVM")

    """
    CANDIDATE SELCTION WITH CORRELATION MAXIMA AND CANDIDATE FEATURE EXTRACTION
    """
    candidate_coords, selected_xs, selected_ys, selected_zs = VariantExtraction.get_candidates(image_data, mesh_shape, average_aligns_pos, mask, patch_rad=patch_rad, proc_prec=proc_prec, max_candidates=max_candidates)
    del mesh_shape
    flag_t("CANDIDATE SEARCH FULL VOLUME CORRS")
    features = datasetBuild.candidate_features(image_data, candidate_coords, filtered_images, models, flat_eigen, patch_rad=patch_rad, Ni=Ni, L=L, output_shape=output_shape, mask=mask, thetas=thetas, phis=phis)
    flag_t("candidate features")
    _, detected = ParticleDetection.predictions(model, features, X_min, X_max, selected_xs, selected_ys, selected_zs, threshold=threshold, patch_rad=patch_rad)
    print("DETECTED PARTICLES:", len(detected), flush=True)
    flag_t(" SVM PREDICTIONS")
    save_original_pos(detected, "detected_particles.pos", factor_bin) 

    """
    PARTICLE PREDICTIONS
    """
    show_selected.show_selected(micrograph=image_data, detected_coordinates=detected, patch_rad=patch_rad, contrast_limits=contrast_limits)
    """##########################################################################################################################################################################################################################################"""
    """

        CORRECCION

    """
     
    negative_corrected, new_positives, accepted_pos = user_corrections(micrograph=image_data, detected_coordinates= detected, patch_rad=patch_rad, z = z, contrast_limits=contrast_limits)
    """#########################################################################################################################################################################################################################################"""
    """
    REENTRENAMIENTO 
    """
    print("FALSE POSITIVES:", len(negative_corrected), flush=True)
    print("NEW PARTICLES:", len(new_positives), flush=True)

    pos_total, neg_total = pos, neg
    accepted_pos = accepted_pos[:max_accepted] #highest probability first (detected is already sorted)
    print("ACCEPTED USED AS POSITIVES:", len(accepted_pos), flush=True)
    if len(negative_corrected) > 0 or len(new_positives) > 0 or len(accepted_pos) > 0:
        neg_total = neg
        if len(negative_corrected) > 0:
            new_neg_features = datasetBuild.candidate_features(image_data, negative_corrected, filtered_images, models, flat_eigen, patch_rad=patch_rad, Ni=Ni, L=L, output_shape=output_shape, mask=mask, thetas=thetas, phis=phis)
            neg_total = jnp.vstack([neg, new_neg_features])
    if len(accepted_pos) > 0: #detections seen and accepted by the user -> positives
        pos_total = jnp.vstack([pos_total, datasetBuild.candidate_features(image_data, accepted_pos, filtered_images, models, flat_eigen, patch_rad=patch_rad, Ni=Ni, L=L, output_shape=output_shape, mask=mask, thetas=thetas, phis=phis)])
    
        pos_total = pos
        if len(new_positives) > 0: 
            new_pos_features = datasetBuild.candidate_features(image_data, new_positives, filtered_images, models, flat_eigen, patch_rad=patch_rad, Ni=Ni, L=L, output_shape=output_shape, mask=mask, thetas=thetas, phis=phis)
            pos_total = jnp.vstack([pos, new_pos_features])

        X = datasetBuild.Stack(negativos=neg_total, positivos=pos_total)
        y = datasetBuild.Labeling(n_pos=pos_total.shape[0], n_neg=neg_total.shape[0])
        X_norm, X_min, X_max = datasetBuild.Normalization(X=X, y=y)  
        model = SVMtraining(X_norm=np.asarray(X_norm), y=np.asarray(y))

        _, detected = ParticleDetection.predictions(model, features, X_min, X_max, selected_xs, selected_ys, selected_zs, threshold=threshold, patch_rad=patch_rad)
        print("DETECTED PARTICLES AFTER USER CORRECTIONS:", len(detected), flush=True)

    save_original_pos(detected, "detected_particles.pos", factor_bin) 

    """
    PARTICLE PREDICTIONS 
    """
    show_selected.show_selected(micrograph=image_data, detected_coordinates=detected, patch_rad=patch_rad, contrast_limits=contrast_limits)

    from moretoms import other_toms

    model, X_min, X_max, pos_total, neg_total = other_toms(other_t, filename, model, X_min, X_max, pos_total, neg_total, average_aligns_pos, mask, models, flat_eigen, factor_bin, patch_rad, Nh, DR, delR, proc_prec, max_candidates, Ni, L, output_shape, thetas, phis, threshold, z, max_accepted)



if __name__ == "__main__":
    args = parser.parse_args()
    factor_bin = args.bin
    original_rad = args.radius
    patch_rad = max(1, round(original_rad / factor_bin)) 
    threshold = args.threshold
    number_select = args.n_particles
    Nh = args.nh
    DR = args.dr
    delR = args.delr
    Ni = args.ni
    proc_prec = args.proc_prec
    max_candidates = args.max_candidates
    max_accepted = args.max_accepted
    n = 2*patch_rad + 1 
    center = ((n-1)/2, (n-1)/2, (n-1)/2) 

    main(args.input, args.batch)
