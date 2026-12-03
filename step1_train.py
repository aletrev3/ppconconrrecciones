"""
TRAINING AND PREDICTION OF THE FIRST TOMOGRAM
- USER SELECTION (NEG AND POS)
-FEATURE EXTRACTION
-SVM TRAINING
-FIRTS PREDICTION (NO CORRECTIONS)

"""
import numpy as np
import jax.numpy as jnp
import os

from gpu import flag_t
from binning import read_binned, save_original_pos
from filterbank_diffreq_3d import FourierFilterBank
from variantextraction_diffreq_3d import VariantExtraction
from intensity import intensity_features
from particlealignment_3d import ParticleAlign, spherical_mask
from pca_build_3d import pca_building
from transformNegative import NegTransform
from datasetbuild import datasetBuild
from supportvector import train_svm
from detection import ParticleDetection
from select_by_user import select_particles
import show_selected

def step1_train(filename, params):
    factor_bin = params["factor_bin"]
    patch_rad = params["patch_rad"]
    center = params["center"]
    number_select = params["number_select"]
    Nh, DR, delR = params["Nh"], params["DR"], params["delR"]
    Ni = params["Ni"]
    proc_prec = params["proc_prec"]
    max_candidates = params["max_candidates"]
    threshold = params["threshold"]
    output_shape, L, z = params["output_shape"], params["L"], params["z"]
    thetas, phis = params["thetas"], params["phis"]

    """
    READING AND SUBBANDS
    """
    image_data = read_binned(filename, factor=factor_bin)
    image_data = (image_data - image_data.mean()) / image_data.std() #to have the same contrast on all tomograms
    initial_slice = np.asarray(image_data[image_data.shape[0] // 2])
    contrast_limits = (float(initial_slice.min()), float(initial_slice.max()))
    flag_t("READING AND BINNING")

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
    average_aligns_pos, _ = ParticleAlign(patches=cartesian_patches_pos, center=center, patch_rad=patch_rad, output_shape=output_shape, thetas=thetas, phis=phis, L=L)
    IntensityFeatures_pos, IntensityFeatures_neg = intensity_features(cartesian_patches_pos, cartesian_patches_neg, Ni)

    rotational_images = VariantExtraction.AverageRotation3D(average_aligns_pos)
    eigenvols, _ = VariantExtraction.ComparisonMatrix(rotational_invariant_images=rotational_images, mask=spherical_mask(average_aligns_pos.shape), n_comp=20)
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
    flag_t("PCA + SVM")

    """
    CANDIDATE SELECTION AND FIRST PREDICTION
    """
    candidate_coords, selected_xs, selected_ys, selected_zs = VariantExtraction.get_candidates(image_data, mesh_shape, average_aligns_pos, mask, patch_rad=patch_rad, proc_prec=proc_prec, max_candidates=max_candidates)
    del mesh_shape
    flag_t("CANDIDATE SEARCH FULL VOLUME CORRS")
    features = datasetBuild.candidate_features(image_data, candidate_coords, filtered_images, models, flat_eigen, patch_rad=patch_rad, Ni=Ni, L=L, output_shape=output_shape, mask=mask, thetas=thetas, phis=phis)
    flag_t("candidate features")
    _, detected = ParticleDetection.predictions(model, features, X_min, X_max, selected_xs, selected_ys, selected_zs, threshold=threshold, patch_rad=patch_rad)
    print("DETECTED PARTICLES:", len(detected), flush=True)
    flag_t("SVM PREDICTIONS")
    save_original_pos(detected, "detected_particles.pos", factor_bin)
    show_selected.show_selected(micrograph=image_data, detected_coordinates=detected, patch_rad=patch_rad, contrast_limits=contrast_limits)



    """
    SAVE WHAT THE NEXT STEPS NEED, OUTPUT OF FIRST STEP
    """
    model_data = {
        "params": params,
        "average_aligns_pos": average_aligns_pos, #template for the candidate search
        "mask": mask,
        "models": models,#subband PCA
        "flat_eigen": flat_eigen,#eigenimages
        "model": model,#SVM
        "X_min": X_min,
        "X_max": X_max,
        "pos": pos,#initial training examples (user picks)
        "neg": neg,#initial training examples (negatives)
    }

    record = { #Of training tomogram
        "path": filename,
        "name": os.path.splitext(os.path.basename(filename))[0], #para volver a cargar, si tarda mucho, hay que gardar el volumen cargado o algo 
        "output": "detected_particles.pos",
        "candidates": candidate_coords,
        "xs": selected_xs, "ys": selected_ys, "zs": selected_zs,
        "features": np.asarray(features),
        "detected": detected,
        "neg_coords": [],#false positives marked by user
        "new_coords": [],#added by user
        "acc_coords": [],#accepted wont be repeatedly labeled
        "neg_feats": [],#features of the negatives from the corrections
        "pos_feats": [],#features of the positives from the corrections (added + accepted)
        "corrected": False,
        "use_for_training": False,
    }

    return model_data, record
