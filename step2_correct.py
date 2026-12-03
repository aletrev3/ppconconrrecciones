"""
PREDICTION ON MORE TOMOGRAMS 
USER CORRECTIONS
TOMOGRAMS INFO WILL BE SAVEN IN A DICTIONARY 

"""

import os
import numpy as np

from binning import read_binned, save_original_pos
from filterbank_diffreq_3d import FourierFilterBank
from variantextraction_diffreq_3d import VariantExtraction
from datasetbuild import datasetBuild
from detection import ParticleDetection
from user_corrections import user_corrections
import show_selected


def load_tomogram(path, params):
    #read, bin, normalize and filter a tomogram
    img = read_binned(path, factor=params["factor_bin"])
    img = (img - img.mean()) / img.std() #same contrast as the training tomogram
    slice_z = img[img.shape[0] // 2]
    lim = (float(slice_z.min()), float(slice_z.max()))
    mesh, filt = FourierFilterBank.subband_filter(img, Nh=params["Nh"], DR=params["DR"], delR=params["delR"])
    filt = [np.asarray(f) for f in filt]
    return img, filt, mesh, lim

def predict_tomogram(path, model_data):
    #predict on a new tomogram with the current SVM and create record
    p = model_data["params"]
    print("\n WORKING ON", path, flush=True)
    img, filt, mesh, lim = load_tomogram(path, p)

    cand, xs, ys, zs = VariantExtraction.get_candidates(img, mesh, model_data["average_aligns_pos"], model_data["mask"], patch_rad=p["patch_rad"], proc_prec=p["proc_prec"], max_candidates=p["max_candidates"])
    del mesh
    feats = datasetBuild.candidate_features(img, cand, filt, model_data["models"], model_data["flat_eigen"], patch_rad=p["patch_rad"], Ni=p["Ni"], L=p["L"], output_shape=p["output_shape"], mask=model_data["mask"], thetas=p["thetas"], phis=p["phis"])
    _, det = ParticleDetection.predictions(model_data["model"], feats, model_data["X_min"], model_data["X_max"], xs, ys, zs, threshold=p["threshold"], patch_rad=p["patch_rad"])
    print("DETECTED PARTICLES:", len(det), flush=True)

    name = os.path.splitext(os.path.basename(path))[0]
    record = {
        "path": path,
        "name": name,
        "output": f"detected_particles_{name}.pos",
        "candidates": cand,
        "xs": xs, "ys": ys, "zs": zs,
        "features": np.asarray(feats),
        "detected": det,
        "neg_coords": [],
        "new_coords": [],
        "acc_coords": [], 
        "neg_feats": [],
        "pos_feats": [],
        "corrected": False,
        "use_for_training": False,
    }
    save_original_pos(det, record["output"], p["factor_bin"])
    return record #img and filt are freed here

def correct_tomogram(record, model_data):
    p = model_data["params"]
    print("\n CORRECTING", record["name"], flush=True)
    img, filt, mesh, lim = load_tomogram(record["path"], p)
    del mesh

    show_selected.show_selected(micrograph=img, detected_coordinates=record["detected"], patch_rad=p["patch_rad"], contrast_limits=lim)
    neg_c, pos_n, acc = user_corrections(micrograph=img, detected_coordinates=record["detected"], patch_rad=p["patch_rad"], z=p["z"], contrast_limits=lim)

    used = {(c.x, c.y, c.z) for c in record["acc_coords"] + record["new_coords"]}
    acc = [c for c in acc if (c.x, c.y, c.z) not in used][:p["max_accepted"]]
    print("FALSE POSITIVES:", len(neg_c), " ADDED:", len(pos_n), " ACCEPTED POSITIVES:", len(acc), flush=True)

    def features_of(coords): 
        return np.asarray(datasetBuild.candidate_features(img, coords, filt, model_data["models"], model_data["flat_eigen"], patch_rad=p["patch_rad"], Ni=p["Ni"], L=p["L"], output_shape=p["output_shape"], mask=model_data["mask"], thetas=p["thetas"], phis=p["phis"]))

    if len(neg_c) > 0:
        record["neg_coords"] += neg_c
        record["neg_feats"].append(features_of(neg_c))
    if len(pos_n) > 0:
        record["new_coords"] += pos_n
        record["pos_feats"].append(features_of(pos_n))
    if len(acc) > 0:
        record["acc_coords"] += acc
        record["pos_feats"].append(features_of(acc))
    record["corrected"] = True

def step2_correct(records, model_data):
    print("\n #   TOMOGRAM            DETECTED   CORRECTED   TRAINING", flush=True)
    for i, r in enumerate(records):
        print(f"{i:2d}   {r['name']:24s}  {len(r['detected']):8d}   {'yes' if r['corrected'] else '-':9s}   {'yes' if r['use_for_training'] else '-'}", flush=True)

    corrected_now = []
    for i, r in enumerate(records):
        answer = input(f"\nCorrect {r['name']} ({len(r['detected'])} detected)? (y/n): ")
        if answer.strip().lower() not in ("y", "yes"):
            continue 
        correct_tomogram(r, model_data)
        answer = input(f"Use the corrections of {r['name']} for training? (y/n): ")
        r["use_for_training"] = answer.strip().lower() in ("y", "yes")
        corrected_now.append(i)

    return corrected_now