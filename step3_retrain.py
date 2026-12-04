"""
RETRAINING WITH THE SELECTED AND LABELED FROM STEP 2 AND STEP 1
PREDICT AGAIN FOR ALL TOMOGRAMS AS MANY TIMES AS THE USER WANTS 
ONE BY ONE IS OPTIONAL
"""

import numpy as np

from datasetbuild import datasetBuild
from detection import ParticleDetection
from supportvector import SVMtraining
from binning import save_original_pos, read_binned
import show_selected

def retrain(records, model_data):
    pos_blocks = [np.asarray(model_data["pos"])]
    neg_blocks = [np.asarray(model_data["neg"])]
    for r in records:
            pos_blocks += r["pos_feats"]
            neg_blocks += r["neg_feats"]
    pos_total = np.concatenate(pos_blocks)
    neg_total = np.concatenate(neg_blocks)
    print("TRAINING WITH", len(pos_total), "POSITIVES AND", len(neg_total), "NEGATIVES", flush=True)

    X = datasetBuild.Stack(negativos=neg_total, positivos=pos_total)
    y = datasetBuild.Labeling(n_pos=pos_total.shape[0], n_neg=neg_total.shape[0])
    X_norm, X_min, X_max = datasetBuild.Normalization(X=X, y=y)
    model_data["model"] = SVMtraining(X_norm=np.asarray(X_norm), y=np.asarray(y))
    model_data["X_min"], model_data["X_max"] = X_min, X_max

def apply_corrections(detected, record, patch_rad):
    fixed = record["neg_coords"] + record["new_coords"]
    if len(fixed) > 0:
        pts = np.array([(c.x, c.y, c.z) for c in fixed], dtype=float)
        detected = [d for d in detected
                    if np.linalg.norm(pts - np.array([d.x, d.y, d.z], dtype=float), axis=1).min() > patch_rad]
    return detected + record["new_coords"]

def show_record(r, p):
    img = read_binned(r["path"], factor=p["factor_bin"])
    img = (img - img.mean()) / img.std()
    slice_z = img[img.shape[0] // 2]
    lim = (float(slice_z.min()), float(slice_z.max()))
    show_selected.show_selected(micrograph=img, detected_coordinates=r["detected"], patch_rad=p["patch_rad"], contrast_limits=lim)

def repredict(records, model_data):
    p = model_data["params"]
    for r in records:
        _, det = ParticleDetection.predictions(model_data["model"], r["features"], model_data["X_min"], model_data["X_max"], r["xs"], r["ys"], r["zs"], threshold=p["threshold"], patch_rad=p["patch_rad"])
        r["detected"] = apply_corrections(det, r, p["patch_rad"])
        save_original_pos(r["detected"], r["output"], p["factor_bin"])
        print(f"{r['name']}: {len(det)} detected by the SVM -> {len(r['detected'])} after the user corrections", flush=True)
        show_record(r, p)


def step3_retrain(records, model_data):
    retrain(records, model_data)
    repredict(records, model_data)