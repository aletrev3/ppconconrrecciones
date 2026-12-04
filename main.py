"""
IMPORTS
****************
libraries:
"""
import os
import s2fft
import argparse

"""
****************
files:
"""
from step1_train import step1_train
from step2_correct import predict_tomogram, step2_correct
from step3_retrain import step3_retrain, show_record
from trained_svm_model import save_model, load_model

parser = argparse.ArgumentParser()
parser.add_argument("-i", "--input", default=None, help="TRAINING TOMOGRAM 1")
parser.add_argument("--model", default=None, help="TRAINED MODEL FILE (.pkl)")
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
parser.add_argument("--only_predict", action="store_true", help="ONLY APPLY THE MODEL TO THE -a TOMOGRAMS AND SHOW THEM (no corrections, no retraining)")


output_shape = (16, 48, 96) 
L = 16 #angular freq
z = 10 #z slide

thetas = s2fft.sampling.s2_samples.thetas(L, sampling="mw") 
phis = s2fft.sampling.s2_samples.phis_equiang(L, sampling="mw") 

def main(filename, batch, params, model_path=None, only_predict = False):
    """
    STEP 1 (cli 1): first training and first prediction -> the model is saved
    or, if --model is given (command 2): the trained model is loaded
    """
    records = []
    if filename is not None:
        model_data, record_train = step1_train(filename, params)
        save_model(model_data, "svm_model.pkl")
        records.append(record_train)
    else:
        model_data = load_model(model_path)
        for k in ("threshold", "max_accepted", "proc_prec", "max_candidates"): 
            model_data["params"][k] = params[k]

    if len(batch) == 0:
        return #only training (command 1)

    """
    STEP 2 + 3 (cli 2): predictions on the new tomograms -> corrections -> retraining, as many rounds as wanted
    """
    for path in batch:
        if filename is not None and os.path.abspath(path) == os.path.abspath(filename):
            continue
        records.append(predict_tomogram(path, model_data))

    if only_predict: #only apply the model: show each tomogram with its detections and finish
        for r in records:
            show_record(r, model_data["params"])
        return

    while True:
        corrected_now = step2_correct(records, model_data)
        if len(corrected_now) == 0:
            break
        step3_retrain(records, model_data)
        answer = input("\nAnother round of corrections? (y/n): ")
        if answer.strip().lower() not in ("y", "yes", "s", "si"):
            break

    save_model(model_data, "svm_model_updated.pkl") 

if __name__ == "__main__":
    args = parser.parse_args()
    if args.input is None and args.model is None:
        parser.error("give a training tomogram (-i) or a trained model (--model)")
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
    

    params = {
        "factor_bin": factor_bin, "patch_rad": patch_rad, "center": center,
        "threshold": threshold, "number_select": number_select,
        "Nh": Nh, "DR": DR, "delR": delR, "Ni": Ni,
        "proc_prec": proc_prec, "max_candidates": max_candidates, "max_accepted": max_accepted,
        "output_shape": output_shape, "L": L, "z": z, "thetas": thetas, "phis": phis,
        
    }
    main(args.input, args.batch, params, args.model, args.only_predict)