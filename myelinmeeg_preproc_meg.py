import os
import pandas as pd
from tools_general import load_json

DIRS = load_json('dirs_files.json',os.getcwd())
base_dir = DIRS["myelinmeeg_base_dir"]
ids = pd.read_csv(os.path.join(base_dir, 'participants.tsv'), sep='\t')['participant_id'].to_numpy()

step = 8

if step == 1:
    # basic preprocessing
    for subj in ids:
        print(subj)
        os.system(f"python myelinmeeg_preproc_meg_1subj.py my{subj[-2:]}a")

if step == 2:
    # forward computation, requires mpm freesurfer preprocessed
    for subj in ids:
        print(subj)
        os.system(f"python myelinmeeg_meg_forward_1subj.py my{subj[-2:]}a")

if step == 3:
    os.system(f"python myelinmeeg_mov_alpha_peaks.py")
    os.system(f"python myelinmeeg_mns_alpha_peaks.py")

if step == 4:
    os.system(f"python myelinmeeg_mov_alpha_envelope_sensor.py")
    os.system(f"python myelinmeeg_mns_alpha_envelope_sensor.py")

if step == 5:
    # source space
    for subj in ids:
        print(subj)
        os.system(f"python myelinmeeg_meg_source_1subj.py my{subj[-2:]}a")

if step == 6:
    # parcellate
    for subj in ids:
        print(subj)
        os.system(f"python myelinmeeg_JBA_1subj.py my{subj[-2:]}a")

if step == 7:
    # parcellate data driven ROI
    for subj in ids:
        print(subj)
        os.system(f"python myelinmeeg_ROI_1subj.py my{subj[-2:]}a")


if step == 8:
    # parcellate data driven ROI
    for subj in ids:
        print(subj)
        os.system(f"python myelinmeeg_mpm_tracts_1subj.py my{subj[-2:]}a")
