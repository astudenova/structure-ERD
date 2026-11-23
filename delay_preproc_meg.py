import os
from tools_general import load_json

base_dir = load_json('dirs_files.json',os.getcwd())['delay_base_dir']
ids = load_json('delay_ids.json',os.getcwd())

step = 8

if step == 1:
    for subj in ids:
        print(subj)
        os.system(f"python delay_preproc_meg_1subj.py {subj}")

if step == 2:
    for subj in ids:
        print(subj)
        os.system(f"python delay_meg_forward_1subj.py {subj}")

if step == 3:
    os.system(f"python delay_aud_alpha_peaks.py")
    os.system(f"python delay_vis_alpha_peaks.py")

if step == 4:
    os.system(f"python delay_aud_alpha_envelope_sensor.py")
    os.system(f"python delay_vis_alpha_envelope_sensor.py")

if step == 5:
    for subj in ids:
        print(subj)
        os.system(f"python delay_meg_source_1subj.py {subj}")

if step == 6:
    for subj in ids:
        print(subj)
        os.system(f"python delay_JBA_1subj.py {subj}")

if step == 7:
    for subj in ids:
        print(subj)
        os.system(f"python delay_ROI_1subj.py {subj}")


if step == 8:
    for subj in ids:
        print(subj)
        os.system(f"python delay_mpm_tracts_1subj.py {subj}")

