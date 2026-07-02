import os
import shutil
import pandas as pd

from tools_general import load_json

DIRS = load_json('dirs_files.json',os.getcwd())
base_dir = DIRS["myelinmeeg_base_dir"]
ids = pd.read_csv(os.path.join(base_dir, 'participants.tsv'), sep='\t')['participant_id'].to_numpy()

step = 10

if step == 1:
    # open matlab, change Java heap size to 30000 and run this
    matlab_dir = DIRS["7T_matlab"]
    for subj in ids:
        print('denoising')
        print(subj)
        os.system(
            f"matlab -nodisplay -nosplash -r \"addpath('{matlab_dir}'); denoising('{subj}'); exit\"")

if step == 2:
    # Copy folders from bids/subj/ses-01/anat/Results to bids/derivatives/denoising/subj/ses-01/anat
    for subj in ids:
        source_dir = os.path.join(base_dir, subj, 'ses-01', 'anat', 'Results')
        target_dir = os.path.join(base_dir, 'derivatives', 'denoising', subj, 'ses-01', 'anat')

        if not os.path.exists(target_dir):
            os.makedirs(target_dir)  # Create target directory if it doesn't exist

        # Move files from source_dir to target_dir
        for filename in os.listdir(source_dir):
            source_path = os.path.join(source_dir, filename)
            target_path = os.path.join(target_dir, filename)

            if os.path.isdir(source_path):  # Move subdirectories
                shutil.move(source_path, target_path)
                print(f"Moved directory: {source_path} -> {target_path}")
            else:  # Move files
                if filename.startswith('LcpcaDenoised_'):
                    base_name, ext = os.path.splitext(filename)
                    new_name = base_name[len('LcpcaDenoised_'):] + '_denoised' + ext
                    target_path = os.path.join(target_dir, new_name)
                shutil.move(source_path, target_path)
                print(f"Moved file: {source_path} -> {target_path}")

        # Remove the now-empty source_dir
        os.rmdir(source_dir)  # This will only succeed if the directory is empty
        print(f"Removed empty directory: {source_dir}")

if step == 3:
    # Compute mpms
    matlab_dir = DIRS["7T_matlab"]
    for subj in ids:
        print('mpm computation')
        print(subj)
        os.system(
            f"matlab -nodisplay -nosplash -r \"addpath('{matlab_dir}'); create_mpms('{subj}'); exit\"")

if step == 4:
    # Copy folders from bids/derivatives/denoising/subj/ses-01/anat to bids/derivatives/mpm/subj/ses-01/anat
    folders_to_copy = ["B1mapCalc", "MPMCalc", "Results", "RFsensCalc"]
    renaming_maps = {'RFSC_R1': '_R1map', 'RFSC_R2s': '_R2smap', 'RFSC_PD': '_PDmap', 'RFSC_MT': '_MTsat'}
    for subj in ids:
        source_dir = os.path.join(base_dir, 'derivatives', 'denoising', subj, 'ses-01', 'anat')
        target_dir = os.path.join(base_dir, 'derivatives', 'mpm', subj, 'ses-01', 'anat')

        if not os.path.exists(target_dir):
            os.makedirs(target_dir)  # Create target directory if it doesn't exist

        # Move files from source_dir to target_dir
        for filename in os.listdir(source_dir):
            if os.path.isdir(os.path.join(source_dir, filename)):  # Move subdirectories
                if filename in folders_to_copy:
                    shutil.move(os.path.join(source_dir, filename), os.path.join(target_dir, filename))
                    print(
                        f"Moved directory: {os.path.join(source_dir, filename)} -> {os.path.join(target_dir, filename)}")
                # copy from results to main dir
                if filename == "Results":
                    for file in os.listdir(os.path.join(target_dir, filename)):
                        shutil.move(os.path.join(os.path.join(target_dir, filename), file),os.path.join(target_dir, file))
                        print(
                            f"Moved directory: {os.path.join(os.path.join(target_dir, filename), file)} -> {os.path.join(target_dir, file)}")
                    # Remove the now-empty Results dir
                    os.rmdir(os.path.join(target_dir, filename))  # This will only succeed if the directory is empty
                    print(f"Removed empty directory: {os.path.join(target_dir, filename)}")

        # remane maps
        for filename in os.listdir(target_dir):
            for key, name in renaming_maps.items():
                if key in filename:
                    base_name, ext = os.path.splitext(filename)
                    new_name = subj+'_ses-01'+name + ext
                    shutil.move(os.path.join(target_dir, filename), os.path.join(target_dir, new_name))
                    print(f"Moved file: {os.path.join(target_dir, filename)} -> {os.path.join(target_dir, new_name)}")

if step == 5:
    # segment synthetic image derived from R1 and PD
    for subj in ids:
        print(subj)
        os.system(f"python myelinmeeg_mpm_1mm_fspreproc_1subj.py my{subj[-2:]}a")

if step == 6:
    # preprocess MP2RAGE
    for subj in ids:
        print(subj)
        os.system(f"python myelinmeeg_mp2rage_fspreproc_1subj.py my{subj[-2:]}a")

if step == 7:
    # coregister MP2RAGE to MPM
    for subj in ids:
        print(subj)
        os.system(f"python myelinmeeg_mp2rage_mpm_coreg_1subj.py my{subj[-2:]}a")

if step == 8:
    # create volumetric surfaces
    for subj in ids:
        print(subj)
        os.system(f"python myelinmeeg_create_vol_surf_1subj.py my{subj[-2:]}a")

if step == 9:
    # generate components
    os.system(f"python myelinmeeg_mpm_comps.py")

if step == 10:
    # Compute massp
    for subj in ids:
        os.system(f"python myelinmeeg_massp_1subj.py {subj}")

if step == 11:
    # save outputs after massp
    os.system(f"python myelinmeeg_save_thalamic_estimates.py")
