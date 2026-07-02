import os
import shutil
import pandas as pd
from tools_general import load_json

DIRS = load_json('dirs_files.json',os.getcwd())
base_dir = DIRS['delay_base_dir']
ids = load_json('delay_ids.json',os.getcwd())

step = 9

if step == 1:
    matlab_dir = DIRS["3T_matlab"]
    # open matlab, change Java heap size to 30000 and run this
    for subj in ids:
        print('denoising')
        print(subj)
        os.system(
            f"matlab -nodisplay -nosplash -r \"addpath('{matlab_dir}'); denoising('{subj}'); exit\"")

if step == 2:
    # Copy folders from bids/subj/ses-01/anat/Results to bids/derivatives/denoising/subj/ses-01/anat
    for subj in ids:
        source_dir = os.path.join(base_dir, 'rawdata', subj, 'anat', 'Results')
        target_dir = os.path.join(base_dir, 'derivatives', 'denoising', subj, 'anat')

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
    matlab_dir = DIRS["3T_matlab"]
    # Compute mpms
    for subj in ids:
        print('mpm computation')
        print(subj)
        os.system(
            f"matlab -nodisplay -nosplash -r \"addpath('{matlab_dir}'); create_mpms('{subj}'); exit\"")

if step == 4:
    # Copy folders from derivatives/denoising/subj/anat to derivatives/mpm/subj/anat
    folders_to_copy = ["B1mapCalc", "MPMCalc", "Results", "RFsensCalc"]
    renaming_maps = {'RFSC_R1': '_R1map', 'RFSC_R2s': '_R2smap', 'RFSC_PD': '_PDmap', 'RFSC_MT': '_MTsat'}
    for subj in ids:
        source_dir = os.path.join(base_dir, 'derivatives', 'denoising', subj, 'anat')
        target_dir = os.path.join(base_dir, 'derivatives', 'mpm', subj, 'anat')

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
                    new_name = subj+'_'+name + ext
                    shutil.move(os.path.join(target_dir, filename), os.path.join(target_dir, new_name))
                    print(f"Moved file: {os.path.join(target_dir, filename)} -> {os.path.join(target_dir, new_name)}")

if step == 5:
    # segment synthetic image derived from R1 and PD
    for subj in ids:
        print(subj)
        os.system(f"python delay_mpm_1mm_fspreproc_1subj.py de{subj[-2:]}a")

if step == 6:
    # create volumetric surfaces
    for subj in ids:
        print(subj)
        os.system(f"python delay_create_vol_surf_1subj.py {subj}")

if step == 7:
    # copy files for source reconstruction of meg
    base_dir = os.path.join(base_dir,'derivatives')
    source_dir = DIRS["delay_mprage"]
    id_table = pd.read_csv(os.path.join(base_dir, 'id_table.tsv'), sep='\t')

    for subj in ids:
        id = id_table.loc[id_table['BIDS_id'] == int(subj[4:]), 'meg_id'].values[0]
        source_folder_name = id[:-1]
        target_subpath = subj

        src_path = os.path.join(source_dir, source_folder_name)
        dst_path = os.path.join(base_dir, 'mprage', target_subpath, 'freesurfer')

        if not os.path.exists(src_path):
            print(f"Source folder {src_path} does not exist, skipping...")
            continue

        # Create target directory if it doesn't exist
        os.makedirs(dst_path, exist_ok=True)

        # Copy entire folder contents from src_path to dst_path
        for item in os.listdir(src_path):
            s = os.path.join(src_path, item)
            d = os.path.join(dst_path, item)
            if os.path.isdir(s):
                shutil.copytree(s, d, dirs_exist_ok=True)
            else:
                shutil.copy2(s, d)

        print(f"Copied {source_folder_name} to {target_subpath}")

        # create sim link
        try:
            os.symlink(DIRS["fsaverage_dir"], os.path.join(base_dir, 'mprage', target_subpath,'fsaverage'))
        except:
            print('link to fsaverage already exists')

if step == 8:
    # FA components
    os.system(f"python delay_mpm_comps.py")

if step == 9:
    # Compute massp
    for subj in ids:
        os.system(f"python delay_massp_1subj.py {subj}")

if step == 10:
    # save outputs after massp
    os.system(f"python delay_save_thalamic_estimates.py")
