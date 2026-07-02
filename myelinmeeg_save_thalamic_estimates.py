"""
Extract volumetric and quantitative MRI measurements from MASSP segmentations.

For each subject and structure, the script:

1. Loads MASSP segmentation label maps and probability maps.
2. Computes anatomical volume from voxel counts and voxel dimensions.
3. Computes probability-weighted mean quantitative MRI values using:
   - R1 maps
   - R2* maps
   - MT saturation maps
   - B1 maps
4. Saves hemisphere-specific results as JSON files.


Outputs:
    myelinmeg_tha_vol.json
    myelinmeg_tha_myelinR1.json
    myelinmeg_tha_myelinR2s.json
    myelinmeg_tha_myelinMT.json
    myelinmeg_tha_B1.json

    myelinmeg_lgn_vol.json
    myelinmeg_lgn_myelinR1.json
    myelinmeg_lgn_myelinR2s.json
    myelinmeg_lgn_myelinMT.json
    myelinmeg_lgn_B1.json

    myelinmeg_mgn_vol.json
    myelinmeg_mgn_myelinR1.json
    myelinmeg_mgn_myelinR2s.json
    myelinmeg_mgn_myelinMT.json
    myelinmeg_mgn_B1.json

"""
import os
import nibabel as nib
import numpy as np
import pandas as pd
from tools_general import save_json, load_json

DIRS = load_json('dirs_files.json',os.getcwd())
base_dir = DIRS["myelinmeeg_base_dir"]
ids = pd.read_csv(os.path.join(base_dir, 'participants.tsv'), sep='\t')['participant_id'].to_numpy()
massp_dir = os.path.join(base_dir, 'derivatives', 'massp')
label_ext = '_ses-01_R1map_brain_massp_2p0mni_massp-label.nii'
label_def_ext = '_ses-01_R1map_brain_massp_2p0mni_massp-label_def-img.nii'


def extract_volume_massp(filepath, hemi, scstruct='tha'):
    if scstruct == 'tha':
        idx = 13 if hemi == 'lh' else 14
    elif scstruct == 'lgn':
        idx = 60 if hemi == 'lh' else 61
    elif scstruct == 'mgn':
        idx = 62 if hemi == 'lh' else 63
    else:
        print('not a known structure')
    # Load the NIfTI image
    img = nib.load(filepath)
    data = img.get_fdata()

    header = img.header
    voxel_dims = header.get_zooms()[:3]
    voxel_volume = np.prod(voxel_dims)
    voxel_count = np.sum(data == idx)

    return voxel_count * voxel_volume


def extract_myelin_massp(filepath, mpmpath, hemi, scstruct='tha'):
    if scstruct == 'tha':
        idx = 13 if hemi == 'lh' else 14
    elif scstruct == 'lgn':
        idx = 60 if hemi == 'lh' else 61
    elif scstruct == 'mgn':
        idx = 62 if hemi == 'lh' else 63
    else:
        print('not a known structure')
    # Load the NIfTI image
    img = nib.load(filepath)
    data = img.get_fdata()
    probapath = filepath.replace('label','proba')
    img = nib.load(probapath)
    data_proba = img.get_fdata()
    img = nib.load(mpmpath)
    data_mpm = img.get_fdata()
    mask = data == idx
    myelincount = np.nansum(data_proba[mask]*data_mpm[mask])/np.nansum(data_proba[mask])
    return myelincount


tha_lh_vol_massp = {subj:extract_volume_massp(
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+label_def_ext),
    'lh') for subj in ids}
tha_rh_vol_massp = {subj:extract_volume_massp(
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+label_def_ext),
    'rh') for subj in ids}

tha_lh_myR1_massp = {subj:extract_myelin_massp(
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+label_ext),
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+'_ses-01_R1map_brain_def-img.nii'),
    'lh') for subj in ids}
tha_rh_myR1_massp = {subj:extract_myelin_massp(
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+label_ext),
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+'_ses-01_R1map_brain_def-img.nii'),
    'rh') for subj in ids}
tha_lh_myR2s_massp = {subj:extract_myelin_massp(
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+label_ext),
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+'_ses-01_R2smap_brain_def-img.nii'),
    'lh') for subj in ids}
tha_rh_myR2s_massp = {subj:extract_myelin_massp(
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+label_ext),
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+'_ses-01_R2smap_brain_def-img.nii'),
    'rh') for subj in ids}
tha_lh_myMT_massp = {subj:extract_myelin_massp(
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+label_ext),
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+'_ses-01_MTsat_brain_def-img.nii'),
    'lh') for subj in ids}
tha_rh_myMT_massp = {subj:extract_myelin_massp(
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+label_ext),
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+'_ses-01_MTsat_brain_def-img.nii'),
    'rh') for subj in ids}

b1_lh_massp = {subj: extract_myelin_massp(
    os.path.join(massp_dir, subj, 'ses-01', 'anat', subj + label_def_ext),
    os.path.join(massp_dir, subj, 'ses-01', 'anat', subj + '_ses-01_acq-tr2_echo-2_TB1AFI_B1map_canonical.nii'),
    'lh') for subj in ids}
b1_rh_massp = {subj: extract_myelin_massp(
    os.path.join(massp_dir, subj, 'ses-01', 'anat', subj + label_def_ext),
    os.path.join(massp_dir, subj, 'ses-01', 'anat', subj + '_ses-01_acq-tr2_echo-2_TB1AFI_B1map_canonical.nii'),
   'rh') for subj in ids}


save_json('myelinmeg_tha_vol.json',os.getcwd(),{'lh':tha_lh_vol_massp,'rh':tha_rh_vol_massp})
save_json('myelinmeg_tha_myelinR1.json',os.getcwd(),{'lh':tha_lh_myR1_massp,'rh':tha_rh_myR1_massp})
save_json('myelinmeg_tha_myelinR2s.json',os.getcwd(),{'lh':tha_lh_myR2s_massp,'rh':tha_rh_myR2s_massp})
save_json('myelinmeg_tha_myelinMT.json',os.getcwd(),{'lh':tha_lh_myMT_massp,'rh':tha_rh_myMT_massp})
save_json('myelinmeg_tha_B1.json',os.getcwd(),{'lh':b1_lh_massp,'rh':b1_rh_massp})


lgn_lh_vol_massp = {subj:extract_volume_massp(
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+label_def_ext),
    'lh',scstruct='lgn') for subj in ids}
lgn_rh_vol_massp = {subj:extract_volume_massp(
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+label_def_ext),
    'rh',scstruct='lgn') for subj in ids}

lgn_lh_myR1_massp = {subj:extract_myelin_massp(
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+label_ext),
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+'_ses-01_R1map_brain_def-img.nii'),
    'lh',scstruct='lgn') for subj in ids}
lgn_rh_myR1_massp = {subj:extract_myelin_massp(
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+label_ext),
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+'_ses-01_R1map_brain_def-img.nii'),
    'rh',scstruct='lgn') for subj in ids}
lgn_lh_myR2s_massp = {subj:extract_myelin_massp(
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+label_ext),
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+'_ses-01_R2smap_brain_def-img.nii'),
    'lh',scstruct='lgn') for subj in ids}
lgn_rh_myR2s_massp = {subj:extract_myelin_massp(
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+label_ext),
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+'_ses-01_R2smap_brain_def-img.nii'),
    'rh',scstruct='lgn') for subj in ids}
lgn_lh_myMT_massp = {subj:extract_myelin_massp(
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+label_ext),
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+'_ses-01_MTsat_brain_def-img.nii'),
    'lh',scstruct='lgn') for subj in ids}
lgn_rh_myMT_massp = {subj:extract_myelin_massp(
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+label_ext),
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+'_ses-01_MTsat_brain_def-img.nii'),
    'rh',scstruct='lgn') for subj in ids}

b1_lh_massp = {subj: extract_myelin_massp(
    os.path.join(massp_dir, subj, 'ses-01', 'anat', subj + label_def_ext),
    os.path.join(massp_dir, subj, 'ses-01', 'anat', subj + '_ses-01_acq-tr2_echo-2_TB1AFI_B1map_canonical.nii'),
    'lh',scstruct='lgn') for subj in ids}
b1_rh_massp = {subj: extract_myelin_massp(
    os.path.join(massp_dir, subj, 'ses-01', 'anat', subj + label_def_ext),
    os.path.join(massp_dir, subj, 'ses-01', 'anat', subj + '_ses-01_acq-tr2_echo-2_TB1AFI_B1map_canonical.nii'),
   'rh',scstruct='lgn') for subj in ids}


save_json('myelinmeg_lgn_vol.json',os.getcwd(),{'lh':lgn_lh_vol_massp,'rh':lgn_rh_vol_massp})
save_json('myelinmeg_lgn_myelinR1.json',os.getcwd(),{'lh':lgn_lh_myR1_massp,'rh':lgn_rh_myR1_massp})
save_json('myelinmeg_lgn_myelinR2s.json',os.getcwd(),{'lh':lgn_lh_myR2s_massp,'rh':lgn_rh_myR2s_massp})
save_json('myelinmeg_lgn_myelinMT.json',os.getcwd(),{'lh':lgn_lh_myMT_massp,'rh':lgn_rh_myMT_massp})
save_json('myelinmeg_lgn_B1.json',os.getcwd(),{'lh':b1_lh_massp,'rh':b1_rh_massp})


mgn_lh_vol_massp = {subj:extract_volume_massp(
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+label_def_ext),
    'lh',scstruct='mgn') for subj in ids}
mgn_rh_vol_massp = {subj:extract_volume_massp(
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+label_def_ext),
    'rh',scstruct='mgn') for subj in ids}

mgn_lh_myR1_massp = {subj:extract_myelin_massp(
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+label_ext),
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+'_ses-01_R1map_brain_def-img.nii'),
    'lh',scstruct='mgn') for subj in ids}
mgn_rh_myR1_massp = {subj:extract_myelin_massp(
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+label_ext),
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+'_ses-01_R1map_brain_def-img.nii'),
    'rh',scstruct='mgn') for subj in ids}
mgn_lh_myR2s_massp = {subj:extract_myelin_massp(
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+label_ext),
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+'_ses-01_R2smap_brain_def-img.nii'),
    'lh',scstruct='mgn') for subj in ids}
mgn_rh_myR2s_massp = {subj:extract_myelin_massp(
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+label_ext),
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+'_ses-01_R2smap_brain_def-img.nii'),
    'rh',scstruct='mgn') for subj in ids}
mgn_lh_myMT_massp = {subj:extract_myelin_massp(
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+label_ext),
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+'_ses-01_MTsat_brain_def-img.nii'),
    'lh',scstruct='mgn') for subj in ids}
mgn_rh_myMT_massp = {subj:extract_myelin_massp(
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+label_ext),
                os.path.join(massp_dir, subj, 'ses-01', 'anat', subj+'_ses-01_MTsat_brain_def-img.nii'),
    'rh',scstruct='mgn') for subj in ids}

b1_lh_massp = {subj: extract_myelin_massp(
    os.path.join(massp_dir, subj, 'ses-01', 'anat', subj + label_def_ext),
    os.path.join(massp_dir, subj, 'ses-01', 'anat', subj + '_ses-01_acq-tr2_echo-2_TB1AFI_B1map_canonical.nii'),
    'lh',scstruct='mgn') for subj in ids}
b1_rh_massp = {subj: extract_myelin_massp(
    os.path.join(massp_dir, subj, 'ses-01', 'anat', subj + label_def_ext),
    os.path.join(massp_dir, subj, 'ses-01', 'anat', subj + '_ses-01_acq-tr2_echo-2_TB1AFI_B1map_canonical.nii'),
   'rh',scstruct='mgn') for subj in ids}


save_json('myelinmeg_mgn_vol.json',os.getcwd(),{'lh':mgn_lh_vol_massp,'rh':mgn_rh_vol_massp})
save_json('myelinmeg_mgn_myelinR1.json',os.getcwd(),{'lh':mgn_lh_myR1_massp,'rh':mgn_rh_myR1_massp})
save_json('myelinmeg_mgn_myelinR2s.json',os.getcwd(),{'lh':mgn_lh_myR2s_massp,'rh':mgn_rh_myR2s_massp})
save_json('myelinmeg_mgn_myelinMT.json',os.getcwd(),{'lh':mgn_lh_myMT_massp,'rh':mgn_rh_myMT_massp})
save_json('myelinmeg_mgn_B1.json',os.getcwd(),{'lh':b1_lh_massp,'rh':b1_rh_massp})
