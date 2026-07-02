"""
MP2RAGE preprocessing and FreeSurfer surface reconstruction pipeline.

Processing steps
----------------
1. Remove MP2RAGE background noise using robust image combination.
2. Perform bias-field correction and intensity thresholding.
3. Run FreeSurfer autorecon1 without skull stripping.
4. Generate a skull-stripping mask from the INV2 image using SPM12.
5. Apply the skull-stripping mask to create FreeSurfer brain masks.
6. Complete FreeSurfer autorecon2 and autorecon3 processing.
7. Smooth white and pial cortical surfaces.
8. Recompute curvature, thickness, and ribbon files after smoothing.
9. Compute local gyrification index (LGI) maps.
10. Export vertex-wise LGI values as NumPy arrays.

Input
-----
The script expects raw MP2RAGE images organized according to the
MyelinMEG directory structure:

    sub-XXX/
        ses-01/
            anat/
                *_UNIT1.nii
                *_inv-1_MP2RAGE.nii
                *_inv-2_MP2RAGE.nii

Configuration parameters and software locations are read from
'dirs_files.json'.

Output
------
Outputs are written to:

    derivatives/mp2rage_preproc/<subject>/ses-01/anat/

including:
    - bias-corrected anatomical images
    - FreeSurfer reconstruction
    - smoothed cortical surfaces
    - cortical thickness maps
    - ribbon masks
    - curvature measures
    - local gyrification index (LGI) maps
    - vertex-wise LGI NumPy arrays

Notes
-----
The code is adapted from FmriTools by Daniel Haenelt
https://github.com/haenelt/FmriTools/blob/release-1.0.0/scripts/segmentation/segmentation.py

"""

# to launch use FREESURFER AFNI MATLAB and usual python environment

import os
import shutil
import sys

import numpy as np
from fmri_tools.segmentation.get_ribbon_fsurf import get_ribbon_fsurf
from fmri_tools.segmentation.get_thickness_fsurf import get_thickness_fsurf
from fmri_tools.segmentation.robust_combination import robust_combination
from fmri_tools.surface.get_curvature import get_curvature
from fmri_tools.surface.smooth_surface import smooth_surface
from nipype.interfaces.freesurfer import ApplyVolTransform
from fmri_tools.utils.volume_threshold import volume_threshold
from fmri_tools.utils.multiply_images import multiply_images
from tools_general import load_json

pathEXPERT = os.getcwd()
DIRS = load_json('dirs_files.json',os.getcwd())
base_dir = DIRS["myelinmeeg_base_dir"]


def background_noise(subj, base_dir):
    # flat image background denoising
    # save new UNI image in derivative directory
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'mp2rage_preproc', subj, 'ses-01', 'anat')
    if not os.path.exists(derivatives_dir):
        os.makedirs(derivatives_dir)  # Create target directory if it doesn't exist
    path_bias = os.path.join(derivatives_dir, 'bias')
    if not os.path.exists(path_bias):
        os.makedirs(path_bias)  # Create target directory if it doesn't exist
    # background noise removal
    fileUNI = os.path.join(base_dir, subj, 'ses-01', 'anat', subj + '_ses-01_acq-IMG_UNIT1.nii')
    fileINV2 = os.path.join(base_dir, subj, 'ses-01', 'anat', subj + '_ses-01_inv-2_MP2RAGE.nii')
    fileINV1 = os.path.join(base_dir, subj, 'ses-01', 'anat', subj + '_ses-01_inv-1_MP2RAGE.nii')
    print("Background noise removal")
    robust_combination(fileUNI, fileINV1, fileINV2, 8, path_bias)



def bias_field_correction(subj, base_dir):
    # bias field correction of the flat image
    # and volume thresholding
    # computes thresholded file with m added to filename
    spm_dir = DIRS["SPM_dir"]
    fmri_tools = DIRS["fmri_toolbox"]
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'mp2rage_preproc', subj, 'ses-01', 'anat')
    path_bias = os.path.join(derivatives_dir, 'bias')
    fileUNIn = os.path.join(path_bias, 'n'+subj + '_ses-01_acq-IMG_UNIT1.nii')
    # bias field correction
    print("Bias field correction")
    os.system(
        f"matlab -nodisplay -nosplash -r \"addpath('{spm_dir}'); addpath('{fmri_tools}'); ft_bias_field_correction('{fileUNIn}','{spm_dir}'); exit\"")

    # volume threshold
    print("Volume threshold")
    volume_threshold(os.path.join(path_bias, "m" + os.path.basename(fileUNIn)), "", 4095)


def autorecon1_no_skullstrip(subj, base_dir):
    # recon1 without skullstripping
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'mp2rage_preproc', subj, 'ses-01', 'anat')
    path_bias = os.path.join(derivatives_dir, 'bias')
    fileUNInm = os.path.join(path_bias, 'mn' + subj + '_ses-01_acq-IMG_UNIT1.nii')
    # autorecon1 without skullstrip removal
    print("Autorecon1")
    os.system("recon-all" +
              " -i " + os.path.join(path_bias, os.path.basename(fileUNInm)) +
              " -hires" +
              " -autorecon1" +
              " -noskullstrip" +
              " -sd " + derivatives_dir +
              " -s " + 'freesurfer' +
              " -parallel")


def skullstrip(subj, base_dir):
    # compute skullstrip mask (inv2) with SPM
    spm_dir = DIRS["SPM_dir"]
    fmri_tools = DIRS["fmri_toolbox"]
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'mp2rage_preproc', subj, 'ses-01', 'anat')
    path_bias = os.path.join(derivatives_dir, 'bias')
    fileINV2 = os.path.join(base_dir, subj, 'ses-01', 'anat', subj + '_ses-01_inv-2_MP2RAGE.nii')
    # skullstrip anatomy
    print("Skullstrip INV2")
    os.system(
        f"matlab -nodisplay -nosplash -r \"addpath('{spm_dir}'); addpath('{fmri_tools}'); ft_skullstrip_spm12('{fileINV2}','{path_bias}','{spm_dir}'); exit\"")

    # bring skullstrip_mask in conformed space (mri_vol2vol, NN)
    transmask = ApplyVolTransform()
    transmask.inputs.source_file = os.path.join(os.path.join(path_bias, "skull"), 'skullstrip_mask.nii')
    transmask.inputs.target_file = os.path.join(derivatives_dir, 'freesurfer', 'mri', 'orig.mgz')
    transmask.inputs.reg_header = True
    transmask.inputs.interp = 'nearest'
    transmask.inputs.transformed_file = os.path.join(derivatives_dir, 'freesurfer', 'mri', 'skullstrip_mask.nii')
    transmask.inputs.args = '--no-save-reg'
    transmask.run()

    # apply skullstrip mask to T1 and save as brainmask
    multiply_images(os.path.join(derivatives_dir, 'freesurfer', 'mri', 'T1.mgz'),
                    os.path.join(derivatives_dir, 'freesurfer', 'mri', 'skullstrip_mask.nii'),
                    os.path.join(derivatives_dir, 'freesurfer', 'mri', 'brainmask.mgz')
                    )

    multiply_images(os.path.join(derivatives_dir, 'freesurfer', 'mri', 'T1.mgz'),
                    os.path.join(derivatives_dir, 'freesurfer', 'mri', 'skullstrip_mask.nii'),
                    os.path.join(derivatives_dir, 'freesurfer', 'mri', 'brainmask.auto.mgz')
                    )


def autorecon23(subj, base_dir):
    # autorecon2 and autorecon3
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'mp2rage_preproc', subj, 'ses-01', 'anat')
    print("Autorecon2 and Autorecon3")
    os.system("recon-all" +
              " -hires" +
              " -autorecon2" + " -autorecon3" +
              " -sd " + derivatives_dir +
              " -s " + 'freesurfer' +
              " -expert " + os.path.join(pathEXPERT, "expert.opts") +
              " -xopts-overwrite" +
              " -parallel")


def smooth_surfaces(subj, base_dir):
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'mp2rage_preproc', subj, 'ses-01', 'anat')
    subject = 'freesurfer'
    subject_dir = os.path.join(derivatives_dir,subject)
    path_backup = os.path.join(derivatives_dir, 'backup')
    if not os.path.exists(path_backup):
        os.makedirs(path_backup)

    hemis = ['lh', 'rh']
    print("Smooth white and pial surface")
    file_surf = ["white", "pial"]
    for i in range(len(file_surf)):
        for hemi in hemis:
            file_in = os.path.join(subject_dir, "surf",
                                   hemi + "." + file_surf[i])

            file_out = os.path.join(path_backup,
                                    hemi + "." + file_surf[i])
            shutil.copy(file_in, file_out)
            smooth_surface(file_out, file_in, n_iter=2)

    # generate new curvature, thickness and ribbon files
    print("Compute new morphological files")
    for hemi in hemis:
        file_in = os.path.join(subject_dir, "surf", hemi + ".curv")
        file_out = os.path.join(path_backup, hemi + ".curv")
        shutil.copy(file_in, file_out)
        get_curvature(os.path.join(subject_dir, "surf", hemi + ".white"),
                      os.path.join(subject_dir, "surf"))

    get_thickness_fsurf(derivatives_dir, subject)
    get_ribbon_fsurf(derivatives_dir, subject)


def gyrification(subj, base_dir):
    # cortical curvature (CC) and local gyrification (LG)
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'mp2rage_preproc', subj, 'ses-01', 'anat')
    print("Autorecon2 and Autorecon3")
    os.system("recon-all" +
              " -hires" +
              " -localGI" +
              " -sd " + derivatives_dir +
              " -s " + 'freesurfer' +
              " -parallel")


def extract_curvature(subj, base_dir):
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'mp2rage_preproc', subj, 'ses-01', 'anat')
    os.environ['SUBJECTS_DIR'] = derivatives_dir
    os.system('echo $SUBJECTS_DIR')
    # read curvature file and store values to .ascii text file
    for hemi in ['rh', 'lh']:
        os.system(
            f"mris_convert -c {derivatives_dir}/freesurfer/surf/{hemi}.pial_lgi {derivatives_dir}/freesurfer/surf/{hemi}.pial {derivatives_dir}/freesurfer/surf/{hemi}.pial_lgi.asc")

        # Load curvature data
        curvature_data = np.loadtxt(f'{derivatives_dir}/freesurfer/surf/{hemi}.pial_lgi.asc',
                                    skiprows=2)  # Skip the first two header lines

        # Extract curvature values (last column typically contains the curvature values)
        np.save(f'{derivatives_dir}/freesurfer/surf/{hemi}.pial_lgi.npy', curvature_data[:, -1])


if __name__ == '__main__':
    iid = sys.argv[1]
    print(iid)
    subj = 'sub-0' + iid[2:-1]
    background_noise(subj, base_dir)
    bias_field_correction(subj, base_dir)
    autorecon1_no_skullstrip(subj, base_dir)
    skullstrip(subj, base_dir)
    autorecon23(subj, base_dir)
    smooth_surfaces(subj, base_dir)
    gyrification(subj, base_dir)
    extract_curvature(subj, base_dir)
