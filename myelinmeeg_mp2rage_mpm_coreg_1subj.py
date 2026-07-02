"""
Coregistration and surface deformation pipeline for transferring FreeSurfer
surfaces from MP2RAGE anatomical space into quantitative MPM space.

The workflow:

1. Prepare skull-stripped MPM T1 maps derived from R1 data.
2. Prepare skull-stripped MP2RAGE T1 maps.
3. Compute scanner-coordinate transformations between MPM and MP2RAGE.
4. Refine alignment using rigid-body FLIRT registration.
5. Generate forward and inverse deformation fields between MPM and MP2RAGE.
6. Compute transformations between native MP2RAGE space and FreeSurfer
   conformed (orig.mgz) space.
7. Apply the combined transformations to FreeSurfer white and pial surfaces,
   bringing them into MPM/R1 space.
8. Save transformed cortical surfaces for subsequent quantitative analysis.

Input:
    - MPM derivatives (R1 map)
    - MP2RAGE preprocessing outputs
    - FreeSurfer reconstruction generated from MP2RAGE

Output:
    derivatives/mp2rage_coreg/<subject>/ses-01/anat/
        registration/
            mpm/
            mp2rage/
            deformation/
        surf/
            lh.whiteR1_def2
            rh.whiteR1_def2
            lh.pialR1_def2
            rh.pialR1_def2
        mpm_2_mp2rage.nii.gz
        mp2rage_2_mpm.nii.gz
        orig2T1.nii.gz
        T12orig.nii.gz

Notes:
The code is adapted from FmriTools by Daniel Haenelt
mpm2ana_flirt.py
ana2orig.py
apply_deform2surf.py

nighres is required
"""

# to launch use FREESURFER AFNI MATLAB and python environment source /data/pt_02930/env/bin/activate

import os
import sys
import shutil
import numpy as np
import nibabel as nb
from fmri_tools.io.get_filename import get_filename
from fmri_tools.io.mgh2nii import mgh2nii
from fmri_tools.surface.deform_surface import deform_surface
from nipype.interfaces.fsl import FLIRT
from nipype.interfaces.fsl import ConvertXFM
from nipype.interfaces.fsl.preprocess import ApplyXFM
from nighres.registration import apply_coordinate_mappings
from fmri_tools.cmap.generate_coordinate_mapping import generate_coordinate_mapping
from fmri_tools.cmap.expand_coordinate_mapping import expand_coordinate_mapping
from fmri_tools.registration.get_scanner_transform import get_scanner_transform
from tools_general import load_json

DIRS = load_json('dirs_files.json',os.getcwd())
base_dir = DIRS["myelinmeeg_base_dir"]


def prepare_mpm(subj, base_dir):
    # make a folder structure, computes the mask from R2s, applies the mask to 1/R1
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'mp2rage_coreg', subj, 'ses-01', 'anat')
    if not os.path.exists(derivatives_dir):
        os.makedirs(derivatives_dir)  # Create target directory if it doesn't exist
    mpm_dir = os.path.join(base_dir, 'derivatives', 'mpm', subj, 'ses-01', 'anat')
    file_r1 = os.path.join(mpm_dir, subj + '_ses-01_R1map.nii')

    # make folder structure
    print('make folder structure')

    path_res = os.path.join(derivatives_dir, 'registration')
    path_mpm = os.path.join(path_res, 'mpm')
    path_mp2rage = os.path.join(path_res, 'mp2rage')
    path_deformation = os.path.join(path_res, 'deformation')

    if not os.path.exists(path_res):
        os.makedirs(path_res)

    if not os.path.exists(path_mpm):
        os.mkdir(path_mpm)

    if not os.path.exists(path_mp2rage):
        os.mkdir(path_mp2rage)

    if not os.path.exists(path_deformation):
        os.mkdir(path_deformation)

    # prepare T1-map (MPM)
    print('prepare mpm (t1)')

    mask_img = nb.load(
        os.path.join(base_dir, 'derivatives', 'mpm_fs_1mm', subj, 'ses-01', 'anat', 'skull', 'skullstrip_mask.nii'))
    mask_array = mask_img.get_fdata()

    mpm_img = nb.load(file_r1)
    mpm_array = mpm_img.get_fdata()

    mpm_array[mpm_array <= 0] = np.nan
    mpm_array = 1000 / mpm_array
    mpm_array[np.isnan(mpm_array)] = 0
    mpm_array[mpm_array > 3999] = 3999
    mpm_array = mpm_array * mask_array
    mpm_array = mpm_array.astype('uint16')

    mpm_img.set_data_dtype('uint16')
    output = nb.Nifti1Image(mpm_array, mpm_img.affine, mpm_img.header)
    nb.save(output, os.path.join(path_mpm, 'mpm_t1.nii'))


def prepare_mp2rage(subj, base_dir):
    # skullstrip mp2rage T1 image
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'mp2rage_coreg', subj, 'ses-01', 'anat')
    path_mp2rage = os.path.join(derivatives_dir, 'registration', 'mp2rage')
    mp2rage_dir = os.path.join(base_dir, 'derivatives', 'mp2rage_preproc', subj, 'ses-01', 'anat')
    file_t1 = os.path.join(base_dir, subj, 'ses-01', 'anat', subj + '_ses-01_T1map.nii')
    mp2rage_mask = os.path.join(mp2rage_dir, 'bias', 'skull', 'skullstrip_mask.nii')

    print('prepare mp2rage (t1)')

    mask_img = nb.load(mp2rage_mask)
    mask_array = mask_img.get_fdata()

    mp2rage_img = nb.load(file_t1)
    mp2rage_array = mp2rage_img.get_fdata()

    mp2rage_array = mp2rage_array * mask_array
    mp2rage_array = mp2rage_array.astype('uint16')

    mp2rage_img.set_data_dtype('uint16')
    output = nb.Nifti1Image(mp2rage_array, mp2rage_img.affine, mp2rage_img.header)
    nb.save(output, os.path.join(path_mp2rage, 'mp2rage_t1.nii'))


def scanner_transformation(subj, base_dir):
    # Compute scanner transformation and apply it
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'mp2rage_coreg', subj, 'ses-01', 'anat')
    path_mp2rage = os.path.join(derivatives_dir, 'registration', 'mp2rage')
    path_mpm = os.path.join(derivatives_dir, 'registration', 'mpm')
    path_deformation = os.path.join(derivatives_dir, 'registration', 'deformation')

    # scanner transformation (MPM -> MP2RAGE)
    print('get scanner transformation')
    get_scanner_transform(os.path.join(path_mpm, 'mpm_t1.nii'),
                          os.path.join(path_mp2rage, 'mp2rage_t1.nii'),
                          path_deformation,
                          False)

    get_scanner_transform(os.path.join(path_mp2rage, 'mp2rage_t1.nii'),
                          os.path.join(path_mpm, 'mpm_t1.nii'),
                          path_deformation,
                          False)

    # apply scanner transformation to MPM
    apply_coordinate_mappings(os.path.join(path_mpm, 'mpm_t1.nii'),  # input
                              os.path.join(path_deformation, 'mpm_t1_2_mp2rage_t1_scanner.nii'),  # first cmap
                              mapping2=None,  # second cmap
                              mapping3=None,  # third cmap
                              mapping4=None,  # fourth cmap
                              interpolation='linear',  # nearest or linear
                              padding='zero',  # closest, zero or max
                              save_data=True,  # save output data to file (boolean)
                              overwrite=True,  # overwrite existing results (boolean)
                              output_dir=path_mpm,  # output directory
                              file_name='scanner'  # base name with file extension for output
                              )


def compute_flirt(subj, base_dir):
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'mp2rage_coreg', subj, 'ses-01', 'anat')
    mpm_dir = os.path.join(base_dir, 'derivatives', 'mpm', subj, 'ses-01', 'anat')
    path_mp2rage = os.path.join(derivatives_dir, 'registration', 'mp2rage')
    path_mpm = os.path.join(derivatives_dir, 'registration', 'mpm')
    path_deformation = os.path.join(derivatives_dir, 'registration', 'deformation')
    file_r1 = os.path.join(mpm_dir, subj + '_ses-01_R1map.nii')
    file_t1 = os.path.join(base_dir, subj, 'ses-01', 'anat', subj + '_ses-01_T1map.nii')

    expand_cmap = True

    # flirt
    os.chdir(path_deformation)
    flirt = FLIRT()
    flirt.inputs.cost_func = 'corratio'
    flirt.inputs.dof = 6
    flirt.inputs.interp = 'trilinear'  # trilinear, nearestneighbour, sinc or spline
    flirt.inputs.in_file = os.path.join(path_mpm, 'scanner_def-img.nii.gz')
    flirt.inputs.reference = os.path.join(path_mp2rage, 'mp2rage_t1.nii')
    flirt.inputs.output_type = 'NIFTI'
    flirt.inputs.out_file = os.path.join(path_deformation, 'flirt.nii')
    flirt.inputs.out_matrix_file = os.path.join(path_deformation, 'flirt_matrix.mat')
    flirt.run()

    # invert transformation
    invt = ConvertXFM()
    invt.inputs.in_file = os.path.join(path_deformation, 'flirt_matrix.mat')
    invt.inputs.invert_xfm = True
    invt.inputs.out_file = os.path.join(path_deformation, 'flirt_inv_matrix.mat')
    invt.run()

    # get cmap
    generate_coordinate_mapping(os.path.join(path_mpm, 'scanner_def-img.nii.gz'),
                                pad=0,
                                path_output=path_deformation,
                                suffix='source',
                                time=False,
                                write_output=True)

    generate_coordinate_mapping(os.path.join(path_mp2rage, 'mp2rage_t1.nii'),
                                pad=0,
                                path_output=path_deformation,
                                suffix='target',
                                time=False,
                                write_output=True)

    # get coordinate mapping from flirt
    applyxfm = ApplyXFM()
    applyxfm.inputs.in_file = os.path.join(path_deformation, 'cmap_source.nii')
    applyxfm.inputs.reference = os.path.join(path_mp2rage, 'mp2rage_t1.nii')
    applyxfm.inputs.in_matrix_file = os.path.join(path_deformation, 'flirt_matrix.mat')
    applyxfm.inputs.interp = 'trilinear'
    applyxfm.inputs.padding_size = 0
    applyxfm.inputs.output_type = 'NIFTI_GZ'
    applyxfm.inputs.out_file = os.path.join(path_deformation, 'flirt.nii.gz')
    applyxfm.inputs.apply_xfm = True
    applyxfm.run()

    applyxfm = ApplyXFM()
    applyxfm.inputs.in_file = os.path.join(path_deformation, 'cmap_target.nii')
    applyxfm.inputs.reference = os.path.join(path_mpm, 'scanner_def-img.nii.gz')
    applyxfm.inputs.in_matrix_file = os.path.join(path_deformation, 'flirt_inv_matrix.mat')
    applyxfm.inputs.interp = 'trilinear'
    applyxfm.inputs.padding_size = 0
    applyxfm.inputs.output_type = 'NIFTI_GZ'
    applyxfm.inputs.out_file = os.path.join(path_deformation, 'flirt_inv.nii.gz')
    applyxfm.inputs.apply_xfm = True
    applyxfm.run()

    # merge coordinate mappings
    apply_coordinate_mappings(
        os.path.join(path_deformation, 'mpm_t1_2_mp2rage_t1_scanner.nii'),  # input
        os.path.join(path_deformation, 'flirt.nii.gz'),  # first cmap
        mapping2=None,  # second cmap
        mapping3=None,  # third cmap
        mapping4=None,  # fourth cmap
        interpolation='linear',  # nearest or linear
        padding='zero',  # closest, zero or max
        save_data=True,  # save output data to file (boolean)
        overwrite=True,  # overwrite existing results (boolean)
        output_dir=derivatives_dir,  # output directory
        file_name='mpm_2_mp2rage'  # base name with file extension for output
    )

    apply_coordinate_mappings(os.path.join(path_deformation, 'flirt_inv.nii.gz'),  # input
                              os.path.join(path_deformation, 'mp2rage_t1_2_mpm_t1_scanner.nii'),  # first cmap
                              mapping2=None,  # second cmap
                              mapping3=None,  # third cmap
                              mapping4=None,  # fourth cmap
                              interpolation='linear',  # nearest or linear
                              padding='zero',  # closest, zero or max
                              save_data=True,  # save output data to file (boolean)
                              overwrite=True,  # overwrite existing results (boolean)
                              output_dir=derivatives_dir,  # output directory
                              file_name='mp2rage_2_mpm'  # base name with file extension for output
                              )

    # rename final deformation examples
    os.rename(os.path.join(derivatives_dir, 'mpm_2_mp2rage_def-img.nii.gz'),
              os.path.join(derivatives_dir, 'mpm_2_mp2rage.nii.gz'))
    os.rename(os.path.join(derivatives_dir, 'mp2rage_2_mpm_def-img.nii.gz'),
              os.path.join(derivatives_dir, 'mp2rage_2_mpm.nii.gz'))

    # expand deformation
    if expand_cmap:
        _ = expand_coordinate_mapping(
            os.path.join(derivatives_dir, 'mpm_2_mp2rage.nii.gz'),
            derivatives_dir,
            name_output='mpm_2_mp2rage',
            write_output=True)

        _ = expand_coordinate_mapping(
            os.path.join(derivatives_dir, 'mp2rage_2_mpm.nii.gz'),
            derivatives_dir,
            name_output='mp2rage_2_mpm',
            write_output=True)

    # apply coordinate mapping to data
    apply_coordinate_mappings(file_r1,  # input
                              os.path.join(derivatives_dir, 'mpm_2_mp2rage.nii.gz'),  # first cmap
                              mapping2=None,  # second cmap
                              mapping3=None,  # third cmap
                              mapping4=None,  # fourth cmap
                              interpolation='linear',  # nearest or linear
                              padding='zero',  # closest, zero or max
                              save_data=True,  # save output data to file (boolean)
                              overwrite=True,  # overwrite existing results (boolean)
                              output_dir=derivatives_dir,  # output directory
                              file_name='mpm_2_mp2rage_example'  # base name with file extension for output
                              )

    apply_coordinate_mappings(file_t1,  # input
                              os.path.join(derivatives_dir, 'mp2rage_2_mpm.nii.gz'),  # first cmap
                              mapping2=None,  # second cmap
                              mapping3=None,  # third cmap
                              mapping4=None,  # fourth cmap
                              interpolation='linear',  # nearest or linear
                              padding='zero',  # closest, zero or max
                              save_data=True,  # save output data to file (boolean)
                              overwrite=True,  # overwrite existing results (boolean)
                              output_dir=derivatives_dir,  # output directory
                              file_name='mp2rage_2_mpm_example'  # base name with file extension for output
                              )

    # rename final deformation examples
    os.rename(os.path.join(derivatives_dir, 'mpm_2_mp2rage_example_def-img.nii.gz'),
              os.path.join(derivatives_dir, 'mpm_2_mp2rage_example.nii.gz'))
    os.rename(os.path.join(derivatives_dir, 'mp2rage_2_mpm_example_def-img.nii.gz'),
              os.path.join(derivatives_dir, 'mp2rage_2_mpm_example.nii.gz'))


def compute_ana2orig(subj, base_dir):
    # ANA <-> ORIG registration
    # compute the deformation field between anatomy in freesurfer space and native anatomical space
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'mp2rage_coreg', subj, 'ses-01', 'anat')
    mp2rage_dir = os.path.join(base_dir, 'derivatives', 'mp2rage_preproc', subj, 'ses-01', 'anat')
    file_orig = os.path.join(mp2rage_dir, 'freesurfer', 'mri', 'orig.mgz')
    file_t1 = os.path.join(base_dir, subj, 'ses-01', 'anat', subj + '_ses-01_T1map.nii')
    path_temp = os.path.join(derivatives_dir, 'temp')
    if not os.path.exists(path_temp):
        os.makedirs(path_temp)

    # get filenames
    _, _, ext_orig = get_filename(file_orig)
    _, _, ext_t1 = get_filename(file_t1)
    # copy input files
    shutil.copyfile(file_orig, os.path.join(path_temp, 'orig' + ext_orig))
    shutil.copyfile(file_t1, os.path.join(path_temp, 'T1' + ext_t1))

    # convert to nifti
    if ext_orig != '.nii':
        mgh2nii(os.path.join(path_temp, 'orig' + ext_orig), path_temp,
                out_type='nii')

    get_scanner_transform(os.path.join(path_temp, 'orig.nii'),
                          os.path.join(path_temp, 'T1.nii'),
                          path_temp,
                          True)
    get_scanner_transform(os.path.join(path_temp, 'T1.nii'),
                          os.path.join(path_temp, 'orig.nii'),
                          path_temp,
                          True)

    # get output
    os.rename(os.path.join(path_temp, 'orig_2_T1_scanner.nii.gz'),
              os.path.join(derivatives_dir, 'orig2T1.nii.gz'))
    os.rename(os.path.join(path_temp, 'T1_2_orig_scanner.nii.gz'),
              os.path.join(derivatives_dir, 'T12orig.nii.gz'))

    # apply deformation
    # ana -> epi
    apply_coordinate_mappings(os.path.join(path_temp, 'orig.nii'),  # input
                              os.path.join(derivatives_dir, 'orig2T1.nii.gz'),  # cmap
                              interpolation='linear',  # nearest or linear
                              padding='zero',  # closest, zero or max
                              save_data=True,  # save output data to file (boolean)
                              overwrite=True,  # overwrite existing results (boolean)
                              output_dir=derivatives_dir,  # output directory
                              file_name='orig2T1_example'  # base name with file extension for output
                              )

    apply_coordinate_mappings(os.path.join(path_temp, 'T1.nii'),  # input
                              os.path.join(derivatives_dir, 'T12orig.nii.gz'),  # cmap
                              interpolation='linear',  # nearest or linear
                              padding='zero',  # closest, zero or max
                              save_data=True,  # save output data to file (boolean)
                              overwrite=True,  # overwrite existing results (boolean)
                              output_dir=derivatives_dir,  # output directory
                              file_name='T12orig_example'  # base name with file extension for output
                              )

    # rename final deformation examples
    os.rename(os.path.join(derivatives_dir, 'orig2T1_example_def-img.nii.gz'),
              os.path.join(derivatives_dir, 'orig2T1_example.nii.gz'))
    os.rename(os.path.join(derivatives_dir, 'T12orig_example_def-img.nii.gz'),
              os.path.join(derivatives_dir, 'T12orig_example.nii.gz'))


def deform_surf(subj, base_dir):
    # apply deformation to surfaces
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'mp2rage_coreg', subj, 'ses-01', 'anat')
    surf_dir = os.path.join(derivatives_dir, 'surf')
    if not os.path.exists(surf_dir):
        os.makedirs(surf_dir)
    mpm_dir = os.path.join(base_dir, 'derivatives', 'mpm', subj, 'ses-01', 'anat')
    mp2rage_dir = os.path.join(base_dir, 'derivatives', 'mp2rage_preproc', subj, 'ses-01', 'anat')
    file_r1 = os.path.join(mpm_dir, subj + '_ses-01_R1map.nii')
    file_orig = os.path.join(mp2rage_dir, 'freesurfer', 'mri', 'orig.mgz')
    file_t1 = os.path.join(base_dir, subj, 'ses-01', 'anat', subj + '_ses-01_T1map.nii')
    input_deform1 = os.path.join(derivatives_dir, 'T12orig.nii.gz')
    input_deform2 = os.path.join(derivatives_dir, 'mpm_2_mp2rage.nii.gz')

    input_surf = [os.path.join(mp2rage_dir, 'freesurfer', 'surf', 'lh.white'),
                  os.path.join(mp2rage_dir, 'freesurfer', 'surf', 'rh.white'),
                  os.path.join(mp2rage_dir, 'freesurfer', 'surf', 'lh.pial'),
                  os.path.join(mp2rage_dir, 'freesurfer', 'surf', 'rh.pial'),
                  ]

    for i in range(len(input_surf)):
        # orig -> ana
        deform_surface(input_surf[i],
                       file_orig,
                       input_deform1,
                       file_t1,
                       surf_dir,
                       input_mask=None,
                       interp_method='trilinear',
                       smooth_iter=0,
                       flip_faces=True,
                       cleanup=True)

        # rename output
        os.rename(os.path.join(surf_dir, os.path.basename(input_surf[i]) + '_def'),
                  os.path.join(surf_dir, os.path.basename(input_surf[i]) + 'R1' + '_def1'))

        # ana -> R1
        deform_surface(os.path.join(surf_dir, os.path.basename(input_surf[i]) + 'R1' + '_def1'),
                       file_t1,
                       input_deform2,
                       file_r1,
                       surf_dir,
                       input_mask=None,
                       interp_method='trilinear',
                       smooth_iter=0,
                       flip_faces=False,
                       cleanup=True)

        # rename output
        os.rename(os.path.join(surf_dir, os.path.basename(input_surf[i]) + 'R1' + '_def1_def'),
                  os.path.join(surf_dir, os.path.basename(input_surf[i]) + 'R1' + '_def2'))

    # remove unnecessary folders
    for item in os.listdir(derivatives_dir):
        item_path = os.path.join(derivatives_dir, item)
        if os.path.isdir(item_path) and item not in ['registration', 'surf']:
            shutil.rmtree(item_path)
            print(f"Removed folder: {item_path}")


if __name__ == '__main__':
    iid = sys.argv[1]
    print(iid)
    subj = 'sub-0' + iid[2:-1]
    prepare_mpm(subj, base_dir)
    prepare_mp2rage(subj, base_dir)
    scanner_transformation(subj, base_dir)
    compute_flirt(subj, base_dir)
    compute_ana2orig(subj, base_dir)
    deform_surf(subj, base_dir)
