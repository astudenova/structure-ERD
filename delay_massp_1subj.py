"""
Subcortical segmentation using the MASSP (Multi-contrast Anatomical
Subcortical Structure Parcellation) pipeline.

The script is a modified version of
https://github.com/piloubazin/nighres/blob/master/examples/testing_04_massp_subcortex_parcellation.py
The script is created by PL Bazin and N Kuegler

This script performs:

1. N4 bias-field correction of quantitative MRI inputs.
2. Skull stripping using Nighres intensity-based skull stripping.
3. Creation of brain-masked quantitative maps (R1, R2*, PD, MTsat).
4. Registration of subject data to the AHEAD MNI atlas using ANTs.
5. MASSP segmentation in atlas space.
6. Transformation of segmentation results back to native space.
7. Processing and masking of B1 maps.

Inputs
------
Subject-specific quantitative MRI maps:
    - R1map
    - R2smap
    - PDmap
    - MTsat

Required atlas resources:
    - AHEAD template
    - MASSP priors

Outputs
-------
For each subject, the script generates:
    - Skull-stripped quantitative maps
    - Atlas-space registered maps
    - MASSP label segmentation
    - MASSP probability maps
    - Native-space segmentation results
    - Brain-masked B1 maps

Notes
-----
This pipeline requires Nighres
"""

import sys
import nighres
import numpy
import nibabel
from glob import glob
import os
import ants
from nighres.registration import embedded_antspy_multi
from nilearn.image import resample_to_img
from tools_general import load_json

DIRS = load_json('dirs_files.json',os.getcwd())
base_dir = DIRS['delay_base_dir']
proc_dir = os.path.join(base_dir, 'derivatives', 'massp')

atlas_dir = DIRS["massp_atlas"]
massp_dir = DIRS["massp_prior"]


def massp_segmentation(subj):

    mpm_dir = os.path.join(base_dir, 'derivatives', 'mpm', subj, 'anat')
    sup_folder = os.path.join(mpm_dir, 'Supplementary')

    # MPM inputs
    mpm_qr1_file = os.path.join(mpm_dir, subj + '_R1map.nii')
    mpm_qr2s_file = os.path.join(mpm_dir, subj + '_R2smap.nii')
    mpm_qpd_file = os.path.join(mpm_dir, subj + '_PDmap.nii')
    mpm_mts_file = os.path.join(mpm_dir, subj + '_MTsat.nii')

    # helper files
    mpm_T1w_file = glob(sup_folder + '/' + '*T1w_WLS1fit_TEzero.nii')[0]
    mpm_PDw_file = glob(sup_folder + '/' + '*PDw_WLS1fit_TEzero.nii')[0]

    # main processing steps
    out_folder = os.path.join(proc_dir, subj, 'anat')
    if (not os.path.exists(out_folder)):
        os.makedirs(out_folder)

    # N4 correction first on T1w, PDw images
    n4mask_file = mpm_PDw_file.replace(sup_folder, out_folder).replace('.nii', '_n4mask.nii')
    if (not os.path.isfile(n4mask_file)):
        n4mask = nighres.io.load_volume(mpm_PDw_file)
        n4mask = nibabel.Nifti1Image(n4mask.get_fdata() > 0.01 * numpy.max(n4mask.get_fdata()), n4mask.affine,
                                     n4mask.header)
        nighres.io.save_volume(n4mask_file, n4mask)

    t1n4_file = mpm_T1w_file.replace(sup_folder, out_folder).replace('.nii', '_n4.nii')
    if (not os.path.isfile(t1n4_file)):
        img = ants.image_read(mpm_T1w_file)
        t1_n4 = ants.n4_bias_field_correction(img, mask=n4mask_file)
        ants.image_write(t1_n4, t1n4_file)

    pdn4_file = mpm_PDw_file.replace(sup_folder, out_folder).replace('.nii', '_n4.nii')
    if (not os.path.isfile(pdn4_file)):
        img = ants.image_read(mpm_PDw_file)
        pd_n4 = ants.n4_bias_field_correction(img, mask=n4mask_file)
        ants.image_write(pd_n4, pdn4_file)

    # skullstrip the MPMs + remove negative values
    if subj in ['sub-08','sub-17','sub-18','sub-19','sub-21','sub-23',
                'sub-27','sub-40','sub-43','sub-45']:
        print(subj)
        iterate = True
    else:
        iterate = False
    if subj in ['sub-06','sub-13']:
        noise_model='exp+log-normal'
    else:
        noise_model='exponential'
    skull = nighres.brain.intensity_based_skullstripping(main_image=t1n4_file, extra_image=pdn4_file,
                                                         noise_model=noise_model,
                                                         skip_zero_values=True,
                                                         iterate=iterate, dilate_mask=0, topology_lut_dir=None,
                                                         save_data=True, overwrite=True, output_dir=out_folder)

    brainmask = nighres.io.load_volume(skull['brain_mask']).get_fdata()

    mpm_r1strip_file = mpm_qr1_file.replace(mpm_dir, out_folder).replace('.nii', '_brain.nii')
    if (not os.path.isfile(mpm_r1strip_file)):
        print("Mask qR1")
        r1 = nighres.io.load_volume(mpm_qr1_file)
        r1strip = nibabel.Nifti1Image(numpy.maximum(0.0, numpy.minimum(2.0, brainmask * r1.get_fdata())), r1.affine,
                                      r1.header)
        r1strip = nibabel.as_closest_canonical(r1strip)
        nighres.io.save_volume(mpm_r1strip_file, r1strip)

    mpm_r2strip_file = mpm_qr2s_file.replace(mpm_dir, out_folder).replace('.nii', '_brain.nii')
    if (not os.path.isfile(mpm_r2strip_file)):
        print("Mask qR2s")
        r2 = nighres.io.load_volume(mpm_qr2s_file)
        r2strip = nibabel.Nifti1Image(numpy.maximum(0.0, numpy.minimum(200.0, brainmask * r2.get_fdata())), r2.affine,
                                      r2.header)
        r2strip = nibabel.as_closest_canonical(r2strip)
        nighres.io.save_volume(mpm_r2strip_file, r2strip)

    mpm_pdstrip_file = mpm_qpd_file.replace(mpm_dir, out_folder).replace('.nii', '_brain.nii')
    if (not os.path.isfile(mpm_pdstrip_file)):
        print("Mask qPD")
        pd = nighres.io.load_volume(mpm_qpd_file)
        pd_data = pd.get_fdata()
        pd_data[pd_data == 0] = 200.0
        pd_data[pd_data < 0] = 200.0
        pdstrip = nibabel.Nifti1Image(brainmask * pd_data, pd.affine, pd.header)
        pdstrip = nibabel.as_closest_canonical(pdstrip)
        nighres.io.save_volume(mpm_pdstrip_file, pdstrip)

    mpm_mtstrip_file = mpm_mts_file.replace(mpm_dir, out_folder).replace('.nii', '_brain.nii')
    if (not os.path.isfile(mpm_mtstrip_file)):
        print("Mask MTsat")
        mt = nighres.io.load_volume(mpm_mts_file)
        mtstrip = nibabel.Nifti1Image(numpy.maximum(-1.0, numpy.minimum(2.0, brainmask * mt.get_fdata())), mt.affine,
                                      mt.header)
        mtstrip = nibabel.as_closest_canonical(mtstrip)
        nighres.io.save_volume(mpm_mtstrip_file, mtstrip)

    template = nighres.data.download_data.download_AHEADmni2009b_template(data_dir=atlas_dir)

    if subj in ['sub-46','sub-44','sub-42','sub-41','sub-40', 'sub-39','sub-38','sub-37','sub-35',
                'sub-34', 'sub-33', 'sub-32','sub-31','sub-30','sub-29','sub-28','sub-26',
                'sub-25','sub-24','sub-22','sub-12']:
        print(subj)
        source_images=[mpm_r1strip_file, mpm_r2strip_file]
        target_images=[template['qr1'], template['qr2s']]
    else:
        source_images=[mpm_r1strip_file, mpm_r2strip_file, mpm_pdstrip_file]
        target_images=[template['qr1'], template['qr2s'], template['qpd']]

    # two-step ANTs registration for maximum precision
    ants1 = embedded_antspy_multi(
        source_images=source_images,
        target_images=target_images,
        run_rigid=True, run_affine=True, run_syn=True,
        rigid_iterations=10000,
        affine_iterations=2000,
        coarse_iterations=180,
        medium_iterations=60, fine_iterations=30,
        cost_function='MutualInformation',
        interpolation='Linear',
        regularization='High',
        smooth_mask=0.33,
        ignore_affine=False,
        save_data=True,
        output_dir=out_folder)

    ants2 = embedded_antspy_multi(
        source_images=ants1['transformed_sources'],
        target_images=target_images,
        run_rigid=False, run_affine=False, run_syn=True,
        coarse_iterations=180,
        medium_iterations=60, fine_iterations=30,
        cost_function='MutualInformation',
        interpolation='Linear',
        regularization='Medium',
        mask_zero=False,
        smooth_mask=0.33,
        ignore_affine=False,
        save_data=True,
        output_dir=out_folder)

    #        mapping = nighres.registration.apply_coordinate_mappings(ants1['mapping'],mapping1=ants2['mapping'],
    #                                    save_data=True, overwrite=True,
    #                                    output_dir=out_folder)

    inverse = nighres.registration.apply_coordinate_mappings(ants2['inverse'], mapping1=ants1['inverse'],
                                                             save_data=True, overwrite=True,
                                                             output_dir=out_folder)

    redo = True

    mpm_r1 = nighres.registration.apply_coordinate_mappings(mpm_r1strip_file,
                                                            mapping1=ants1['mapping'], mapping2=ants2['mapping'],
                                                            save_data=True,
                                                            overwrite=redo, output_dir=out_folder)['result']

    mpm_r2s = nighres.registration.apply_coordinate_mappings(mpm_r2strip_file,
                                                             mapping1=ants1['mapping'], mapping2=ants2['mapping'],
                                                             save_data=True,
                                                             overwrite=redo, output_dir=out_folder)['result']

    mpm_pd = nighres.registration.apply_coordinate_mappings(mpm_pdstrip_file,
                                                            mapping1=ants1['mapping'], mapping2=ants2['mapping'],
                                                            save_data=True,
                                                            overwrite=redo, output_dir=out_folder)['result']

    mpm_mts = nighres.registration.apply_coordinate_mappings(mpm_mtstrip_file,
                                                             mapping1=ants1['mapping'], mapping2=ants2['mapping'],
                                                             save_data=True,
                                                             overwrite=redo, output_dir=out_folder)['result']

    massp = nighres.parcellation.massp(target_images=[mpm_r1, mpm_r2s, mpm_pd, mpm_mts],
                                       map_to_target=None,
                                       structures=63,
                                       shape_atlas_probas=massp_dir + 'massp_2p0/massp_2p0_shape-probas.nii.gz',
                                       shape_atlas_labels=massp_dir + 'massp_2p0/massp_2p0_shape-labels.nii.gz',
                                       intensity_atlas_hist=massp_dir + 'massp_2p0/massp_2p0_mpm3T-r1r2spdmt_histograms.nii.gz',
                                       skeleton_atlas_probas=massp_dir + 'massp_2p0/massp_2p0_skeleton-probas.nii.gz',
                                       skeleton_atlas_labels=massp_dir + 'massp_2p0/massp_2p0_skeleton-labels.nii.gz',
                                       max_iterations=120, max_difference=0.1,
                                       intensity_prior=0.5,
                                       save_data=True, file_name=mpm_r1strip_file.replace('.nii', '_massp_2p0mni.nii'),
                                       overwrite=redo)

    massp_lb = nighres.registration.apply_coordinate_mappings(massp['max_label'],
                                                              mapping1=ants2['inverse'], mapping2=ants1['inverse'],
                                                              interpolation='nearest',
                                                              save_data=True,
                                                              overwrite=redo, output_dir=out_folder)['result']

    massp_pb = nighres.registration.apply_coordinate_mappings(massp['max_proba'],
                                                              mapping1=ants2['inverse'], mapping2=ants1['inverse'],
                                                              save_data=True,
                                                              overwrite=redo, output_dir=out_folder)['result']

def save_b1(subj):
    mpm_dir = os.path.join(base_dir, 'derivatives', 'mpm', subj, 'anat','Supplementary')
    out_folder = os.path.join(proc_dir, subj,'anat')

    mask = os.path.join(out_folder,f"{subj}_R1map_brain.nii")
    brainmask = nibabel.load(mask)

    b1_mts_file = os.path.join(mpm_dir, subj + '_acq-SE_fa-1_B1plus_B1map.nii')
    img = nibabel.load(b1_mts_file)
    img_resample = resample_to_img(img,brainmask)
    img_strip = nibabel.Nifti1Image(img_resample.get_fdata() * brainmask.get_fdata().astype(bool).astype(int), brainmask.affine, brainmask.header)
    canonical_img = nibabel.as_closest_canonical(img_strip)
    canonical_path = b1_mts_file.replace(mpm_dir, out_folder).replace(".nii", "_canonical.nii")
    nibabel.save(canonical_img, canonical_path)


if __name__ == '__main__':
    subj = sys.argv[1]
    print(subj)
    massp_segmentation(subj)
    save_b1(subj)