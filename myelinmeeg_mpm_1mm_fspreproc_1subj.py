"""
Structural MRI preprocessing and surface reconstruction pipeline.

Processing steps
----------------
1. Create a synthetic T1-weighted image from quantitative R1 and PD maps.
2. Run FreeSurfer autorecon1 without skull stripping.
3. Generate a custom skull-stripping mask from MPM data.
4. Apply the skull mask and create FreeSurfer brainmask volumes.
5. Complete FreeSurfer autorecon2 and autorecon3 processing.
6. Smooth white and pial surfaces to reduce mesh irregularities.
7. Recompute surface morphology measures:
   - curvature
   - cortical thickness
   - ribbon volumes
8. Extract local gyrification index (LGI) values from FreeSurfer surfaces.
9. Generate scalp and watershed BEM surfaces for MEG forward modeling.
10. Estimate mean skull thickness from inner- and outer-skull BEM surfaces.

Inputs
------
- Quantitative MRI maps:
    * R1 map
    * R2* map
    * PD map
- FreeSurfer software
- AFNI utilities
- MATLAB/SPM12 skull-stripping routines
- fmri_tools utilities

Outputs
-------
The pipeline creates a complete FreeSurfer subject directory containing:

- Cortical surface reconstructions
- Curvature and thickness maps
- Ribbon masks
- LGI measurements
- BEM surfaces for MEG source modeling
- Average skull-thickness estimates
"""
import os
import shutil
import sys
import numpy as np
from fmri_tools.segmentation.get_ribbon_fsurf import get_ribbon_fsurf
from fmri_tools.segmentation.get_thickness_fsurf import get_thickness_fsurf
from fmri_tools.surface.get_curvature import get_curvature
from fmri_tools.surface.smooth_surface import smooth_surface
from fmri_tools.utils.multiply_images import multiply_images
from nipype.interfaces.freesurfer import ApplyVolTransform
from tools_general import load_json

DIRS = load_json('dirs_files.json',os.getcwd())
base_dir = DIRS["myelinmeeg_base_dir"]


def create_synth_image(subj, base_dir):
    # Create sythetic image from R1 and PD
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'mpm_fs_1mm', subj, 'ses-01', 'anat')
    if not os.path.exists(derivatives_dir):
        os.makedirs(derivatives_dir)  # Create target directory if it doesn't exist
    mpm_dir = os.path.join(base_dir, 'derivatives', 'mpm', subj, 'ses-01', 'anat')
    file_r1 = os.path.join(mpm_dir, subj + '_ses-01_R1map.nii')
    file_pd = os.path.join(mpm_dir, subj + '_ses-01_PDmap.nii')
    # Copy R1 and PD to current dir
    shutil.copyfile(file_r1, os.path.join(derivatives_dir, subj + '_ses-01_R1map.nii'))
    shutil.copyfile(file_pd, os.path.join(derivatives_dir, subj + '_ses-01_PDmap.nii'))


    # Remove negative values and scale PD
    os.system(
        f"3dcalc -a {derivatives_dir}/{subj}_ses-01_PDmap.nii "
        f"-prefix {derivatives_dir}/{subj}_ses-01_PDmap-noneg-scale.nii "
        f"-expr '(a*step(a))*100' -overwrite"
    )


    # Process R1 volume
    os.system(
        f"3dcalc -a {derivatives_dir}/{subj}_ses-01_R1map.nii "
        f"-prefix {derivatives_dir}/{subj}_ses-01_T1map.nii "
        f"-expr '1000/a' -overwrite"
    )

    os.system(
        f"3dcalc -a {derivatives_dir}/{subj}_ses-01_T1map.nii "
        f"-prefix {derivatives_dir}/{subj}_ses-01_T1map-mask.nii "
        f"-expr 'within(a,0,8000)' -overwrite"
    )

    os.system(
        f"3dcalc -a {derivatives_dir}/{subj}_ses-01_T1map-mask.nii "
        f"-b {derivatives_dir}/{subj}_ses-01_T1map.nii "
        f"-prefix {derivatives_dir}/{subj}_ses-01_T1map-trunc.nii "
        f"-expr 'a*b' -overwrite"
    )

    # Synthesize MRI
    os.system(
        f"mri_synthesize -w 20 30 2.5 "
        f"{derivatives_dir}/{subj}_ses-01_T1map-trunc.nii "
        f"{derivatives_dir}/{subj}_ses-01_PDmap-noneg-scale.nii "
        f"{derivatives_dir}/{subj}_ses-01_synth.nii"
    )

    # normalize
    os.system(
        f"3dUnifize -prefix {derivatives_dir}/{subj}_ses-01_synth_corrected_afni.nii {derivatives_dir}/{subj}_ses-01_synth.nii -Urad 3")


def autorecon1_no_skullstrip(subj, base_dir):
    # perfom autorecon1 without skll stripping
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'mpm_fs_1mm', subj, 'ses-01', 'anat')

    print("Autorecon1")
    os.system("recon-all" +
              " -i " + os.path.join(derivatives_dir, subj + '_ses-01_synth_corrected_afni.nii') +
              " -autorecon1" +
              " -noskullstrip" +
              " -sd " + derivatives_dir +
              " -s " + 'freesurfer' +
              " -parallel")


def skullstrip(subj, base_dir):
    # make skullmask from R2s
    spm_dir = DIRS["SPM_dir"]
    fmri_tools = DIRS["fmri_toolbox"]
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'mpm_fs_1mm', subj, 'ses-01', 'anat')
    mpm_dir = os.path.join(base_dir, 'derivatives', 'mpm', subj, 'ses-01', 'anat')
    file_r1 = os.path.join(mpm_dir, subj + '_ses-01_R1map.nii')
    file_r2s = os.path.join(mpm_dir, subj + '_ses-01_R2smap.nii')

    print("skullstrip mpm")
    os.system(
         f"matlab -nodisplay -nosplash -r \"addpath('{spm_dir}'); addpath('{fmri_tools}'); ft_skullstrip_spm12_2x('{file_r1}','{file_r2s}','{derivatives_dir}','{spm_dir}'); exit\"")

    # bring skullstrip_mask in conformed space (mri_vol2vol, NN)
    transmask = ApplyVolTransform()
    transmask.inputs.source_file = os.path.join(derivatives_dir, 'skull', 'skullstrip_mask.nii')
    transmask.inputs.target_file = os.path.join(derivatives_dir, 'freesurfer', "mri", "orig.mgz")
    transmask.inputs.reg_header = True
    transmask.inputs.interp = "nearest"
    transmask.inputs.transformed_file = os.path.join(derivatives_dir, 'freesurfer', "mri", "skullstrip_mask.nii")
    transmask.inputs.args = "--no-save-reg"
    transmask.run()

    # apply skullstrip mask to T1 and save as brainmask
    multiply_images(os.path.join(derivatives_dir, 'freesurfer', "mri", "T1.mgz"),
                    os.path.join(derivatives_dir, 'freesurfer', "mri", "skullstrip_mask.nii"),
                    os.path.join(derivatives_dir, 'freesurfer', "mri", "brainmask.mgz"))

    multiply_images(os.path.join(derivatives_dir, 'freesurfer', "mri", "T1.mgz"),
                    os.path.join(derivatives_dir, 'freesurfer', "mri", "skullstrip_mask.nii"),
                    os.path.join(derivatives_dir, 'freesurfer', "mri", "brainmask.auto.mgz"))


def autorecon23(subj, base_dir):
    # perform autorecon2,3
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'mpm_fs_1mm', subj, 'ses-01', 'anat')
    print("autorecon2,3")
    os.system("recon-all" +
              " -autorecon2" + " -autorecon3" +
              " -sd " + derivatives_dir +
              " -s " + 'freesurfer' +
              " -parallel")


def smooth_surfaces(subj, base_dir):
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'mpm_fs_1mm', subj, 'ses-01', 'anat')
    subject = 'freesurfer'
    subject_dir = os.path.join(derivatives_dir, subject)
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


def extract_curvature(subj, base_dir):
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'mpm_fs_1mm', subj, 'ses-01', 'anat')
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


def prepare_bem(subj,base_dir):
    import mne
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'mpm_fs_1mm', subj, 'ses-01', 'anat')
    os.environ['SUBJECTS_DIR'] = derivatives_dir
    os.system('echo $SUBJECTS_DIR')
    subject = 'freesurfer'
    # scalp surface reconstruction
    mne.bem.make_scalp_surfaces(subject,
                                subjects_dir=derivatives_dir,
                                force=True,
                                overwrite=True,
                                verbose=True)
    # create BEM
    if subj == 'sub-017':
        preflood = 9
    elif subj  == 'sub-013':
        preflood = 15
    elif subj == 'sub-022':
        preflood = 16
    elif subj == 'sub-032':
        preflood = 12
    else:
        preflood = 11
    mne.bem.make_watershed_bem(subject,
                               subjects_dir=derivatives_dir,
                               overwrite=True,
                               brainmask=os.path.join(derivatives_dir,subject,'mri','brainmask.mgz'),
                               preflood=preflood,
                               verbose=True)


def compute_skull_thickness(subj, base_dir):
    import nibabel
    from scipy.spatial import cKDTree
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'mpm_fs_1mm', subj, 'ses-01', 'anat')

    inner_skull_path = os.path.join(derivatives_dir,'freesurfer','bem','inner_skull.surf')
    outer_skull_path = os.path.join(derivatives_dir,'freesurfer','bem','outer_skull.surf')
    inner_coords, _ = nibabel.freesurfer.read_geometry(inner_skull_path)
    outer_coords, _ = nibabel.freesurfer.read_geometry(outer_skull_path)

    z_min, z_max = np.min(inner_coords[:, 2]), np.max(inner_coords[:, 2])
    z_thresh = z_min + 0.4 * (z_max-z_min)
    inner_cropped = inner_coords[inner_coords[:, 2] > z_thresh]
    outer_cropped = outer_coords[outer_coords[:, 2] > z_thresh]

    outer_tree = cKDTree(outer_cropped)
    distances_in, _ = outer_tree.query(inner_cropped)

    inner_tree = cKDTree(inner_cropped)
    distances_out, _ = inner_tree.query(outer_cropped)

    symmetric_distances = np.concatenate([distances_in, distances_out])
    average_symmetric_thickness = np.mean(symmetric_distances)

    np.save(os.path.join(derivatives_dir,'freesurfer','bem','avg_thickness.npy'),average_symmetric_thickness)


if __name__ == '__main__':
    iid = sys.argv[1]
    print(iid)
    subj = 'sub-0' + iid[2:-1]
    create_synth_image(subj, base_dir)
    autorecon1_no_skullstrip(subj, base_dir)
    skullstrip(subj, base_dir)
    autorecon23(subj, base_dir)
    smooth_surfaces(subj, base_dir)
    extract_curvature(subj, base_dir)
    prepare_bem(subj, base_dir)
    compute_skull_thickness(subj, base_dir)
