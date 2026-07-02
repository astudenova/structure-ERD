"""
Surface reconstruction and morphometric preprocessing pipeline for quantitative MRI.

Pipeline overview
-----------------
1. Create a synthetic T1-weighted image from R1 and PD maps.
2. Run FreeSurfer autorecon1 without skull stripping.
3. Perform custom skull stripping using SPM.
4. Run FreeSurfer autorecon2 and autorecon3.
5. Smooth white and pial cortical surfaces.
6. Recompute curvature, ribbon, and cortical thickness files.
7. Extract local gyrification index (LGI) curvature values.

Inputs
------
For each subject:
- derivatives/mpm/<subj>/anat/<subj>_R1map.nii
- derivatives/mpm/<subj>/anat/<subj>_PDmap.nii

Outputs
-------
Generated files are stored in:
- derivatives/mpm_fs_1mm/<subj>/anat/
"""
import os
import shutil
import sys
import numpy as np
from fmri_tools.segmentation.get_ribbon_fsurf import get_ribbon_fsurf
from fmri_tools.segmentation.get_thickness_fsurf import get_thickness_fsurf
from fmri_tools.surface.get_curvature import get_curvature
from fmri_tools.surface.smooth_surface import smooth_surface
from tools_general import load_json

DIRS = load_json('dirs_files.json',os.getcwd())
base_dir = DIRS['delay_base_dir']


def create_synth_image(subj, base_dir):
    # Create synthetic image from R1 and PD
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'mpm_fs_1mm', subj, 'anat')
    if not os.path.exists(derivatives_dir):
        os.makedirs(derivatives_dir)  # Create target directory if it doesn't exist
    mpm_dir = os.path.join(base_dir, 'derivatives', 'mpm', subj, 'anat')
    file_r1 = os.path.join(mpm_dir, subj + '_R1map.nii')
    file_pd = os.path.join(mpm_dir, subj + '_PDmap.nii')
    # Copy R1 and PD to current dir
    shutil.copyfile(file_r1, os.path.join(derivatives_dir, subj + '_R1map.nii'))
    shutil.copyfile(file_pd, os.path.join(derivatives_dir, subj + '_PDmap.nii'))

    # Remove negative values and scale PD
    os.system(
        f"3dcalc -a {derivatives_dir}/{subj}_PDmap.nii "
        f"-prefix {derivatives_dir}/{subj}_PDmap-noneg-scale.nii "
        f"-expr '(a*step(a))*100' -overwrite"
    )

    # Process R1 volume
    os.system(
        f"3dcalc -a {derivatives_dir}/{subj}_R1map.nii "
        f"-prefix {derivatives_dir}/{subj}_T1map.nii "
        f"-expr '1000/a' -overwrite"
    )

    os.system(
        f"3dcalc -a {derivatives_dir}/{subj}_T1map.nii "
        f"-prefix {derivatives_dir}/{subj}_T1map-mask.nii "
        f"-expr 'within(a,0,8000)' -overwrite"
    )

    os.system(
        f"3dcalc -a {derivatives_dir}/{subj}_T1map-mask.nii "
        f"-b {derivatives_dir}/{subj}_T1map.nii "
        f"-prefix {derivatives_dir}/{subj}_T1map-trunc.nii "
        f"-expr 'a*b' -overwrite"
    )

    # Synthesize MRI
    os.system(
        f"mri_synthesize -w 20 30 2.5 "
        f"{derivatives_dir}/{subj}_T1map-trunc.nii "
        f"{derivatives_dir}/{subj}_PDmap-noneg-scale.nii "
        f"{derivatives_dir}/{subj}_synth.nii"
    )

    # Rescale
    os.system(f"3dcalc -a {derivatives_dir}/{subj}_synth.nii -prefix {derivatives_dir}/{subj}-synth-trunc-scale.nii.gz -expr '(a*(within(a,0,820))/4)' -overwrite")


def autorecon1_no_skullstrip(subj, base_dir):
    # perfom autorecon1 without skull stripping
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'mpm_fs_1mm', subj, 'anat')

    print("Autorecon1")
    os.system("recon-all" +
              " -i " + os.path.join(derivatives_dir, subj + '-synth-trunc-scale.nii.gz') +
              " -autorecon1" +
              " -noskullstrip" +
              " -sd " + derivatives_dir +
              " -s " + 'freesurfer' +
              " -parallel")


def skullstrip(subj, base_dir):
    # make skullmask from R1/R2s
    spm_dir = DIRS["SPM_dir"]
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'mpm_fs_1mm')

    print("skullstrip mpm")
    os.system(f"mri_convert {derivatives_dir}/{subj}/anat/freesurfer/mri/T1.mgz {derivatives_dir}/{subj}/anat/freesurfer/mri/T1.nii")
    os.system(
         f"matlab -nodisplay -nosplash -r \"addpath('{spm_dir}'); addpath('{os.getcwd()}'); maskingSPM_Script('{subj}','{derivatives_dir}','{spm_dir}'); exit\"")

    os.system(
        f"mri_convert {derivatives_dir}/{subj}/anat/freesurfer/mri/brainmask.nii {derivatives_dir}/{subj}/anat/freesurfer/mri/brainmask.mgz")
    os.system(
        f"mri_convert {derivatives_dir}/{subj}/anat/freesurfer/mri/brainmask.nii {derivatives_dir}/{subj}/anat/freesurfer/mri/brain.mgz")


def autorecon23(subj, base_dir):
    # perform autorecon2,3
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'mpm_fs_1mm', subj, 'anat')
    print("autorecon2,3")
    os.system("recon-all" +
              " -autorecon2" + " -autorecon3" +
              " -sd " + derivatives_dir +
              " -s " + 'freesurfer' +
              " -parallel")


def smooth_surfaces(subj, base_dir):
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'mpm_fs_1mm', subj, 'anat')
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
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'mpm_fs_1mm', subj, 'anat')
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
    subj = sys.argv[1]
    create_synth_image(subj, base_dir)
    autorecon1_no_skullstrip(subj, base_dir)
    skullstrip(subj, base_dir)
    autorecon23(subj, base_dir)
    smooth_surfaces(subj, base_dir)
    extract_curvature(subj, base_dir)

