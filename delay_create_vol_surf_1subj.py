"""
Equivolume surface generation and quantitative MRI surface sampling pipeline.

Pipeline steps
--------------
1. Copy FreeSurfer reconstruction outputs into an analysis directory.
2. Generate equivolumetric intracortical surfaces.
3. Create a lowered white surface for SWM sampling.
4. Sample quantitative MRI maps (R1, R2*, MTsat) across cortical depth.
5. Smooth and resample surface data to fsaverage space.
6. Generate SWM-specific surface sampling based on lowered white surface.
7. Compute and resample local gyrification index (LGI).
8. Create and threshold B1 maps for masking purposes.

Inputs
------
- Subject FreeSurfer reconstructions in:
  derivatives/mpm_fs_1mm/<subj>/anat/freesurfer/
- Quantitative MRI maps in:
  derivatives/mpm/<subj>/anat/

Outputs
-------
- Equivolume surfaces
- Surface-sampled MPMs across cortical depth
- SWM surface projections
- fsaverage-resampled surface maps
- LGI curvature metrics
- B1 mask surfaces

Notes:
activate FREESURFER and python environments
"""
import os
import shutil
import sys
from itertools import product
import numpy as np
from fmri_tools.layer.calc_equivol_surf import calc_equivol_surf
from tools_general import load_json

DIRS = load_json('dirs_files.json',os.getcwd())
base_dir = DIRS['delay_base_dir']




def create_ev_surf(subj, base_dir):
    freesurfer_dir = os.path.join(base_dir, 'derivatives', 'mpm_fs_1mm', subj, 'anat')
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'mpm_ev_surf', subj, 'anat')
    print('Current freesurfer dir:')
    print(freesurfer_dir)
    print('Current derivatives dir:')
    print(derivatives_dir)

    os.environ['SUBJECTS_DIR'] = derivatives_dir
    os.system('echo $SUBJECTS_DIR')
    if not os.path.exists(derivatives_dir):
        os.makedirs(derivatives_dir)  # Create target directory if it doesn't exist
    hemis = ["lh", "rh"]
    # copy surf directory and substitute surf from coregistration
    if not os.path.exists(os.path.join(derivatives_dir, 'freesurfer', 'surf')):
        os.makedirs(os.path.join(derivatives_dir, 'freesurfer', 'surf'))
    shutil.copytree(os.path.join(freesurfer_dir, 'freesurfer', 'surf'),
                os.path.join(derivatives_dir, 'freesurfer', 'surf'), dirs_exist_ok=True)

    shutil.copytree(os.path.join(freesurfer_dir, 'freesurfer', 'mri'),
                        os.path.join(derivatives_dir, 'freesurfer', 'mri'), dirs_exist_ok=True)
    for hemi in hemis:
        # Create equivolume surfaces
        print("Compute volumetric layers")
        calc_equivol_surf(file_white=os.path.join(derivatives_dir, 'freesurfer', 'surf', f'{hemi}.white'),
                          file_pial=os.path.join(derivatives_dir, 'freesurfer', 'surf', f'{hemi}.pial'),
                          n_surfs=11,
                          factor=0,
                          niter=0,
                          hemi=hemi,
                          path_output=os.path.join(derivatives_dir, 'freesurfer', 'surf'))


def get_surface_normals(coords, faces):
    tris = coords[faces]
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    v_normals = np.zeros(coords.shape)
    for i in range(3):
        np.add.at(v_normals, faces[:, i], n)
    # Normalize to unit length
    norms = np.linalg.norm(v_normals, axis=1)
    return v_normals / norms[:, np.newaxis]


def create_swm_surf(subj, base_dir):
    import nibabel as nib
    freesurfer_dir = os.path.join(base_dir, 'derivatives', 'mpm_fs_1mm', subj, 'anat')

    for hemi in ['lh','rh']:
        coords, faces, meta = nib.freesurfer.read_geometry(os.path.join(freesurfer_dir, 'freesurfer', 'surf',hemi+'.white'), read_metadata=True)

        normals = get_surface_normals(coords, faces)
        new_coords = coords - (1.0 * normals)
        nib.freesurfer.write_geometry(os.path.join(freesurfer_dir, 'freesurfer', 'surf',hemi+'.white_lowered'), new_coords, faces, create_stamp='Lowered by 1mm')


def sample_mpm_surf(subj, base_dir):
    mpm_dir = os.path.join(base_dir, 'derivatives', 'mpm', subj,'anat')
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'mpm_ev_surf', subj,  'anat')
    os.environ['SUBJECTS_DIR'] = derivatives_dir
    os.system('echo $SUBJECTS_DIR')
    fsaverage_dir = DIRS["fsaverage_dir"]
    try:
        os.symlink(fsaverage_dir, os.path.join(derivatives_dir,'fsaverage'))
    except:
        print('link to fsaverage already exists')

    hemis = ["lh", "rh"]
    depths = [
        "layer0", "layer1", "layer2", "layer3", "layer4",
        "layer5", "layer6", "layer7", "layer8", "layer9", "layer10"
    ]
    mpms = ["R1map", "R2smap", "MTsat"]
    for hemi in hemis:
        for depth, mpm in product(depths, mpms):
            # sample on surface
            input_vol = os.path.join(mpm_dir,subj+'_'+mpm+'.nii')
            os.system(f"tkregister2 --mov {input_vol} --s freesurfer --targ {derivatives_dir}/freesurfer/mri/orig.mgz --regheader --reg  {derivatives_dir}/freesurfer/mri/transforms/{mpm}_2lores.dat --noedit")
            os.system(f"mri_vol2surf --mov {input_vol} --reg {derivatives_dir}/freesurfer/mri/transforms/{mpm}_2lores.dat --out {os.path.join(derivatives_dir, f'{hemi}.{subj}_{mpm}_{depth}.mgh')} --hemi {hemi} --surf {depth} --out_type mgh --regheader freesurfer")

            # Smooth
            os.system(
                f"mri_surf2surf --hemi {hemi} --s freesurfer --sval {os.path.join(derivatives_dir, f'{hemi}.{subj}_{mpm}_{depth}.mgh')} --tval {os.path.join(derivatives_dir, f'{hemi}.{subj}_{mpm}_{depth}_sm.mgh')} --nsmooth 3"
            )

            # Resample to fsaverage
            os.system(
                f"mri_surf2surf --srcsubject freesurfer --trgsubject fsaverage --hemi {hemi} --sval {os.path.join(derivatives_dir, f'{hemi}.{subj}_{mpm}_{depth}_sm.mgh')} --tval {os.path.join(derivatives_dir, f'{hemi}.{subj}_{mpm}_{depth}_sm_fsaverage.mgh')}"
            )

            # Smooth
            os.system(
                f"mri_surf2surf --hemi {hemi} --s fsaverage --sval {os.path.join(derivatives_dir, f'{hemi}.{subj}_{mpm}_{depth}_sm_fsaverage.mgh')} --tval {os.path.join(derivatives_dir, f'{hemi}.{subj}_{mpm}_{depth}_sm_fsaverage_sm.mgh')} --nsmooth 3"
            )

            # Convert to nii
            os.system(
                f"mri_convert {os.path.join(derivatives_dir, f'{hemi}.{subj}_{mpm}_{depth}_sm_fsaverage.mgh')} {os.path.join(derivatives_dir, f'{hemi}.{subj}_{mpm}_{depth}_sm_fsaverage.nii')}"
            )


def sample_swm_surf(subj, base_dir):
    mpm_dir = os.path.join(base_dir, 'derivatives', 'mpm', subj,'anat')
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'mpm_ev_surf', subj,  'anat')
    freesurfer_dir = os.path.join(base_dir, 'derivatives', 'mpm_fs_1mm', subj, 'anat')
    os.environ['SUBJECTS_DIR'] = derivatives_dir
    os.system('echo $SUBJECTS_DIR')
    fsaverage_dir = DIRS["fsaverage_dir"]
    try:
        os.symlink(fsaverage_dir, os.path.join(derivatives_dir,'fsaverage'))
    except:
        print('link to fsaverage already exists')


    hemis = ["lh", "rh"]
    mpms = ["R1map", "R2smap", "MTsat"]

    for hemi in hemis:
        shutil.copy(os.path.join(freesurfer_dir, 'freesurfer', 'surf',hemi+'.white_lowered'),
                    os.path.join(derivatives_dir, 'freesurfer', 'surf',hemi+'.white_lowered'))
    for hemi in hemis:
        for mpm in mpms:
            # sample on surface
            input_vol = os.path.join(mpm_dir,subj+'_'+mpm+'.nii')
            os.system(f"tkregister2 --mov {input_vol} --s freesurfer --targ {derivatives_dir}/freesurfer/mri/orig.mgz --regheader --reg  {derivatives_dir}/freesurfer/mri/transforms/{mpm}_2lores.dat --noedit")
            os.system(f"mri_vol2surf --mov {input_vol} --reg {derivatives_dir}/freesurfer/mri/transforms/{mpm}_2lores.dat --out {os.path.join(derivatives_dir, f'{hemi}.{subj}_{mpm}_swm.mgh')} --hemi {hemi} --surf white_lowered --out_type mgh --regheader freesurfer")

            # Smooth
            os.system(
                f"mri_surf2surf --hemi {hemi} --s freesurfer --sval {os.path.join(derivatives_dir, f'{hemi}.{subj}_{mpm}_swm.mgh')} --tval {os.path.join(derivatives_dir, f'{hemi}.{subj}_{mpm}_swm_sm.mgh')} --nsmooth 3"
            )

            # Resample to fsaverage
            os.system(
                f"mri_surf2surf --srcsubject freesurfer --trgsubject fsaverage --hemi {hemi} --sval {os.path.join(derivatives_dir, f'{hemi}.{subj}_{mpm}_swm_sm.mgh')} --tval {os.path.join(derivatives_dir, f'{hemi}.{subj}_{mpm}_swm_sm_fsaverage.mgh')}"
            )

            # Smooth
            os.system(
                f"mri_surf2surf --hemi {hemi} --s fsaverage --sval {os.path.join(derivatives_dir, f'{hemi}.{subj}_{mpm}_swm_sm_fsaverage.mgh')} --tval {os.path.join(derivatives_dir, f'{hemi}.{subj}_{mpm}_swm_sm_fsaverage_sm.mgh')} --nsmooth 3"
            )

            # Convert to nii
            os.system(
                f"mri_convert {os.path.join(derivatives_dir, f'{hemi}.{subj}_{mpm}_swm_sm_fsaverage.mgh')} {os.path.join(derivatives_dir, f'{hemi}.{subj}_{mpm}_swm_sm_fsaverage.nii')}"
            )


def resample_lgi(subj, base_dir):
    import mne
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'mpm_ev_surf', subj, 'anat')
    os.environ['SUBJECTS_DIR'] = derivatives_dir
    os.system('echo $SUBJECTS_DIR')

    hemis = ["lh", "rh"]

    for hemi in hemis:
        # Resample to fsaverage

        os.system(f"mris_convert -c {os.path.join(derivatives_dir,'freesurfer', 'surf', f'{hemi}.pial_lgi.asc')} {os.path.join(derivatives_dir,'freesurfer', 'surf', f'{hemi}.pial')} {os.path.join(derivatives_dir,'freesurfer', 'surf', f'{hemi}.pial_lgi')}")

        os.system(f"mri_convert {os.path.join(derivatives_dir,'freesurfer', 'surf', f'{hemi}.pial_lgi')} {os.path.join(derivatives_dir,'freesurfer', 'surf', f'{hemi}.pial_lgi.mgz')}")

        os.system(
            f"mri_surf2surf --srcsubject freesurfer --trgsubject fsaverage --hemi {hemi} --sval {os.path.join(derivatives_dir,'freesurfer', 'surf', f'{hemi}.pial_lgi.mgz')} --tval {os.path.join(derivatives_dir,'freesurfer', 'surf', f'{hemi}.fsaverage.pial_lgi.mgz')}"
        )


        os.system(f"mris_convert -c {derivatives_dir}/freesurfer/surf/{hemi}.fsaverage.pial_lgi.mgz {derivatives_dir}/fsaverage/surf/{hemi}.pial {derivatives_dir}/freesurfer/surf/{hemi}.fsaverage.pial_lgi.asc")

        # Load curvature data
        curvature_data = np.loadtxt(f'{derivatives_dir}/freesurfer/surf/{hemi}.fsaverage.pial_lgi.asc', skiprows=2)  # Skip the first two header lines

        # Extract curvature values (last column typically contains the curvature values)
        np.save(f'{derivatives_dir}/freesurfer/surf/{hemi}.fsaverage.pial_lgi.npy', curvature_data[:, -1])

        # downsample
        src = mne.setup_source_space('fsaverage', spacing='oct6', subjects_dir=DIRS["subjects_dir_fs"], add_dist=False, n_jobs=10)
        mask = src[0]['vertno'] if hemi=='lh' else src[1]['vertno']
        # save
        np.save(f'{derivatives_dir}/freesurfer/surf/{hemi}.fsaverage.pial_lgi_8k.npy', curvature_data[:, -1][mask])


def create_b1map_mask(subj, base_dir):
    mpm_dir = os.path.join(base_dir, 'derivatives', 'mpm', subj, 'anat')
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'mpm_ev_surf', subj, 'anat')
    os.environ['SUBJECTS_DIR'] = derivatives_dir
    os.system('echo $SUBJECTS_DIR')

    hemis = ["lh", "rh"]
    mpm = "B1map"
    depth = "layer5"
    for hemi in hemis:
        # sample on surface
        input_vol = os.path.join(mpm_dir, 'B1mapCalc', subj + '_acq-SE_fa-1_B1plus_' + mpm + '.nii')
        os.system(f"tkregister2 --mov {input_vol} --s freesurfer --targ {derivatives_dir}/freesurfer/mri/orig.mgz --regheader --reg  {derivatives_dir}/freesurfer/mri/transforms/{mpm}_2lores.dat --noedit")
        os.system(f"mri_vol2surf --mov {input_vol} --reg {derivatives_dir}/freesurfer/mri/transforms/{mpm}_2lores.dat --out {os.path.join(derivatives_dir, f'{hemi}.{subj}_{mpm}_{depth}.mgh')} --hemi {hemi} --surf {depth} --out_type mgh --regheader freesurfer")

        # Smooth
        os.system(
            f"mri_surf2surf --hemi {hemi} --s freesurfer --sval {os.path.join(derivatives_dir, f'{hemi}.{subj}_{mpm}_{depth}.mgh')} --tval {os.path.join(derivatives_dir, f'{hemi}.{subj}_{mpm}_{depth}_sm.mgh')} --nsmooth 3"
        )
        # resample to fsaverage
        os.system(
            f"mri_surf2surf --srcsubject freesurfer --trgsubject fsaverage --hemi {hemi} --sval {os.path.join(derivatives_dir, f'{hemi}.{subj}_{mpm}_{depth}_sm.mgh')} --tval {os.path.join(derivatives_dir, f'{hemi}.{subj}_{mpm}_{depth}_sm_fsaverage.mgh')}"
        )

        # Smooth
        os.system(
            f"mri_surf2surf --hemi {hemi} --s fsaverage --sval {os.path.join(derivatives_dir, f'{hemi}.{subj}_{mpm}_{depth}_sm_fsaverage.mgh')} --tval {os.path.join(derivatives_dir, f'{hemi}.{subj}_{mpm}_{depth}_sm_fsaverage_sm.mgh')} --nsmooth 3"
        )

        # Convert to nii
        os.system(
            f"mri_convert {os.path.join(derivatives_dir, f'{hemi}.{subj}_{mpm}_{depth}_sm_fsaverage.mgh')} {os.path.join(derivatives_dir, f'{hemi}.{subj}_{mpm}_{depth}_sm_fsaverage.nii')}"
        )

        os.system(f"mri_binarize --i {os.path.join(derivatives_dir, f'{hemi}.{subj}_{mpm}_{depth}_sm_fsaverage_sm.mgh')} --min 60 --o {os.path.join(derivatives_dir, f'{hemi}.{subj}_{mpm}_{depth}_sm_fsaverage_sm_mask.mgh')}")


if __name__ == '__main__':
    subj = sys.argv[1]
    create_ev_surf(subj, base_dir)
    create_swm_surf(subj, base_dir)
    sample_mpm_surf(subj, base_dir)
    sample_swm_surf(subj, base_dir)
    create_b1map_mask(subj, base_dir)
    resample_lgi(subj, base_dir)
