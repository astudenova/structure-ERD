"""
Generate equivolumetric cortical surfaces and sample quantitative MPM
metrics onto cortical and superficial white matter surfaces.

Processing steps include:

1. Creation of equivolume cortical surfaces.
2. Generation of a superficial white matter surface by inward normal
  displacement of the white surface.
3. Sampling of R1, R2* and MTsat maps onto cortical layers.
4. Sampling of quantitative maps onto the SWM surface.
5. Projection and smoothing of surface maps in fsaverage space.
6. Resampling of local gyrification index (LGI) measures.
7. Generation of B1-map-based cortical masks.

Inputs
------
- Subject-specific MPM maps (R1, R2*, MTsat, B1)
- FreeSurfer reconstructions
- Optional MP2RAGE-to-MPM surface registrations

Outputs
-------
- Equivolumetric cortical surfaces
- Surface-sampled quantitative MRI metrics
- fsaverage-resampled surface maps
- Local gyrification index (LGI) arrays
- Superficial white matter quantitative maps
- B1-based cortical masks

Notes:
    Needs FREESURFER
"""

import os
import shutil
import sys
from itertools import product
import numpy as np
from fmri_tools.layer.calc_equivol_surf import calc_equivol_surf
from fmri_tools.mapping.map2surface import map2surface
from tools_general import load_json

DIRS = load_json('dirs_files.json',os.getcwd())
base_dir = DIRS["myelinmeeg_base_dir"]


def create_ev_surf(subj, base_dir, mp2rage_surf):
    if mp2rage_surf:
        freesurfer_dir = os.path.join(base_dir, 'derivatives', 'mp2rage_preproc', subj, 'ses-01', 'anat')
        derivatives_dir = os.path.join(base_dir, 'derivatives', 'mp2rage_ev_surf', subj, 'ses-01', 'anat')
    else:
        freesurfer_dir = os.path.join(base_dir, 'derivatives', 'mpm_fs_1mm', subj, 'ses-01', 'anat')
        derivatives_dir = os.path.join(base_dir, 'derivatives', 'mpm_ev_surf', subj, 'ses-01', 'anat')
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

    if mp2rage_surf:
        for hemi in hemis:
            shutil.copy(os.path.join(base_dir, 'derivatives', 'mp2rage_coreg', subj, 'ses-01', 'anat', 'surf', hemi + '.whiteR1_def2'),
                        os.path.join(derivatives_dir, 'freesurfer','surf', hemi + '.white'))
            shutil.copy(os.path.join(base_dir, 'derivatives', 'mp2rage_coreg', subj, 'ses-01', 'anat', 'surf', hemi + '.pialR1_def2'),
                        os.path.join(derivatives_dir, 'freesurfer','surf', hemi + '.pial'))

    else:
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
    freesurfer_dir = os.path.join(base_dir, 'derivatives', 'mp2rage_coreg', subj, 'ses-01', 'anat', 'surf')

    for hemi in ['lh','rh']:
        coords, faces, meta = nib.freesurfer.read_geometry(os.path.join(freesurfer_dir, hemi+'.whiteR1_def2'), read_metadata=True)

        normals = get_surface_normals(coords, faces)
        new_coords = coords - (1.0 * normals)
        nib.freesurfer.write_geometry(os.path.join(freesurfer_dir,hemi+'.whiteR1_def2_lowered'), new_coords, faces, create_stamp='Lowered by 1mm')


def sample_mpm_surf(subj, base_dir, mp2rage_surf):
    mpm_dir = os.path.join(base_dir, 'derivatives', 'mpm', subj, 'ses-01', 'anat')
    if mp2rage_surf:
        derivatives_dir = os.path.join(base_dir, 'derivatives', 'mp2rage_ev_surf', subj, 'ses-01', 'anat')
    else:
        derivatives_dir = os.path.join(base_dir, 'derivatives', 'mpm_ev_surf', subj, 'ses-01', 'anat')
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
            input_vol = os.path.join(mpm_dir,subj+'_ses-01_'+mpm+'.nii')
            if mp2rage_surf:
                map2surface(input_surf=os.path.join(derivatives_dir, 'freesurfer', 'surf', hemi+'.'+depth),
                            input_vol=input_vol,
                            write_output=True,
                            path_output=derivatives_dir,
                            cleanup=True)
            else:
                os.system(f"tkregister2 --mov {input_vol} --s freesurfer --targ {derivatives_dir}/freesurfer/mri/orig.mgz --regheader --reg  {derivatives_dir}/freesurfer/mri/transforms/{mpm}_2lores.dat --noedit")
                os.system(f"mri_vol2surf --mov {input_vol} --reg {derivatives_dir}/freesurfer/mri/transforms/{mpm}_2lores.dat --out {os.path.join(derivatives_dir, f'{hemi}.{subj}_ses-01_{mpm}_{depth}.mgh')} --hemi {hemi} --surf {depth} --out_type mgh --regheader freesurfer")

            # Smooth
            os.system(
                f"mri_surf2surf --hemi {hemi} --s freesurfer --sval {os.path.join(derivatives_dir, f'{hemi}.{subj}_ses-01_{mpm}_{depth}.mgh')} --tval {os.path.join(derivatives_dir, f'{hemi}.{subj}_ses-01_{mpm}_{depth}_sm.mgh')} --nsmooth 3"
            )

            # Resample to fsaverage
            os.system(
                f"mri_surf2surf --srcsubject freesurfer --trgsubject fsaverage --hemi {hemi} --sval {os.path.join(derivatives_dir, f'{hemi}.{subj}_ses-01_{mpm}_{depth}_sm.mgh')} --tval {os.path.join(derivatives_dir, f'{hemi}.{subj}_ses-01_{mpm}_{depth}_sm_fsaverage.mgh')}"
            )

            # Smooth
            os.system(
                f"mri_surf2surf --hemi {hemi} --s fsaverage --sval {os.path.join(derivatives_dir, f'{hemi}.{subj}_ses-01_{mpm}_{depth}_sm_fsaverage.mgh')} --tval {os.path.join(derivatives_dir, f'{hemi}.{subj}_ses-01_{mpm}_{depth}_sm_fsaverage_sm.mgh')} --nsmooth 3"
            )

            # Convert to nii
            os.system(
                f"mri_convert {os.path.join(derivatives_dir, f'{hemi}.{subj}_ses-01_{mpm}_{depth}_sm_fsaverage.mgh')} {os.path.join(derivatives_dir, f'{hemi}.{subj}_ses-01_{mpm}_{depth}_sm_fsaverage.nii')}"
            )


def sample_swm_surf(subj, base_dir,mp2rage_surf):
    mpm_dir = os.path.join(base_dir, 'derivatives', 'mpm', subj, 'ses-01', 'anat')
    if mp2rage_surf:
        derivatives_dir = os.path.join(base_dir, 'derivatives', 'mp2rage_ev_surf', subj, 'ses-01', 'anat')
    else:
        derivatives_dir = os.path.join(base_dir, 'derivatives', 'mpm_ev_surf', subj, 'ses-01', 'anat')
    freesurfer_dir = os.path.join(base_dir, 'derivatives', 'mp2rage_coreg', subj, 'ses-01', 'anat', 'surf')
    os.environ['SUBJECTS_DIR'] = derivatives_dir
    os.system('echo $SUBJECTS_DIR')

    hemis = ["lh", "rh"]
    mpms = ["R1map", "R2smap", "MTsat"]

    for hemi in hemis:
        shutil.copy(os.path.join(freesurfer_dir, hemi+'.whiteR1_def2_lowered'),
                    os.path.join(derivatives_dir, 'freesurfer', 'surf',hemi+'.white_lowered'))
    for hemi in hemis:
        for mpm in mpms:
            # sample on surface
            input_vol = os.path.join(mpm_dir,subj+'_ses-01_'+mpm+'.nii')
            if mp2rage_surf:
                map2surface(input_surf=os.path.join(derivatives_dir, 'freesurfer', 'surf', hemi+'.white_lowered'),
                            input_vol=input_vol,
                            write_output=True,
                            path_output=derivatives_dir,
                            cleanup=True)
                shutil.copy(os.path.join(derivatives_dir, hemi+'.'+subj+'_ses-01_'+mpm+'_white_lowered.mgh'),
                            os.path.join(derivatives_dir, hemi+'.'+subj+'_ses-01_'+mpm+'_swm.mgh'))
            else:

                os.system(f"tkregister2 --mov {input_vol} --s freesurfer --targ {derivatives_dir}/freesurfer/mri/orig.mgz --regheader --reg  {derivatives_dir}/freesurfer/mri/transforms/{mpm}_2lores.dat --noedit")
                os.system(f"mri_vol2surf --mov {input_vol} --reg {derivatives_dir}/freesurfer/mri/transforms/{mpm}_2lores.dat --out {os.path.join(derivatives_dir, f'{hemi}.{subj}_ses-01_{mpm}_swm.mgh')} --hemi {hemi} --surf white_lowered --out_type mgh --regheader freesurfer")

            # Smooth
            os.system(
                f"mri_surf2surf --hemi {hemi} --s freesurfer --sval {os.path.join(derivatives_dir, f'{hemi}.{subj}_ses-01_{mpm}_swm.mgh')} --tval {os.path.join(derivatives_dir, f'{hemi}.{subj}_ses-01_{mpm}_swm_sm.mgh')} --nsmooth 3"
            )

            # Resample to fsaverage
            os.system(
                f"mri_surf2surf --srcsubject freesurfer --trgsubject fsaverage --hemi {hemi} --sval {os.path.join(derivatives_dir, f'{hemi}.{subj}_ses-01_{mpm}_swm_sm.mgh')} --tval {os.path.join(derivatives_dir, f'{hemi}.{subj}_ses-01_{mpm}_swm_sm_fsaverage.mgh')}"
            )

            # Smooth
            os.system(
                f"mri_surf2surf --hemi {hemi} --s fsaverage --sval {os.path.join(derivatives_dir, f'{hemi}.{subj}_ses-01_{mpm}_swm_sm_fsaverage.mgh')} --tval {os.path.join(derivatives_dir, f'{hemi}.{subj}_ses-01_{mpm}_swm_sm_fsaverage_sm.mgh')} --nsmooth 3"
            )

            # Convert to nii
            os.system(
                f"mri_convert {os.path.join(derivatives_dir, f'{hemi}.{subj}_ses-01_{mpm}_swm_sm_fsaverage.mgh')} {os.path.join(derivatives_dir, f'{hemi}.{subj}_ses-01_{mpm}_swm_sm_fsaverage.nii')}"
            )


def resample_lgi(subj, base_dir, mp2rage_surf):
    import mne
    if mp2rage_surf:
        derivatives_dir = os.path.join(base_dir, 'derivatives', 'mp2rage_ev_surf', subj, 'ses-01', 'anat')
    else:
        derivatives_dir = os.path.join(base_dir, 'derivatives', 'mpm_ev_surf', subj, 'ses-01', 'anat')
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


def create_b1map_mask(subj, base_dir, mp2rage_surf):
    mpm_dir = os.path.join(base_dir, 'derivatives', 'mpm', subj, 'ses-01', 'anat')
    if mp2rage_surf:
        derivatives_dir = os.path.join(base_dir, 'derivatives', 'mp2rage_ev_surf', subj, 'ses-01', 'anat')
    else:
        derivatives_dir = os.path.join(base_dir, 'derivatives', 'mpm_ev_surf', subj, 'ses-01', 'anat')
    os.environ['SUBJECTS_DIR'] = derivatives_dir
    os.system('echo $SUBJECTS_DIR')

    hemis = ["lh", "rh"]
    mpm = "B1map"
    depth = "layer5"
    for hemi in hemis:
        # sample on surface
        input_vol = os.path.join(mpm_dir, 'B1mapCalc', subj + '_ses-01_acq-tr2_echo-2_TB1AFI_' + mpm + '.nii')
        if mp2rage_surf:
            map2surface(input_surf=os.path.join(derivatives_dir, 'freesurfer', 'surf', hemi+'.'+depth),
                        input_vol=input_vol,
                        write_output=True,
                        path_output=derivatives_dir,
                        cleanup=True)
            os.rename(os.path.join(derivatives_dir,
                                   hemi + '.' + subj + '_ses-01_acq-tr2_echo-2_TB1AFI_' + mpm + '_' + depth + '.mgh'),
                      os.path.join(derivatives_dir, hemi + '.' + subj + '_ses-01_' + mpm + '_' + depth + '.mgh'))
        else:
            os.system(f"tkregister2 --mov {input_vol} --s freesurfer --targ {derivatives_dir}/freesurfer/mri/orig.mgz --regheader --reg  {derivatives_dir}/freesurfer/mri/transforms/{mpm}_2lores.dat --noedit")
            os.system(f"mri_vol2surf --mov {input_vol} --reg {derivatives_dir}/freesurfer/mri/transforms/{mpm}_2lores.dat --out {os.path.join(derivatives_dir, f'{hemi}.{subj}_ses-01_{mpm}_{depth}.mgh')} --hemi {hemi} --surf {depth} --out_type mgh --regheader freesurfer")

        # Smooth
        os.system(
            f"mri_surf2surf --hemi {hemi} --s freesurfer --sval {os.path.join(derivatives_dir, f'{hemi}.{subj}_ses-01_{mpm}_{depth}.mgh')} --tval {os.path.join(derivatives_dir, f'{hemi}.{subj}_ses-01_{mpm}_{depth}_sm.mgh')} --nsmooth 3"
        )
        # resample to fsaverage
        os.system(
            f"mri_surf2surf --srcsubject freesurfer --trgsubject fsaverage --hemi {hemi} --sval {os.path.join(derivatives_dir, f'{hemi}.{subj}_ses-01_{mpm}_{depth}_sm.mgh')} --tval {os.path.join(derivatives_dir, f'{hemi}.{subj}_ses-01_{mpm}_{depth}_sm_fsaverage.mgh')}"
        )

        # Smooth
        os.system(
            f"mri_surf2surf --hemi {hemi} --s fsaverage --sval {os.path.join(derivatives_dir, f'{hemi}.{subj}_ses-01_{mpm}_{depth}_sm_fsaverage.mgh')} --tval {os.path.join(derivatives_dir, f'{hemi}.{subj}_ses-01_{mpm}_{depth}_sm_fsaverage_sm.mgh')} --nsmooth 3"
        )

        # Convert to nii
        os.system(
            f"mri_convert {os.path.join(derivatives_dir, f'{hemi}.{subj}_ses-01_{mpm}_{depth}_sm_fsaverage.mgh')} {os.path.join(derivatives_dir, f'{hemi}.{subj}_ses-01_{mpm}_{depth}_sm_fsaverage.nii')}"
        )

        os.system(f"mri_binarize --i {os.path.join(derivatives_dir, f'{hemi}.{subj}_ses-01_{mpm}_{depth}_sm_fsaverage_sm.mgh')} --min 60 --o {os.path.join(derivatives_dir, f'{hemi}.{subj}_ses-01_{mpm}_{depth}_sm_fsaverage_sm_mask.mgh')}")


if __name__ == '__main__':
    iid = sys.argv[1]
    print(iid)
    subj = 'sub-0' + iid[2:-1]

    create_ev_surf(subj, base_dir, mp2rage_surf=True)
    sample_mpm_surf(subj, base_dir, mp2rage_surf=True)
    create_b1map_mask(subj, base_dir, mp2rage_surf=True)
    resample_lgi(subj, base_dir, mp2rage_surf=True)

    create_swm_surf(subj, base_dir)
    sample_swm_surf(subj, base_dir, mp2rage_surf=True)