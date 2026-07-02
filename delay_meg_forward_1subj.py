"""
The script was adapted based on https://github.com/Cogitate-consortium/cogitate-msp1

MRI-MEG coregistration and forward modeling pipeline using MNE-Python.

Processing steps
----------------
1. Skull thickness estimation
    - Load inner and outer skull surfaces
    - Compute symmetric nearest-neighbor distances
    - Estimate average skull thickness

2. Boundary Element Model (BEM) preparation
    - Generate single-layer BEM model
    - Compute BEM solution
    - Save and visualize BEM surfaces

3. MRI-MEG coregistration
    - Automatic fiducial alignment
    - Iterative Closest Point (ICP) refinement
    - Head shape outlier rejection
    - Transformation matrix estimation

4. Manual coregistration refinement
    - Interactive GUI-based adjustment
    - Fiducial correction and ICP refinement

5. Coregistration visualization
    - Visualization of digitized head points in MRI space
    - Surface rendering and screenshot export

6. Source space generation
    - Surface source space (oct6 decimation)
    - Volume source space inside inner skull

7. Forward solution computation
    - MEG forward operator generation
    - BEM, source space, and transformation integration

Required Freesurfer outputs
---------------------------
The following Freesurfer files are required:
    - bem/inner_skull.surf
    - bem/outer_skull.surf
    - surf/lh.seghead
    - mri/T1.mgz

Outputs
-------
Generated outputs include:
    - BEM solutions (*.fif)
    - MRI-MEG transformation matrices (*-trans.fif)
    - Surface and volume source spaces
    - Forward operators (*-fwd.fif)
    - Coregistration figures
    - Skull thickness estimates

Notes
-----
- The pipeline assumes Freesurfer subject reconstructions are completed.
"""
import os
import sys
import nibabel
import numpy as np
from matplotlib import pyplot as plt
import mne
from scipy import linalg
from tools_general import load_json

mne.viz.set_3d_options(antialias=False)

DIRS = load_json('dirs_files.json', os.getcwd())
base_dir = DIRS['delay_base_dir_derivatives']
base_dir_meg = os.path.join(base_dir,'meg_preproc')
base_dir_mri = os.path.join(base_dir,'mprage')

def compute_skull_thickness(subj, base_dir):
    from scipy.spatial import cKDTree
    derivatives_dir = os.path.join(base_dir, 'mprage', subj)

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


def prepare_bem(subj, base_dir):
    """
    Load MP2RAGE, compute bem model, plot and save bem model
    :param str subj: participant identifier in BIDS
    :param str base_dir_meg: root directory with preprocessed MEG
    :param str base_dir_mri: root directory with preprocessed MPRAGE
    """
    mri_dir = os.path.join(base_dir,'mprage', subj)
    derivatives_dir = os.path.join(base_dir, 'meg_preproc',subj, "anat")
    if not os.path.exists(derivatives_dir):
        os.makedirs(derivatives_dir)
    derivatives_dir_fig = os.path.join(derivatives_dir, "figures")
    if not os.path.exists(derivatives_dir_fig):
        os.makedirs(derivatives_dir_fig)

    conductivity = (0.3,)
    model = mne.make_bem_model('freesurfer',
                               ico=4,
                               conductivity=conductivity,
                               subjects_dir=mri_dir)

    # Finally, the BEM solution is derived from the BEM model
    bem = mne.make_bem_solution(model)

    # Save data
    fname_bem = os.path.join(derivatives_dir, subj + "_bem-sol.fif")
    mne.write_bem_solution(fname_bem,
                           bem,
                           overwrite=True)

    # Visualize the BEM
    fig = mne.viz.plot_bem(subject='freesurfer',
                           subjects_dir=mri_dir,
                           orientation='coronal')

    # Save figure
    fname_figure = os.path.join(derivatives_dir_fig, subj + "_bem-sol.png")
    fig.savefig(fname_figure)
    plt.close()


def coreg(subj, base_dir_mri, base_dir_meg):
    """
    Coregistration

    Adapted from tutorial: https://www.slideshare.net/mne-python/mnepython-coregistration

    As a first estimate, perform automatic coregistration
    :param str subj: participant identifier in BIDS
    :param str base_dir_meg: root directory with preprocessed MEG
    :param str base_dir_mri: root directory with preprocessed MPRAGE
    """
    mri_dir = os.path.join(base_dir_mri, subj)
    derivatives_dir = os.path.join(base_dir_meg, subj, "anat")
    derivatives_dir_fig = os.path.join(derivatives_dir, "figures")
    # Automated coregistration
    raw = mne.io.read_raw(os.path.join(base_dir_meg, subj, 'meg',
                                        subj + '_task-aud-vis_run-1_sss_anot_filt_ica_raw.fif'))
    fiducials = "estimated"  # get fiducials from fsaverage #mne.io.read_fiducials(os.path.join(mri_dir,'freesurfer','bem','freesurfer-fiducials.fif'))[0]
    coreg = mne.coreg.Coregistration(raw.info, 'freesurfer', mri_dir, fiducials=fiducials)

    # Fit using 3 fiducial points
    coreg.fit_fiducials(verbose=True)

    # Refine the transformation using the Iterative Closest Point (ICP) algorithm
    coreg.fit_icp(n_iterations=100, nasion_weight=10., hsp_weight=10., verbose=True)

    # Remove outlier points
    coreg.omit_head_shape_points(distance=2. / 1000)

    # Do a final coregistration fit
    coreg.fit_icp(n_iterations=100, nasion_weight=10., verbose=True)

    # Compute the distance error
    dists = coreg.compute_dig_mri_distances() * 1e3  # in mm
    print(
        f"Distance between HSP and MRI (mean/min/max):\n{np.mean(dists):.2f} mm "
        f"/ {np.min(dists):.2f} mm / {np.max(dists):.2f} mm"
    )

    plt.hist(dists, bins=50)
    plt.title(f"Distance between HSP and MRI (mean/min/max):\n{np.mean(dists):.2f} mm "
              f"/ {np.min(dists):.2f} mm / {np.max(dists):.2f} mm")
    plt.savefig(
        os.path.join(derivatives_dir_fig, subj + '_dists.png'))
    plt.close()

    # Save transformation matrix
    fname_trans = os.path.join(derivatives_dir,
                               subj + '-trans.fif')
    mne.write_trans(fname_trans, coreg.trans, overwrite=True)


def manual_coreg(subj, base_dir_mri, base_dir_meg):
    """
    Tune coregistration manually
    :param str subj: participant identifier in BIDS
    :param str base_dir_meg: root directory with preprocessed MEG
    :param str base_dir_mri: root directory with preprocessed MPRAGE

    The sequence in GUI:
    1. Manually adjust each fiducial points
    2. Lock fiducials and save them
    3. Increase nasion weight to 20
    4. Fit fiducials
    5. Fit ICP
    6. Omit ICP with 3mm distance
    7. Fit fiducials
    8. Fit ICP
    9. Save trans
    """
    mne.viz.set_3d_backend("pyvistaqt")
    mri_dir = os.path.join(base_dir_mri, subj,)
    mne.gui.coregistration(subject='freesurfer', subjects_dir=mri_dir,
                           inst=os.path.join(base_dir_meg, subj, 'meg',
                                             subj + '_task-aud-vis_run-1_sss_anot_filt_ica_raw.fif'),block=True)


def add_head(renderer, points, seghead_tri, color,  opacity=0.95):
    renderer.mesh(*points.T, triangles=seghead_tri, color=color, opacity=opacity)



def plot_coreg(subj, base_dir_mri, base_dir_meg):
    """
    Plot coregistration
    :param str subj: participant identifier in BIDS
    :param str base_dir_meg: root directory with preprocessed MEG
    :param str base_dir_mri: root directory with preprocessed MPRAGE
    """
    mri_dir = os.path.join(base_dir_mri, subj)
    derivatives_dir = os.path.join(base_dir_meg, subj, "anat")
    derivatives_dir_fig = os.path.join(derivatives_dir, "figures")
    subject = 'freesurfer'

    info = mne.io.read_raw(os.path.join(base_dir_meg, subj, 'meg',
                                        subj + '_task-aud-vis_run-1_sss_anot_filt_ica_raw.fif')).info
    trans = mne.read_trans(
        os.path.join(derivatives_dir, subj + '-trans.fif'))

    t1w = nibabel.load(os.path.join(mri_dir, subject, "mri", "T1.mgz"))
    t1w = nibabel.Nifti1Image(t1w.dataobj, t1w.affine)
    t1w.header["xyzt_units"] = np.array(10, dtype="uint8")
    t1_mgh = nibabel.MGHImage(t1w.dataobj, t1w.affine)

    vox_to_mri = t1_mgh.header.get_vox2ras_tkr()
    mri_to_vox = linalg.inv(vox_to_mri)
    seghead_rr, seghead_tri = mne.read_surface(
        os.path.join(mri_dir, subject, "surf", "lh.seghead")
    )
    scalp_points_in_vox = mne.transforms.apply_trans(mri_to_vox, seghead_rr, move=True)
    points_xyz = [p['r'] for p in info["dig"]]
    renderer = mne.viz.backends.renderer.create_3d_figure(
        size=(400, 400), bgcolor="w", scene=False
    )
    add_head(renderer, scalp_points_in_vox, seghead_tri, "gray", opacity=1)
    for point in points_xyz[:8]:
        # Transform it from head to MRI space (recall that `trans` is head → mri)
        point_mri = mne.transforms.apply_trans(trans, point, move=True)
        # Then transform to voxel space, after converting from meters to millimeters
        point_vox = mne.transforms.apply_trans(mri_to_vox, point_mri * 1e3, move=True)
        # Plot it to make sure the transforms worked
        renderer.sphere(center=point_vox, color="orange", scale=20)
    mne.viz.set_3d_view(
        figure=renderer.figure,
        distance=1000.0,
        focalpoint=(125.0, 125.0, 250.0),
        elevation=15,
        azimuth=60,
    )
    renderer.show()
    screenshot = renderer.screenshot()
    plt.imsave(os.path.join(derivatives_dir_fig,subj+'_trans.png'), screenshot)
    renderer.close()


def compute_subj_src(subj, base_dir_meg, base_dir_mri):
    """
    Compute subject-specific surface source space with decimation oct6, save source spaces to a file
    :param str subj: participant identifier in BIDS
    :param str base_dir_meg: root directory with preprocessed MEG
    :param str base_dir_mri: root directory with preprocessed MPRAGE
    """
    mri_dir = os.path.join(base_dir_mri, subj)
    derivatives_dir = os.path.join(base_dir_meg, subj, "anat")
    subject = 'freesurfer'

    src = mne.setup_source_space(subject, spacing="oct6", add_dist="patch", subjects_dir=mri_dir)
    fname_src = os.path.join(derivatives_dir, subj + '-src.fif')
    mne.write_source_spaces(fname_src, src, overwrite=True)


def compute_subj_volsrc(subj, base_dir_meg, base_dir_mri):
    """
    Compute subject-specific volume source space, save source spaces to a file
    :param str subj: participant identifier in BIDS
    :param str base_dir_meg: root directory with preprocessed MEG
    :param str base_dir_mri: root directory with preprocessed MP2RAGE
    """
    mri_dir = os.path.join(base_dir_mri, subj)

    derivatives_dir = os.path.join(base_dir_meg, subj, "anat")
    subject = 'freesurfer'

    surface = os.path.join(mri_dir, subject, 'bem', 'inner_skull.surf')
    src = mne.setup_volume_source_space(subject, pos=3, mri=os.path.join(mri_dir, subject, "mri", "T1.mgz"),
                                            surface=surface, subjects_dir=mri_dir)
    fname_src = os.path.join(derivatives_dir, subj + '-volsrc.fif')
    mne.write_source_spaces(fname_src, src, overwrite=True)


def compute_subj_forward(subj, base_dir_meg):
    """
    Compute subject-specific forward operator on surface, save it
    :param str subj: participant identifier in BIDS
    :param str base_dir_meg: root directory with preprocessed MEG
    """
    derivatives_dir = os.path.join(base_dir_meg, subj, "anat")
    trans = mne.read_trans(
        os.path.join(derivatives_dir, subj + '-trans.fif'))
    bem = mne.read_bem_solution(os.path.join(derivatives_dir, subj + "_bem-sol.fif"))
    src = mne.read_source_spaces(os.path.join(derivatives_dir, subj + '-src.fif'))
    raw_fname = os.path.join(base_dir_meg, subj, 'meg',
                                        subj + '_task-aud-vis_run-1_sss_anot_filt_ica_raw.fif')
    fwd = mne.make_forward_solution(
        raw_fname,
        trans=trans,
        src=src,
        bem=bem,
        meg=True,
        eeg=False,
        mindist=5.0,
        n_jobs=None,
        verbose=True,
    )

    fname_fwd = os.path.join(derivatives_dir, subj + '-fwd.fif')
    mne.write_forward_solution(fname_fwd,fwd, overwrite=True)


if __name__ == '__main__':
    # subj = sys.argv[1]
    # compute_skull_thickness(subj, base_dir)
    # prepare_bem(subj, base_dir)
    # coreg(subj, base_dir_mri, base_dir_meg)
    # ==========================
    # after automatic registration, repeat with manual
    # ==========================
    # subj = sys.argv[1]
    # manual_coreg(subj, base_dir_mri, base_dir_meg) # from terminal
    # plot_coreg(subj, base_dir_mri, base_dir_meg)  # only from IDE
    # ==========================
    # compute source spaces and forward model
    # ==========================
    subj = sys.argv[1]
    compute_subj_src(subj, base_dir_meg, base_dir_mri)
    compute_subj_volsrc(subj, base_dir_meg, base_dir_mri)
    compute_subj_forward(subj, base_dir_meg)