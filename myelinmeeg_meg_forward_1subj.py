"""
The script was adapted based on https://github.com/Cogitate-consortium/cogitate-msp1
The pipeline computes files necessary for source reconstruction.
The following steps are performed:
    1. prepare_bem(subj, base_dir_mri, base_dir_meg) - create one-layer model based on MRI
    2. coreg(subj, base_dir_mri, base_dir_meg) - automatic coregistration (almost never satisfying)

    3. manual_coreg(subj, base_dir_mri, base_dir_meg) - repeat coregistration manually
    4. plot_coreg(subj, base_dir_mri, base_dir_meg) - plot coregistration results

    5. compute_subj_src(subj, base_dir_meg, base_dir_mri) - create surface source space
    6. compute_subj_volsrc(subj, base_dir_meg, base_dir_mri) - create volume source space
    7. compute_subj_forward(subj, base_dir_meg) - compute forward model based on surface source space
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

DIRS = load_json('dirs_files.json',os.getcwd())
base_dir_meg = os.path.join(DIRS["myelinmeeg_base_dir_meg"],'preproc')
base_dir_mri = DIRS["myelinmeeg_base_dir"]
task = 'rest'
run = 1


def prepare_bem(subj, base_dir_mri, base_dir_meg):
    """
    Load MRI, compute bem model, plot and save bem model
    :param str subj: participant identifier in BIDS
    :param str base_dir_meg: root directory with preprocessed MEG
    :param str base_dir_mri: root directory with preprocessed MRI
    """
    mri_dir = os.path.join(base_dir_mri, 'derivatives', 'mpm_fs_1mm', subj, 'ses-01', 'anat')
    derivatives_dir = os.path.join(base_dir_meg, subj, "ses-1", "anat")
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
    fname_bem = os.path.join(derivatives_dir, subj + "_ses-1_bem-sol.fif")
    mne.write_bem_solution(fname_bem,
                           bem,
                           overwrite=True)

    # Visualize the BEM
    fig = mne.viz.plot_bem(subject='freesurfer',
                           subjects_dir=mri_dir,
                           orientation='coronal')

    # Save figure
    fname_figure = os.path.join(derivatives_dir_fig, subj + "_ses-1_bem-sol.png")
    fig.savefig(fname_figure)
    plt.close()


def coreg(subj, base_dir_mri, base_dir_meg):
    """
    Coregistration

    Adapted from tutorial: https://www.slideshare.net/mne-python/mnepython-coregistration

    As a first estimate, perform automatic coregistration
    :param str subj: participant identifier in BIDS
    :param str base_dir_meg: root directory with preprocessed MEG
    :param str base_dir_mri: root directory with preprocessed MRI
    """
    mri_dir = os.path.join(base_dir_mri, 'derivatives', 'mpm_fs_1mm', subj, 'ses-01', 'anat')
    derivatives_dir = os.path.join(base_dir_meg, subj, "ses-1", "anat")
    derivatives_dir_fig = os.path.join(derivatives_dir, "figures")
    # Automated coregistration
    raw = mne.io.read_raw(os.path.join(base_dir_meg, subj, 'ses-1', 'meg',
                                        subj + '_ses-1_task-' + task + '_run-' + str(
                                            run) + '_sss_anot_filt_ica_resampl_raw.fif'))
    fiducials = "estimated"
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
        os.path.join(derivatives_dir_fig, subj + '_ses-1_dists.png'))
    plt.close()

    # Save transformation matrix
    fname_trans = os.path.join(derivatives_dir,
                               subj + '_ses-1-trans.fif')
    mne.write_trans(fname_trans, coreg.trans, overwrite=True)


def manual_coreg(subj, base_dir_mri, base_dir_meg):
    """
    Tune coregistration manually
    :param str subj: participant identifier in BIDS
    :param str base_dir_meg: root directory with preprocessed MEG
    :param str base_dir_mri: root directory with preprocessed MRI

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
    mri_dir = os.path.join(base_dir_mri, 'derivatives', 'mpm_fs_1mm', subj, 'ses-01', 'anat')
    mne.gui.coregistration(subject='freesurfer', subjects_dir=mri_dir,
                           inst=os.path.join(base_dir_meg, subj, 'ses-1', 'meg',
                                             subj + '_ses-1_task-rest_run-1_sss_anot_filt_ica_resampl_raw.fif'),block=True)


def add_head(renderer, points, seghead_tri, color,  opacity=0.95):
    renderer.mesh(*points.T, triangles=seghead_tri, color=color, opacity=opacity)


def plot_coreg(subj, base_dir_mri, base_dir_meg):
    """
    Plot coregistration
    :param str subj: participant identifier in BIDS
    :param str base_dir_meg: root directory with preprocessed MEG
    :param str base_dir_mri: root directory with preprocessed MRI
    """
    mri_dir = os.path.join(base_dir_mri, 'derivatives', 'mpm_fs_1mm', subj, 'ses-01', 'anat')
    derivatives_dir = os.path.join(base_dir_meg, subj, "ses-1", "anat")
    derivatives_dir_fig = os.path.join(derivatives_dir, "figures")
    subject = 'freesurfer'

    info = mne.io.read_raw(os.path.join(base_dir_meg, subj, 'ses-1', 'meg',
                                        subj + '_ses-1_task-' + task + '_run-' + str(
                                            run) + '_sss_anot_filt_ica_resampl_raw.fif')).info
    trans = mne.read_trans(
        os.path.join(derivatives_dir, subj + '_ses-1-trans.fif'))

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
    plt.imsave(os.path.join(derivatives_dir_fig,subj+'_ses-1_trans.png'), screenshot)
    renderer.close()


def compute_subj_src(subj, base_dir_meg, base_dir_mri):
    """
    Compute subject-specific surface source space with decimation oct6, save source spaces to a file
    :param str subj: participant identifier in BIDS
    :param str base_dir_meg: root directory with preprocessed MEG
    :param str base_dir_mri: root directory with preprocessed MRI
    """
    mri_dir = os.path.join(base_dir_mri, 'derivatives', 'mpm_fs_1mm', subj, 'ses-01', 'anat')
    derivatives_dir = os.path.join(base_dir_meg, subj, "ses-1", "anat")
    subject = 'freesurfer'

    src = mne.setup_source_space(subject, spacing="oct6", add_dist="patch", subjects_dir=mri_dir)
    fname_src = os.path.join(derivatives_dir, subj + '_ses-1-src.fif')
    mne.write_source_spaces(fname_src, src, overwrite=True)


def compute_subj_volsrc(subj, base_dir_meg, base_dir_mri):
    """
    Compute subject-specific volume source space, save source spaces to a file
    :param str subj: participant identifier in BIDS
    :param str base_dir_meg: root directory with preprocessed MEG
    :param str base_dir_mri: root directory with preprocessed MRI
    """
    mri_dir = os.path.join (base_dir_mri, 'derivatives', 'mpm_fs_1mm', subj, 'ses-01', 'anat')

    derivatives_dir = os.path.join(base_dir_meg, subj, "ses-1", "anat")
    subject = 'freesurfer'

    surface = os.path.join(mri_dir, subject, 'bem', 'inner_skull.surf')
    src = mne.setup_volume_source_space(subject, pos=3, mri=os.path.join(mri_dir, subject, "mri", "T1.mgz"),
                                            surface=surface, subjects_dir=mri_dir)
    fname_src = os.path.join(derivatives_dir, subj + '_ses-1-volsrc.fif')
    mne.write_source_spaces(fname_src, src, overwrite=True)


def compute_subj_forward(subj, base_dir_meg):
    """
    Compute subject-specific forward operator on surface, save it
    :param str subj: participant identifier in BIDS
    :param str base_dir_meg: root directory with preprocessed MEG
    """
    derivatives_dir = os.path.join(base_dir_meg, subj, "ses-1", "anat")
    trans = mne.read_trans(
        os.path.join(derivatives_dir, subj + '_ses-1-trans.fif'))
    bem = mne.read_bem_solution(os.path.join(derivatives_dir, subj + "_ses-1_bem-sol.fif"))
    src = mne.read_source_spaces(os.path.join(derivatives_dir, subj + '_ses-1-src.fif'))
    raw_fname = os.path.join(base_dir_meg, subj, 'ses-1', 'meg',
                                        subj + '_ses-1_task-' + task + '_run-' + str(
                                            run) + '_sss_anot_filt_ica_resampl_raw.fif')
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

    fname_fwd = os.path.join(derivatives_dir, subj + '_ses-1-fwd.fif')
    mne.write_forward_solution(fname_fwd,fwd, overwrite=True)


if __name__ == '__main__':
    iid = sys.argv[1]
    subj = 'sub-0' + iid[2:-1]
    prepare_bem(subj, base_dir_mri, base_dir_meg)
    coreg(subj, base_dir_mri, base_dir_meg)
    # ==========================
    # after automatic registration, repeat with manual
    # ==========================
    iid = sys.argv[1]
    subj = 'sub-0' + iid[2:-1]
    manual_coreg(subj, base_dir_mri, base_dir_meg) # from terminal
    plot_coreg(subj, base_dir_mri, base_dir_meg)
    # ==========================
    # compute source spaces and forward model
    # ==========================
    iid = sys.argv[1]
    subj = 'sub-0' + iid[2:-1]
    compute_subj_src(subj, base_dir_meg, base_dir_mri)
    compute_subj_volsrc(subj, base_dir_meg, base_dir_mri)
    compute_subj_forward(subj, base_dir_meg)
