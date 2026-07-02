"""
Subject-specific sensorimotor ROI definition and multimodal feature extraction.

Processing steps
----------------
1. Compute ICA decomposition of preprocessed MEG epochs for:
   - Movement task (mov)
   - Median nerve stimulation task (mns)

2. Reconstruct ICA component topographies in source space using
   eLORETA inverse modeling.

3. Localize each component by assigning the peak source vertex to
   Desikan–Killiany anatomical labels.

4. Automatically select a sensorimotor ICA component based on
   anatomical priors:
   - Movement: precentral/paracentral/postcentral regions
   - MNS: postcentral/paracentral/precentral regions

5. Define a subject-specific ROI by growing a cortical label around
   the peak source vertex.

6. Save ROI vertices in:
   - Native source space
   - fsaverage space

7. Extract ROI-averaged measures from:
   - Quantitative MRI maps (R1, R2*, MTsat)
   - Cortical thickness
   - Cortical gray matter volume proxy (thickness × area)
   - Superficial white matter MPM maps
   - MEG alpha-envelope responses

Inputs
------
- Preprocessed MEG epochs
- Empty-room recordings
- Forward solutions
- FreeSurfer reconstructions
- Quantitative MRI surface maps
- Source-space alpha-envelope data

Outputs
-------
Subject-specific ROI definitions and ROI-averaged MRI/MEG metrics stored as
JSON, pickle, and Joblib files within the derivatives directory structure.
"""
import os
import sys
import mne
import nibabel
import numpy as np
from joblib import dump
from mne.preprocessing import ICA
from tools_general import save_json_from_numpy, load_json, loc_labels, save_json, save_pickle, load_pickle

DIRS = load_json('dirs_files.json',os.getcwd())
base_dir_mri = DIRS["myelinmeeg_base_dir"]
base_dir_meg = DIRS["myelinmeeg_base_dir_meg"]
subjects_dir = DIRS["subjects_dir_fs"]
subject = 'fsaverage'
src_fs = mne.setup_source_space(subject, spacing='all', subjects_dir=subjects_dir, add_dist=False, n_jobs=10)


def read_medial_wall(subj,morph_dir_meg,src):
    parcellation = dict(name='aparc', abb='DK')
    labels_dk = mne.read_labels_from_annot('freesurfer', subjects_dir=os.path.join(morph_dir_meg, subj, 'ses-01', 'anat'), parc=parcellation['name'])
    src_lh_vert = src[0]['vertno']
    src_rh_vert = src[1]['vertno']
    # find medial wall for dk atlas
    dk_vert_lh = np.sort(np.hstack([label.vertices for label in labels_dk if label.hemi == 'lh']))
    dk_vert_rh = np.sort(np.hstack([label.vertices for label in labels_dk if label.hemi == 'rh']))
    dk_lh_medial_wall = np.sort(list(set(src_lh_vert) - set(dk_vert_lh)))
    dk_rh_medial_wall = np.sort(list(set(src_rh_vert) - set(dk_vert_rh)))
    dk_medial_wall = [dk_lh_medial_wall, dk_rh_medial_wall]

    return dk_medial_wall, dk_lh_medial_wall, dk_rh_medial_wall


def compute_ica(subj, base_dir_meg, cond):
    megdata_dir = os.path.join(base_dir_meg, 'derivatives', cond+'_source', subj, 'ses-1', 'meg')
    megdata_fig = os.path.join(megdata_dir, 'figures')
    if not os.path.exists(megdata_fig):
        os.mkdir(megdata_fig)

    if cond == 'mov':
        epochs_list = [
            mne.read_epochs(os.path.join(base_dir_meg,'preproc', subj, 'ses-1', 'meg', subj + '_ses-1_task-mov_run-' + str(
                run) + '_epo.fif')) for run in ['1', '2', '3', '4']]
    else:
        epochs_list = [
            mne.read_epochs(os.path.join(base_dir_meg,'preproc', subj, 'ses-1', 'meg', subj + '_ses-1_task-mns_run-' + str(
                run) + '_epo.fif')) for run in ['1', '2', '3']]
    epochs = mne.concatenate_epochs(epochs_list, on_mismatch='ignore')
    epochs.pick('meg')
    epochs_copy = epochs.copy()
    epochs_copy.filter(l_freq=1., h_freq=None)
    n_components = 100
    ica = ICA(n_components=n_components, max_iter='auto', random_state=97, method='infomax')
    ica.fit(epochs_copy)

    ica.save(os.path.join(megdata_dir, f'{subj}_{cond}_ica.fif'), overwrite=True)
    patterns = np.dot(ica.mixing_matrix_.T, ica.pca_components_[: ica.n_components_])
    time_courses = ica._transform_epochs(epochs, concatenate=False)
    time_courses = np.array([np.multiply(time_courses[ep].T, np.std(patterns, axis=1)).T for ep in range(time_courses.shape[0])])

    np.save(os.path.join(megdata_dir, subj+'_'+cond+'_ica_patterns.npy'), patterns)
    np.save(os.path.join(megdata_dir, subj + '_' + cond + '_ica_timecourses.npy'), time_courses)


def reconstruct_ica(subj, base_dir_meg, base_dir_mri, cond):
    megdata_dir = os.path.join(base_dir_meg, 'derivatives', cond+'_source', subj, 'ses-1', 'meg')

    fwd = mne.read_forward_solution(
        os.path.join(base_dir_meg, 'preproc', subj, 'ses-1', 'anat', subj + '_ses-1-fwd.fif'))
    patterns = np.load(os.path.join(megdata_dir, subj + '_' + cond + '_ica_patterns.npy'))
    if cond == 'mov':
        epochs_list = [
            mne.read_epochs(os.path.join(base_dir_meg,'preproc', subj, 'ses-1', 'meg', subj + '_ses-1_task-mov_run-' + str(
                run) + '_epo.fif')) for run in ['1', '2', '3', '4']]
    else:
        epochs_list = [
            mne.read_epochs(os.path.join(base_dir_meg,'preproc', subj, 'ses-1', 'meg', subj + '_ses-1_task-mns_run-' + str(
                run) + '_epo.fif')) for run in ['1', '2', '3']]
    epochs = mne.concatenate_epochs(epochs_list, on_mismatch='ignore')
    epochs.pick('meg')

    data_empty_room = mne.concatenate_raws([mne.io.read_raw_fif(
        os.path.join(base_dir_meg,'preproc',subj, 'ses-1','meg',subj+'_ses-1_task-emptyroom_run-'+run+'_sss_filt_resampl_raw.fif')) for run in ['1','2']],
        on_mismatch='ignore')
    data_empty_room.pick(picks='meg').load_data()
    data_empty_room.filter(l_freq=0.1, h_freq=100)
    # resample the data
    data_empty_room.resample(500.0)

    # create noise covariance from empty-room recording
    noise_cov = mne.compute_raw_covariance(data_empty_room)
    # source reconstruction with eLORETA
    inv_op = mne.minimum_norm.make_inverse_operator(epochs.info, fwd, noise_cov,
                                                    loose=1.0, fixed=False)
    locations = []
    for iica in range(patterns.shape[0]):
        evoked = mne.EvokedArray(patterns[iica][:, np.newaxis], epochs.info, tmin=0)
        stc_el = mne.minimum_norm.apply_inverse(evoked.copy(), inverse_operator=inv_op,
                                                       lambda2=0.05, method='eLORETA', pick_ori='vector')

        stc_magnitude = stc_el.magnitude()
        views = 'dorsal'
        brain = stc_magnitude.plot(subject='freesurfer',
                           subjects_dir=os.path.join(base_dir_mri, 'derivatives', 'mpm_fs_1mm', subj, 'ses-01', 'anat'),
                           hemi='both', views=views,
                           clim=dict(kind='percent', pos_lims=[99, 99.9, 100]))
        brain.save_image(os.path.join(megdata_dir,'figures',str(iica)+'_ica_patterns.png'))
        brain.close()
        stc_max = stc_magnitude.copy().data[:, 0] * 0
        stc_max[np.argmax(stc_magnitude.data)] = 1
        locations.append(
            loc_labels(stc_max, fwd['src'], subjects_dir=os.path.join(base_dir_mri, 'derivatives', 'mpm_fs_1mm', subj, 'ses-01', 'anat'),
                       subject='freesurfer', atlas='DK'))

    save_json(subj + '_' + cond + '_ica_locs.json', megdata_dir, locations)


def find_component(subj, base_dir_meg, cond):
    megdata_dir = os.path.join(base_dir_meg, 'derivatives', cond+'_source', subj, 'ses-1', 'meg')
    locations = load_json(subj + '_' + cond + '_ica_locs.json', megdata_dir)
    locations_stacked = np.hstack(locations)
    sel_loc = np.nan
    if cond == 'mov':
        print(cond)
        if 'precentral-lh' in locations_stacked:
            sel_idx = []
            for i, l in enumerate(locations):
                if len(l) > 0:
                    if l[0] == 'precentral-lh':
                        sel_idx.append(i)
            sel_loc = min(sel_idx)
        else:
            if 'paracentral-lh' in locations_stacked or 'paracentral-rh' in locations_stacked:
                sel_idx = []
                for i, l in enumerate(locations):
                    if len(l)>0:
                        if l[0]=='paracentral-lh' or l[0]=='paracentral-rh':
                            sel_idx.append(i)
                sel_loc = min(sel_idx)
            else:
                if 'postcentral-lh' in locations_stacked:
                    sel_idx = []
                    for i, l in enumerate(locations):
                        if len(l) > 0:
                            if l[0] == 'postcentral-lh':
                                sel_idx.append(i)
                    sel_loc = min(sel_idx)
                else:
                    if 'supramarginal-lh' in locations_stacked:
                        sel_idx = []
                        for i, l in enumerate(locations):
                            if len(l) > 0:
                                if l[0] == 'supramarginal-lh':
                                    sel_idx.append(i)
                        sel_loc = min(sel_idx)
                    else:
                        print(subj + ' requires manual selection')

    if cond == 'mns':
        print(cond)
        if 'postcentral-rh' in locations_stacked:
            sel_idx = []
            for i, l in enumerate(locations):
                if len(l) > 0:
                    if l[0] == 'postcentral-rh':
                        sel_idx.append(i)
            sel_loc = min(sel_idx)
        else:
            if 'paracentral-lh' in locations_stacked or 'paracentral-rh' in locations_stacked:
                sel_idx = []
                for i, l in enumerate(locations):
                    if len(l)>0:
                        if l[0]=='paracentral-lh' or l[0]=='paracentral-rh':
                            sel_idx.append(i)
                sel_loc = min(sel_idx)
            else:
                if 'precentral-rh' in locations_stacked:
                    sel_idx = []
                    for i, l in enumerate(locations):
                        if len(l) > 0:
                            if l[0] == 'precentral-rh':
                                sel_idx.append(i)
                    sel_loc = min(sel_idx)
                else:
                    if 'superiorparietal-rh' in locations_stacked:
                        sel_idx = []
                        for i, l in enumerate(locations):
                            if len(l) > 0:
                                if l[0] == 'superiorparietal-rh':
                                    sel_idx.append(i)
                        sel_loc = min(sel_idx)
                    else:
                        if 'supramarginal-rh' in locations_stacked:
                            sel_idx = []
                            for i, l in enumerate(locations):
                                if len(l) > 0:
                                    if l[0] == 'supramarginal-rh':
                                        sel_idx.append(i)
                            sel_loc = min(sel_idx)
                        else:
                            print(subj + ' requires manual selection')

    save_json(subj+'_'+cond+'_sel_ica.json',megdata_dir,sel_loc)


def determine_ROI(subj, base_dir_meg, cond):
    megdata_dir = os.path.join(base_dir_meg, 'derivatives', cond+'_source', subj, 'ses-1', 'meg')
    fwd = mne.read_forward_solution(
        os.path.join(base_dir_meg, 'preproc', subj, 'ses-1', 'anat', subj + '_ses-1-fwd.fif'))
    if cond == 'mov':
        epochs_list = [
            mne.read_epochs(os.path.join(base_dir_meg,'preproc', subj, 'ses-1', 'meg', subj + '_ses-1_task-mov_run-' + str(
                run) + '_epo.fif')) for run in ['1', '2', '3', '4']]
    else:
        epochs_list = [
            mne.read_epochs(os.path.join(base_dir_meg,'preproc', subj, 'ses-1', 'meg', subj + '_ses-1_task-mns_run-' + str(
                run) + '_epo.fif')) for run in ['1', '2', '3']]
    epochs = mne.concatenate_epochs(epochs_list, on_mismatch='ignore')
    epochs.pick('meg')
    patterns = np.load(os.path.join(megdata_dir, subj + '_' + cond + '_ica_patterns.npy'))
    sel_loc = load_json(subj + '_' + cond + '_sel_ica.json', megdata_dir)

    data_empty_room = mne.concatenate_raws([mne.io.read_raw_fif(
        os.path.join(base_dir_meg,'preproc',subj, 'ses-1','meg',subj+'_ses-1_task-emptyroom_run-'+run+'_sss_filt_resampl_raw.fif')) for run in ['1','2']],
        on_mismatch='ignore')
    data_empty_room.pick(picks='meg').load_data()
    data_empty_room.filter(l_freq=0.1, h_freq=100)
    # resample the data
    data_empty_room.resample(500.0)

    # create noise covariance from empty-room recording
    noise_cov = mne.compute_raw_covariance(data_empty_room)
    # source reconstruction with eLORETA
    inv_op = mne.minimum_norm.make_inverse_operator(epochs.info, fwd, noise_cov,
                                                    loose=1.0, fixed=False)
    evoked = mne.EvokedArray(patterns[sel_loc][:, np.newaxis], epochs.info, tmin=0)
    stc_el = mne.minimum_norm.apply_inverse(evoked.copy(), inverse_operator=inv_op,
                                                   lambda2=0.05, method='eLORETA', pick_ori='vector')

    stc_magnitude = stc_el.magnitude()
    stc_max = stc_magnitude.copy().data[:, 0] * 0
    stc_max[np.argmax(stc_magnitude.data)] = 1
    stc_magnitude.data = stc_max[:,np.newaxis]

    top_8k_native = np.argmax(stc_magnitude.data)
    n_lh = stc_magnitude.lh_data.shape[0]
    hemi = 0 if top_8k_native < n_lh else 1
    top_8k_native = top_8k_native if hemi == 0 else top_8k_native - n_lh
    top_32k_native = stc_magnitude.vertices[hemi][top_8k_native]
    label = mne.grow_labels('freesurfer', top_32k_native, 20, hemi, subjects_dir=os.path.join(base_dir_mri, 'derivatives', 'mpm_fs_1mm', subj, 'ses-01', 'anat'))[0]
    idx_32k_native = label.vertices #hemi based
    idx_native = np.hstack([np.where(stc_magnitude.vertices[hemi]==i)[0] for i in idx_32k_native])
    idx_native = idx_native + n_lh if hemi==1 else idx_native
    save_json_from_numpy(subj + '_ses-1_task-' + cond + '_top_verts_native_8k.json', megdata_dir, idx_native)
    save_pickle(subj + '_ses-1_task-' + cond + '_top_verts_native_16k.pkl', megdata_dir, [idx_32k_native, label.hemi])

    morph = mne.compute_source_morph(
        fwd['src'],
        subject_from="freesurfer",
        subject_to="fsaverage",
        src_to=src_fs,
        subjects_dir=os.path.join(base_dir_mri, 'derivatives', 'mpm_fs_1mm', subj, 'ses-01', 'anat'),
        precompute=True
    )

    stc_fs = morph.apply(stc_magnitude)
    n_lh = src_fs[0]['np']

    top_32k = np.argmax(stc_fs.data)
    hemi = 0 if top_32k < n_lh else 1
    top_32k = top_32k if hemi == 0 else top_32k - n_lh

    label = mne.grow_labels(subject, top_32k, 20, hemi, subjects_dir=subjects_dir)[0]
    idx_32k = label.vertices #hemi based
    idx = idx_32k + src_fs[0]['np'] if hemi==1 else idx_32k

    print('Number of vertices in ROI')
    print(idx.shape)

    save_json_from_numpy(subj + '_ses-1_task-' + cond + '_top_verts_fsaverage_16k.json', megdata_dir, idx)


def surf_to_parc_mri(subj, base_dir_mri, cond, subtr=False):
    morph_dir_mpm = os.path.join(base_dir_mri, 'derivatives', 'mp2rage_preproc')
    mpm_dir = os.path.join(base_dir_mri, 'derivatives', 'secondlevel', 'avg_mpm', 'ses-01', 'anat')
    idx = load_json(subj + '_ses-1_task-' + cond + '_top_verts_fsaverage_16k.json',
                        os.path.join(base_dir_meg, 'derivatives', cond+'_source', subj, 'ses-1', 'meg'))
    save_dir = os.path.join(base_dir_meg, 'derivatives', cond+'_source', subj, 'ses-1', 'anat')
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # Space for MPM data
    morph_map = mne.read_morph_map(subject_from='fsaverage',subject_to='freesurfer',
                                   subjects_dir=os.path.join(morph_dir_mpm,subj,'ses-01','anat'))

    n_lh = morph_map[0].shape[1]
    n_rh = morph_map[1].shape[1]

    idx_full = np.zeros((morph_map[0].shape[1]+morph_map[1].shape[1]))
    idx_full[idx]=1

    lh_morphed = morph_map[0].dot(idx_full[:n_lh])
    rh_morphed = morph_map[1].dot(idx_full[n_lh:n_lh + n_rh])

    subject_labels_mpm = np.round(np.concatenate([lh_morphed, rh_morphed])).astype(int)

    # read mpms
    mpms = ["R1map", "R2smap", "MTsat"]
    for mpm in mpms:
        filename = os.path.join(mpm_dir, mpm + '_' + subj + '_fa_components_native_selected.npy')
        fa_comps_sel = np.load(filename)

        mpm_parc = np.nanmean(fa_comps_sel[:, np.where(subject_labels_mpm)[0]], axis=1)

        if subtr:
            filename = os.path.join(save_dir, subj + '_ses-1_'+mpm+'_subtr_parc.joblib')
        else:
            filename = os.path.join(save_dir, subj + '_ses-1_' + mpm + '_parc.joblib')
        dump(mpm_parc,filename)


def surf_to_parc_meg(subj, base_dir_meg, cond, subtr=True):
    megdata_dir = os.path.join(base_dir_meg, 'derivatives', cond+'_source', subj, 'ses-1', 'meg')
    idx_native = load_json(subj + '_ses-1_task-' + cond + '_top_verts_native_8k.json', megdata_dir)
    if subtr:
        stc_env_native_avg = np.load(os.path.join(megdata_dir, subj + '_ses-1_task-'+cond+'_avg_env_subtr_native.npy'))
    else:
        stc_env_native_avg = np.load(os.path.join(megdata_dir, subj + '_ses-1_task-'+cond+'_avg_env_native.npy'))

    # parcellate
    stc_env_native_avg_parc = np.mean(stc_env_native_avg[idx_native], axis=0)

    if subtr:
        dump(stc_env_native_avg_parc,os.path.join(megdata_dir, subj + '_ses-1_task-'+cond+'_char_subtr_native_parc.joblib'))
    else:
        dump(stc_env_native_avg_parc,
             os.path.join(megdata_dir, subj + '_ses-1_task-' + cond + '_char_native_parc.joblib'))


def surf_to_parc_mri_gm(subj, base_dir_mri, cond, subtr=True):
    mri_dir = os.path.join(base_dir_mri, 'derivatives','mp2rage_preproc', subj, 'ses-01','anat', 'freesurfer')
    megdata_dir = os.path.join(base_dir_meg, 'derivatives', cond + '_source', subj, 'ses-1', 'meg')
    idx_32k_native, hemi = load_pickle(subj + '_ses-1_task-' + cond + '_top_verts_native_16k.pkl', megdata_dir)
    save_dir = os.path.join(base_dir_meg, 'derivatives', cond + '_source', subj, 'ses-1', 'anat')

    # Load area + thickness
    area = nibabel.freesurfer.read_morph_data(f"{mri_dir}/surf/{hemi}.area")
    thickness = nibabel.freesurfer.read_morph_data(f"{mri_dir}/surf/{hemi}.thickness")

    thick_label = thickness[idx_32k_native]
    area_label = area[idx_32k_native]

    if subtr:
        filename = os.path.join(save_dir, subj + '_ses-1_gm_thick_subtr_parc.joblib')
    else:
        filename = os.path.join(save_dir, subj + '_ses-1_gm_thick_parc.joblib')
    dump([area_label.mean(), thick_label.mean()], filename)


def surf_to_parc_mri_swm(subj, base_dir_mri, cond, subtr=True):
    mri_dir = os.path.join(base_dir_mri, 'derivatives', 'mp2rage_ev_surf', subj, 'ses-01', 'anat')
    megdata_dir = os.path.join(base_dir_meg, 'derivatives', cond + '_source', subj, 'ses-1', 'meg')
    idx_32k_native, hemi = load_pickle(subj + '_ses-1_task-' + cond + '_top_verts_native_16k.pkl', megdata_dir)
    save_dir = os.path.join(base_dir_meg, 'derivatives', cond + '_source', subj, 'ses-1', 'anat')

    mpms = ["R1map", "R2smap", "MTsat"]
    for mpm in mpms:
        # read mpm
        hemi = 'lh'
        img = nibabel.load(os.path.join(mri_dir, f'{hemi}.{subj}_ses-01_{mpm}_swm_sm_fsaverage_sm.mgh'))
        mask = nibabel.load(os.path.join(mri_dir, f'{hemi}.{subj}_ses-01_B1map_layer5_sm_fsaverage_sm.mgh'))
        data_lh = np.array(img.get_fdata())[:, 0, 0]
        if mpm == 'R1map':
            mask_lh = np.array(mask.get_fdata())[:, 0, 0] > 60
            data_lh = np.array([data_lh[vert] if mask_lh[vert] else np.nan for vert in range(len(data_lh))])
        hemi = 'rh'
        img = nibabel.load(os.path.join(mri_dir, f'{hemi}.{subj}_ses-01_{mpm}_swm_sm_fsaverage_sm.mgh'))
        mask = nibabel.load(os.path.join(mri_dir, f'{hemi}.{subj}_ses-01_B1map_layer5_sm_fsaverage_sm.mgh'))
        data_rh = np.array(img.get_fdata())[:, 0, 0]
        if mpm == 'R1map':
            mask_rh = np.array(mask.get_fdata())[:, 0, 0] > 60
            data_rh = np.array([data_rh[vert] if mask_rh[vert] else np.nan for vert in range(len(data_rh))])

        data = np.hstack([data_lh, data_rh])

        data_label = data[idx_32k_native]

        if subtr:
            filename = os.path.join(save_dir, subj + '_ses-1_'+mpm+'_swm_subtr_parc.joblib')
        else:
            filename = os.path.join(save_dir, subj + '_ses-1_'+mpm+'_swm_parc.joblib')
        dump(data_label.mean(), filename)


if __name__ == '__main__':
    iid = sys.argv[1]
    print(iid)
    subj = 'sub-0' + iid[2:-1]

    compute_ica(subj, base_dir_meg, cond='mov')
    compute_ica(subj, base_dir_meg, cond='mns')
    reconstruct_ica(subj, base_dir_meg, base_dir_mri, cond='mov')
    reconstruct_ica(subj, base_dir_meg, base_dir_mri, cond='mns')
    find_component(subj, base_dir_meg, cond='mov')
    find_component(subj, base_dir_meg, cond='mns')
    determine_ROI(subj, base_dir_meg, cond='mov')
    determine_ROI(subj, base_dir_meg, cond='mns')
    surf_to_parc_mri(subj, base_dir_mri, cond='mov', subtr=True)
    surf_to_parc_mri(subj, base_dir_mri, cond='mns', subtr=True)
    surf_to_parc_meg(subj, base_dir_meg, cond='mov', subtr=True)
    surf_to_parc_meg(subj, base_dir_meg, cond='mns', subtr=True)
    surf_to_parc_mri_gm(subj, base_dir_mri, cond='mov', subtr=True)
    surf_to_parc_mri_gm(subj, base_dir_mri, cond='mns', subtr=True)
    surf_to_parc_mri_swm(subj, base_dir_mri, cond='mov', subtr=True)
    surf_to_parc_mri_swm(subj, base_dir_mri, cond='mns', subtr=True)
