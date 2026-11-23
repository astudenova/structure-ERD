"""
Subject-specific sensorimotor ROI definition and multimodal feature extraction.

Processing steps
----------------
1. Find maximum in ERD within predefined ROI: precentral or postcentral gyrus.

2. Define a subject-specific ROI by growing a cortical label around
   the peak source vertex.

3. Save ROI vertices in:
   - Native source space
   - fsaverage space

4. Extract ROI-averaged measures from:
   - Quantitative MRI maps (R1, R2*, MTsat)
   - Cortical thickness
   - Cortical gray matter volume proxy (thickness × area)
   - Superficial white matter MPM maps
   - MEG alpha-envelope responses

Inputs
------
- Preprocessed MEG envelopes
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
import numpy as np
from joblib import dump
from tools_external import label_idx_whole_brain
from tools_general import load_json, save_json, save_json_from_numpy, save_pickle
from tools_plotting import plot_brain_views_with_parc
from tools_signal import time_to_samples


DIRS = load_json('dirs_files.json',os.getcwd())
mri_dir = DIRS["myelinmeeg_base_dir"]
base_dir = DIRS["myelinmeeg_base_dir_meg"]

subjects_dir = DIRS["subjects_dir_fs"]
subject = 'fsaverage'
src_fs = mne.setup_source_space(subject, spacing='oct6', subjects_dir=subjects_dir, add_dist=False, n_jobs=10)
latency_mns = load_json('latency_mns.json',os.path.join(os.getcwd(), 'variables'))


def plot_env_mov_subtrerp(subj, base_dir):
    dir_deriv = os.path.join(base_dir, 'derivatives', 'mov_source', subj, 'ses-1', 'meg')
    if not os.path.exists(os.path.join(base_dir, 'derivatives', 'mov_source', 'figures')):
        os.makedirs(os.path.join(base_dir, 'derivatives', 'mov_source', 'figures'))

    stc_env_fs_avg = np.load(os.path.join(dir_deriv, subj + '_ses-1_task-mov_avg_env_subtr_fs.npy'))

    times = np.load('myelinmeeg_mov_times_dwsmpl.npy')
    t_baseline = time_to_samples([-2.25, -2.05], times)
    t_win = time_to_samples([-0.2, 0], times)
    mov_alpha_pre_fs = stc_env_fs_avg[:, t_baseline[0]:t_baseline[1]].mean(1)
    mov_alpha_post_fs = stc_env_fs_avg[:, t_win[0]:t_win[1]].mean(1)
    mov_alpha_erd_fs = mov_alpha_post_fs / mov_alpha_pre_fs - 1

    cut_off = np.percentile(mov_alpha_erd_fs,10)
    data_plot = np.zeros(mov_alpha_erd_fs.shape)*np.nan
    data_plot[mov_alpha_erd_fs < cut_off] = mov_alpha_erd_fs[mov_alpha_erd_fs < cut_off]
    plot_brain_views_with_parc(data_plot, filename=os.path.join(base_dir, 'derivatives', 'mov_source', 'figures',subj+'_mov_erd.png'),
                               cmap='viridis',
                               clim = dict(kind='value', lims=[np.nanmin(mov_alpha_erd_fs), cut_off, 0]))


def plot_env_mns_subtrerp(subj, base_dir):
    dir_deriv = os.path.join(base_dir, 'derivatives', 'mns_source', subj, 'ses-1', 'meg')
    if not os.path.exists(os.path.join(base_dir, 'derivatives', 'mns_source', 'figures')):
        os.makedirs(os.path.join(base_dir, 'derivatives', 'mns_source', 'figures'))
    stc_env_fs_avg = np.load(os.path.join(dir_deriv, subj + '_ses-1_task-mns_avg_env_subtr_fs.npy'))

    times = np.load('myelinmeeg_mns_times_dwsmpl.npy')
    t_baseline = time_to_samples([-.3, -.1], times)
    pk = latency_mns[subj]
    t_win = time_to_samples([pk - .1, pk + .1], times)
    mns_alpha_pre_fs = stc_env_fs_avg[:, t_baseline[0]:t_baseline[1]].mean(1)
    mns_alpha_post_fs = stc_env_fs_avg[:, t_win[0]:t_win[1]].mean(1)
    mns_alpha_erd_fs = mns_alpha_post_fs / mns_alpha_pre_fs - 1

    cut_off = np.percentile(mns_alpha_erd_fs,10)
    data_plot = np.zeros(mns_alpha_erd_fs.shape)*np.nan
    data_plot[mns_alpha_erd_fs < cut_off] = mns_alpha_erd_fs[mns_alpha_erd_fs < cut_off]
    plot_brain_views_with_parc(data_plot, filename=os.path.join(base_dir, 'derivatives', 'mns_source', 'figures',subj+'_mns_erd.png'),
                               cmap='viridis',
                               clim = dict(kind='value', lims=[np.nanmin(mns_alpha_erd_fs), cut_off, 0]))


def find_erd_mov_subtrerp_in_label(subj, base_dir):
    dir_deriv = os.path.join(base_dir, 'derivatives', 'mov_source', subj, 'ses-1', 'meg')
    fwd = mne.read_forward_solution(os.path.join(base_dir, 'preproc', subj, 'ses-1', 'anat', subj + '_ses-1-fwd.fif'))
    for env_type in ['native', 'fs']:
        stc_env_avg = np.load(os.path.join(dir_deriv, subj + '_ses-1_task-mov_avg_env_subtr_'+env_type+'.npy'))

        times = np.load('myelinmeeg_mov_times_dwsmpl.npy')
        t_baseline = time_to_samples([-2.25, -2.05], times)
        t_win = time_to_samples([-0.2, 0], times)
        mov_alpha_pre = stc_env_avg[:, t_baseline[0]:t_baseline[1]].mean(1)
        mov_alpha_post = stc_env_avg[:, t_win[0]:t_win[1]].mean(1)
        mov_alpha_erd = mov_alpha_post / mov_alpha_pre - 1

        parcellation = dict(name='aparc', abb='DK')
        if env_type == 'native':
            labels = mne.read_labels_from_annot(subject='freesurfer',
                                                subjects_dir=os.path.join(mri_dir, 'derivatives', 'mpm_fs_1mm', subj,
                                                                          'ses-01', 'anat'),
                                                parc=parcellation['name'])
        else:
            labels = mne.read_labels_from_annot(subject,
                                                subjects_dir=subjects_dir,
                                                parc=parcellation['name'])
        labels = labels[:-1]

        locations =['precentral-lh']
        label_sel = [label for label in labels if label.name in locations]
        if env_type == 'native':
            idx = label_idx_whole_brain(fwd['src'], label_sel[0])[0]
        else:
            idx = label_idx_whole_brain(src_fs, label_sel[0])[0]
        sel_loc = idx[np.argmin(mov_alpha_erd[idx])]
        save_json(subj + '_mov_erd_sel'+env_type+'.json', dir_deriv, int(sel_loc))


def find_erd_mns_subtrerp_in_label(subj, base_dir):
    dir_deriv = os.path.join(base_dir, 'derivatives', 'mns_source', subj, 'ses-1', 'meg')
    fwd = mne.read_forward_solution(os.path.join(base_dir, 'preproc', subj, 'ses-1', 'anat', subj + '_ses-1-fwd.fif'))
    for env_type in ['native','fs']:
        stc_env_avg = np.load(os.path.join(dir_deriv, subj + '_ses-1_task-mns_avg_env_subtr_'+env_type+'.npy'))

        times = np.load('myelinmeeg_mns_times_dwsmpl.npy')
        t_baseline = time_to_samples([-.3, -.1], times)
        pk = latency_mns[subj]
        t_win = time_to_samples([pk - .1, pk + .1], times)
        mns_alpha_pre = stc_env_avg[:, t_baseline[0]:t_baseline[1]].mean(1)
        mns_alpha_post = stc_env_avg[:, t_win[0]:t_win[1]].mean(1)
        mns_alpha_erd = mns_alpha_post / mns_alpha_pre - 1

        parcellation = dict(name='aparc', abb='DK')
        if env_type=='native':
            labels = mne.read_labels_from_annot(subject='freesurfer',
                                                subjects_dir=os.path.join(mri_dir, 'derivatives', 'mpm_fs_1mm', subj, 'ses-01', 'anat'),
                                                parc=parcellation['name'])
        else:
            labels = mne.read_labels_from_annot(subject,
                                                subjects_dir=subjects_dir,
                                                parc=parcellation['name'])
        labels = labels[:-1]

        locations =['postcentral-rh']
        label_sel = [label for label in labels if label.name in locations]
        if env_type == 'native':
            idx = label_idx_whole_brain(fwd['src'],label_sel[0])[0]
        else:
            idx = label_idx_whole_brain(src_fs, label_sel[0])[0]
        sel_loc = idx[np.argmin(mns_alpha_erd[idx])]
        save_json(subj + '_mns_erd_sel'+env_type+'.json', dir_deriv, int(sel_loc))



def determine_ROI(subj, base_dir, cond):
    megdata_dir = os.path.join(base_dir, 'derivatives', cond+'_source', subj, 'ses-1', 'meg')
    fwd = mne.read_forward_solution(
        os.path.join(base_dir, 'preproc', subj, 'ses-1', 'anat', subj + '_ses-1-fwd.fif'))

    top_8k_native = load_json(subj + '_'+cond+'_erd_selnative.json', megdata_dir)
    n_lh = fwd['src'][0]['nuse']
    hemi = 0 if top_8k_native < n_lh else 1
    top_8k_native = top_8k_native if hemi == 0 else top_8k_native - n_lh
    top_32k_native = fwd['src'][hemi]['vertno'][top_8k_native]
    label = mne.grow_labels('freesurfer', top_32k_native, 20, hemi, subjects_dir=os.path.join(mri_dir, 'derivatives', 'mpm_fs_1mm', subj, 'ses-01', 'anat'))[0]
    idx_32k_native = label.vertices #hemi based
    idx_native = np.hstack([np.where(fwd['src'][hemi]['vertno']==i)[0] for i in idx_32k_native])
    idx_native = idx_native + n_lh if hemi==1 else idx_native
    save_json_from_numpy(subj + '_ses-1_task-' + cond + '_top_verts_native_8k.json', megdata_dir, idx_native)
    save_pickle(subj + '_ses-1_task-' + cond + '_top_verts_native_16k.pkl', megdata_dir, [idx_32k_native, label.hemi])

    top_8k_fs = load_json(subj + '_' + cond + '_erd_selfs.json', megdata_dir)
    n_lh = src_fs[0]['nuse']
    hemi = 0 if top_8k_fs < n_lh else 1
    top_8k_fs = top_8k_fs if hemi == 0 else top_8k_fs - n_lh
    top_32k_fs = src_fs[hemi]['vertno'][top_8k_fs]
    label = mne.grow_labels(subject, top_32k_fs, 20, hemi, subjects_dir=subjects_dir)[0]
    idx_32k = label.vertices #hemi based
    idx = idx_32k + src_fs[0]['np'] if hemi==1 else idx_32k

    print('Number of vertices in ROI')
    print(idx.shape)

    save_json_from_numpy(subj + '_ses-1_task-' + cond + '_top_verts_fsaverage_16k.json', megdata_dir, idx)


def surf_to_parc_mri(subj, base_dir, base_dir_mri, cond, subtr=True):
    morph_dir_mpm = os.path.join(base_dir_mri, 'derivatives', 'mp2rage_preproc')
    mpm_dir = os.path.join(base_dir_mri, 'derivatives', 'secondlevel', 'avg_mpm', 'ses-01', 'anat')
    idx = load_json(subj + '_ses-1_task-' + cond + '_top_verts_fsaverage_16k.json',
                        os.path.join(base_dir, 'derivatives', cond+'_source', subj, 'ses-1', 'meg'))
    save_dir = os.path.join(base_dir, 'derivatives', cond+'_source', subj, 'ses-1', 'anat')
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


if __name__ == '__main__':
    iid = sys.argv[1]
    subj = 'sub-0' + iid[2:-1]
    print(subj)
    plot_env_mov_subtrerp(subj, base_dir)
    plot_env_mns_subtrerp(subj, base_dir)
    find_erd_mov_subtrerp_in_label(subj, base_dir)
    find_erd_mns_subtrerp_in_label(subj, base_dir)
    determine_ROI(subj, base_dir, cond='mov')
    determine_ROI(subj, base_dir, cond='mns')
    surf_to_parc_mri(subj, base_dir, mri_dir, cond='mov', subtr=True)
    surf_to_parc_mri(subj, base_dir, mri_dir, cond='mns', subtr=True)
    surf_to_parc_meg(subj, base_dir, cond='mov', subtr=True)
    surf_to_parc_meg(subj, base_dir, cond='mns', subtr=True)