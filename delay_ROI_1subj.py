"""
ICA-based MEG source reconstruction and parcellation pipeline.

Pipeline stages:
1. Finding maximum in ERD within predefined ROI:
for visual condition ['pericalcarine-lh','pericalcarine-rh']
for auditory condition ['transversetemporal-lh','transversetemporal-rh','superiortemporal-lh','superiortemporal-rh']
2. ROI definition in native and fsaverage space
3. Parcellation of MEG-derived envelopes and MRI-derived metrics
4. Export of parcel-level summaries for statistical analysis

Notes:
- Requires precomputed forward solution, epochs, and empty-room recordings.
- Assumes FreeSurfer recon-all outputs and fsaverage template availability.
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

DIRS = load_json('dirs_files.json', os.getcwd())
base_dir = DIRS["delay_base_dir"]

subjects_dir = DIRS["subjects_dir_fs"]
subject = 'fsaverage'
src_fs = mne.setup_source_space(subject, spacing='oct6', subjects_dir=subjects_dir, add_dist=False, n_jobs=10)

latency_aud = load_json('latency_aud.json',os.path.join(os.getcwd(), 'variables'))
latency_vis = load_json('latency_vis.json',os.path.join(os.getcwd(), 'variables'))

def plot_env_subtr_erp(subj, base_dir, cond):
    dir_deriv = os.path.join(base_dir, 'derivatives', cond+'_source', subj, 'meg')
    if not os.path.exists(os.path.join(base_dir, 'derivatives', cond+'_source', 'figures')):
        os.makedirs(os.path.join(base_dir, 'derivatives', cond+'_source', 'figures'))

    stc_env_fs_avg = np.load(os.path.join(dir_deriv, subj + '_task-'+cond+'_avg_env_subtr_fs.npy'))

    if cond == 'aud':
        times = np.load('delay_aud_times_dwsmpl.npy')
        t_baseline = time_to_samples([-.3, -.1], times)
        pk = latency_aud[subj]
        t_win = time_to_samples([pk - .1, pk + .1], times)
    if cond == 'vis':
        times = np.load('delay_vis_times_dwsmpl.npy')
        t_baseline = time_to_samples([-.3, -.1], times)
        pk = latency_vis[subj]
        t_win = time_to_samples([pk - .1, pk + .1], times)

    alpha_pre_fs = stc_env_fs_avg[:, t_baseline[0]:t_baseline[1]].mean(1)
    alpha_post_fs = stc_env_fs_avg[:, t_win[0]:t_win[1]].mean(1)
    alpha_erd_fs = alpha_post_fs / alpha_pre_fs - 1

    cut_off = np.percentile(alpha_erd_fs, 10)
    data_plot = np.zeros(alpha_erd_fs.shape) * np.nan
    data_plot[alpha_erd_fs < cut_off] = alpha_erd_fs[alpha_erd_fs < cut_off]
    plot_brain_views_with_parc(data_plot, filename=os.path.join(base_dir, 'derivatives', cond+'_source', 'figures',
                                                                subj + '_'+cond+'_erd.png'),
                               cmap='viridis',
                               clim=dict(kind='value', lims=[np.nanmin(alpha_erd_fs), cut_off, 0]))


def find_erd_subtrerp_in_label(subj, base_dir, cond):
    dir_deriv = os.path.join(base_dir, 'derivatives', cond+'_source', subj, 'meg')
    fwd = mne.read_forward_solution(os.path.join(base_dir, 'derivatives','meg_preproc', subj, 'anat', subj + '-fwd.fif'))
    for env_type in ['native', 'fs']:
        stc_env_avg = np.load(os.path.join(dir_deriv, subj + '_task-'+cond+'_avg_env_subtr_'+env_type+'.npy'))

        if cond == 'aud':
            times = np.load('delay_aud_times_dwsmpl.npy')
            t_baseline = time_to_samples([-.3, -.1], times)
            pk = latency_aud[subj]
            t_win = time_to_samples([pk - .1, pk + .1], times)
        if cond == 'vis':
            times = np.load('delay_vis_times_dwsmpl.npy')
            t_baseline = time_to_samples([-.3, -.1], times)
            pk = latency_vis[subj]
            t_win = time_to_samples([pk - .1, pk + .1], times)

        alpha_pre = stc_env_avg[:, t_baseline[0]:t_baseline[1]].mean(1)
        alpha_post = stc_env_avg[:, t_win[0]:t_win[1]].mean(1)
        alpha_erd = alpha_post / alpha_pre - 1

        parcellation = dict(name='aparc', abb='DK')
        if env_type == 'native':
            labels = mne.read_labels_from_annot(subject='freesurfer', subjects_dir=os.path.join(base_dir, 'derivatives', 'mprage', subj), parc=parcellation['name'])
        else:
            labels = mne.read_labels_from_annot(subject,
                                                subjects_dir=subjects_dir,
                                                parc=parcellation['name'])
        labels = labels[:-1]

        if cond == 'vis':
            locations = ['pericalcarine-lh','pericalcarine-rh']
        if cond == 'aud':
            locations = ['transversetemporal-lh','transversetemporal-rh','superiortemporal-lh','superiortemporal-rh']
        label_sel = [label for label in labels if label.name in locations]
        if env_type == 'native':
            idx = np.hstack([label_idx_whole_brain(fwd['src'],l)[0] for l in label_sel])
        else:
            idx = np.hstack([label_idx_whole_brain(src_fs, l)[0] for l in label_sel])
        sel_loc = idx[np.argmin(alpha_erd[idx])]
        save_json(subj + '_'+cond+'_erd_sel'+env_type+'.json', dir_deriv, int(sel_loc))


def determine_ROI(subj, base_dir, cond):
    megdata_dir = os.path.join(base_dir, 'derivatives', cond + '_source', subj, 'meg')
    fwd = mne.read_forward_solution(os.path.join(base_dir, 'derivatives','meg_preproc', subj, 'anat', subj + '-fwd.fif'))

    top_8k_native = load_json(subj + '_'+cond+'_erd_selnative.json', megdata_dir)
    n_lh = fwd['src'][0]['nuse']
    hemi = 0 if top_8k_native < n_lh else 1
    top_8k_native = top_8k_native if hemi == 0 else top_8k_native - n_lh
    top_32k_native = fwd['src'][hemi]['vertno'][top_8k_native]
    label = mne.grow_labels('freesurfer', top_32k_native, 20, hemi, subjects_dir=os.path.join(base_dir, 'derivatives', 'mprage', subj))[0]
    idx_32k_native = label.vertices #hemi based
    idx_native = np.hstack([np.where(fwd['src'][hemi]['vertno']==i)[0] for i in idx_32k_native])
    idx_native = idx_native + n_lh if hemi==1 else idx_native
    save_json_from_numpy(subj + '_task-' + cond + '_top_verts_native_8k.json', megdata_dir, idx_native)
    save_pickle(subj + '_task-' + cond + '_top_verts_native_16k.pkl', megdata_dir, [idx_32k_native, label.hemi])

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

    save_json_from_numpy(subj + '_task-' + cond + '_top_verts_fsaverage_16k.json', megdata_dir, idx)


def surf_to_parc_mri(subj, base_dir, cond, subtr=False):
    morph_dir_mpm = os.path.join(base_dir, 'derivatives', 'mpm_fs_1mm')
    mpm_dir = os.path.join(base_dir, 'derivatives', 'secondlevel', 'avg_mpm',  'anat')
    idx = load_json(subj + '_task-' + cond + '_top_verts_fsaverage_16k.json',
                        os.path.join(base_dir, 'derivatives', cond + '_source', subj, 'meg'))

    save_dir = os.path.join(base_dir, 'derivatives', cond+'_source', subj, 'anat')
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # Space for MPM data
    morph_map = mne.read_morph_map(subject_from='fsaverage',subject_to='freesurfer',
                                   subjects_dir=os.path.join(morph_dir_mpm,subj,'anat'))

    n_lh = morph_map[0].shape[1]
    n_rh = morph_map[1].shape[1]

    idx_full = np.zeros((morph_map[0].shape[1]+morph_map[1].shape[1]))
    idx_full[idx]=1

    lh_morphed = morph_map[0].dot(idx_full[:n_lh])
    rh_morphed = morph_map[1].dot(idx_full[n_lh:n_lh + n_rh])

    subject_labels_mpm = np.ceil(np.concatenate([lh_morphed, rh_morphed])).astype(int)

    # read mpms
    mpms = ["R1map", "R2smap", "MTsat"]
    for mpm in mpms:
        filename = os.path.join(mpm_dir, mpm + '_' + subj + '_fa_components_native_selected.npy')
        fa_comps_sel = np.load(filename)

        mpm_parc = np.nanmean(fa_comps_sel[:, np.where(subject_labels_mpm)[0]], axis=1)

        if subtr:
            filename = os.path.join(save_dir, subj + '_'+mpm+'_subtr_parc.joblib')
        else:
            filename = os.path.join(save_dir, subj + '_' + mpm + '_parc.joblib')
        dump(mpm_parc,filename)


def surf_to_parc_meg(subj, base_dir, cond, subtr=False):
    megdata_dir = os.path.join(base_dir, 'derivatives', cond + '_source', subj, 'meg')
    idx_native = load_json(subj + '_task-' + cond + '_top_verts_native_8k.json', megdata_dir)
    if subtr:
        stc_env_native_avg = np.load(os.path.join(megdata_dir, subj + '_task-'+cond+'_avg_env_subtr_native.npy'))
    else:
        stc_env_native_avg = np.load(os.path.join(megdata_dir, subj + '_task-'+cond+'_avg_env_native.npy'))

    # parcellate
    stc_env_native_avg_parc = np.mean(stc_env_native_avg[idx_native], axis=0)

    if subtr:
        dump(stc_env_native_avg_parc,os.path.join(megdata_dir, subj + '_task-'+cond+'_char_subtr_native_parc.joblib'))
    else:
        dump(stc_env_native_avg_parc,
             os.path.join(megdata_dir, subj + '_task-' + cond + '_char_native_parc.joblib'))

if __name__ == '__main__':
    subj = sys.argv[1]
    print(subj)
    plot_env_subtr_erp(subj, base_dir, cond='aud')
    plot_env_subtr_erp(subj, base_dir, cond='vis')
    find_erd_subtrerp_in_label(subj, base_dir, cond='aud')
    find_erd_subtrerp_in_label(subj, base_dir, cond='vis')
    determine_ROI(subj, base_dir, cond='aud')
    determine_ROI(subj, base_dir, cond='vis')
    surf_to_parc_mri(subj, base_dir, cond='aud', subtr=True)
    surf_to_parc_mri(subj, base_dir, cond='vis', subtr=True)
    surf_to_parc_meg(subj, base_dir, cond='aud', subtr=True)
    surf_to_parc_meg(subj, base_dir, cond='vis', subtr=True)
