"""
Generate cortical surface visualizations and regional analyses of
myelin-sensitive MRI measures and event-related desynchronization
(ERD) across two datasets.

The script produces the following visualization:

1. FA component visualization

2. Julich-Brain cortical-depth profiles for left M1 and right S1 in MyelinMEG,
     and bilateral A1 and V1 in the Delay dataset.

3. ERD spatial distributions on the cortex.

4. ERD analysis group-average amplitude changes with standard
     errors of the mean (SEM).

Input data and configuration:
    - `dirs_files.json`: dataset directory configuration.
    - `participants.tsv`: MyelinMEG participant IDs.
    - `delay_ids.json`: Delay participant IDs.
    - `fa_selected.json`: selected FA component indices.
    - Medial-wall vertex masks and condition-specific time vectors.
    - MRI-derived cortical-depth data, projected FA components,
      MEG source-space envelopes, and regional time courses.

Output:
    Figures are saved in PNG, SVG, and/or PDF format in the
    `plots` directory under the current working directory.
"""

import os
os.environ["QT_API"] = "pyqt5"
import matplotlib as mpl
mpl.use("Qt5Agg")
from matplotlib import pyplot as plt
import siibra
from joblib import load
from scipy.stats import zscore
import numpy as np
import pandas as pd
from tools_general import load_json
from tools_plotting import plot_brain_views_with_parc, plot_with_sem
from tools_signal import time_to_samples

DIRS = load_json('dirs_files.json',os.getcwd())
base_dir_myelinmeeg_mri = DIRS["myelinmeeg_base_dir"]
base_dir_myelinmeeg_meg = DIRS["myelinmeeg_base_dir_meg"]
base_dir_delay = DIRS["delay_base_dir"]
ids_myelinmeeg = pd.read_csv(os.path.join(base_dir_myelinmeeg_mri, 'participants.tsv'), sep='\t')['participant_id'].to_numpy()
ids_delay = load_json('delay_ids.json',os.getcwd())

n_verts_hemi = 163842

V1_name = ['Area hOc1 (V1, 17, CalcS) left','Area hOc1 (V1, 17, CalcS) right']
S1_name = ['Area 3b (PostCG) left','Area 3b (PostCG) right']
M1_name = ['Area 4a (PreCG) left','Area 4a (PreCG) right']
A1_name = [['Area Te 1.0 (HESCHL) left','Area Te 1.1 (HESCHL) left','Area Te 1.2 (HESCHL) left'],
           ['Area Te 1.0 (HESCHL) right','Area Te 1.1 (HESCHL) right','Area Te 1.2 (HESCHL) right']]

region_groups = {
    'V1_left': V1_name[0],
    'S1_left': S1_name[0],
    'M1_left': M1_name[0],
    'A1_left': A1_name[0],
    'V1_right': V1_name[1],
    'S1_right': S1_name[1],
    'M1_right': M1_name[1],
    'A1_right': A1_name[1]
}

def plot_FA_components_myelinmeeg(base_dir):
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'secondlevel', 'avg_mpm', 'ses-01', 'anat')
    medial_wall = np.hstack([load_json('sch_medial_wall_full.json',os.getcwd())[0],
                             np.array(load_json('sch_medial_wall_full.json',os.getcwd())[1])+n_verts_hemi])
    medial_wall_mt = np.load(os.path.join(derivatives_dir, 'MTsat_ses-01_medial_wall_verts.npy'))
    mpms = ["R1map", "R2smap", "MTsat"]

    fa_selected = load_json('fa_selected.json', derivatives_dir)

    names = {'R1map':['R1 deep, 1/s', 'R1 mid-cortical, 1/s', 'R1 superficial, 1/s'],
             'R2smap':['R2* mid-cortical', 'R2* superficial', 'R2* deep'],
             'MTsat':['MTsat deep, 1/s', 'MTsat mid-cortical, 1/s', 'MTsat superficial, 1/s']}

    for mpm in mpms:

        FA_comp_full = np.load(os.path.join(derivatives_dir, mpm + '_ses-01_FA_components_projected.npy'))
        for i, comp in enumerate(fa_selected[mpm]):
            idx = np.abs(comp) if comp != 0 else 0
            filename = os.path.join(os.getcwd(),'plots', 'myelinmeeg_'+ mpm + '_ses-01_FA_comp_' + str(idx) + '_projected.pdf')
            X = FA_comp_full[idx]
            X[medial_wall] = np.nan
            X[medial_wall_mt] = np.nan
            X_notnan = X[~np.isnan(X)]
            clim = dict(kind='value',
                        lims=[np.percentile(X_notnan, 1), np.percentile(X_notnan, 50),
                              np.percentile(X_notnan, 99)])
            plot_brain_views_with_parc(X, colorbar_label=names[mpm][i],filename=filename,
                                       cmap='viridis',
                                       full=True, clim=clim)


def plot_myelin_profile_myelinmeeg(base_dir):
    julich_mpm = siibra.get_map(space="FREESURFER_FSAVERAGE", parcellation="julich 3.1", maptype="labelled")
    mapimg_lh = julich_mpm.fetch(variant='pial', fragment='left')
    mapimg_rh = julich_mpm.fetch(variant='pial', fragment='right')
    label_names = {j: i for i, j in zip(julich_mpm.labels, julich_mpm.regions)}
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'secondlevel', 'avg_mpm', 'ses-01', 'anat')
    mpms = ["R1map", "R2smap", "MTsat"]
    for impm, mpm in enumerate(mpms):
        mpm_data = np.load(os.path.join(derivatives_dir, mpm + '_ses-01_11depths_avg.npy'))

        mpm_parc = {}
        for label_name, label_idx in label_names.items():
            mpm_parc.update(
                {label_name: np.nanmean(mpm_data[:,:n_verts_hemi][:,np.where(mapimg_lh['labels'] == label_idx)[0]], axis=1)})
            mpm_parc.update(
                {label_name[:-4]+'right': np.nanmean(mpm_data[:,n_verts_hemi:][:,np.where(mapimg_rh['labels'] == label_idx)[0]], axis=1)})

        plt.rcParams.update({"font.size": 14, "axes.titlesize": 20,
                             "axes.labelsize": 16, "figure.facecolor": "white"})

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(mpm_parc[region_groups['M1_left']], label='M1', lw=3,color="b")
        ax.set_xlabel('Cortical depth, pial <-> white matter')
        ax.set_ylabel(mpm)
        plt.locator_params(nbins=4)
        plt.title(mpm+' profile in M1 on the left')
        plt.savefig(os.path.join(os.getcwd(), 'plots', 'myelinmeeg_JBA_M1_myelin'+mpm+'.png'))
        plt.savefig(os.path.join(os.getcwd(), 'plots', 'myelinmeeg_JBA_M1_myelin'+mpm+'.svg'))
        plt.close()

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(mpm_parc[region_groups['S1_right']], label='M1', lw=3,color="b")
        ax.set_xlabel('Cortical depth, pial <-> white matter')
        ax.set_ylabel(mpm)
        plt.locator_params(nbins=4)
        plt.title(mpm+' profile in S1 on the right')
        plt.savefig(os.path.join(os.getcwd(), 'plots', 'myelinmeeg_JBA_S1_myelin'+mpm+'.png'))
        plt.savefig(os.path.join(os.getcwd(), 'plots', 'myelinmeeg_JBA_S1_myelin'+mpm+'.svg'))
        plt.close()


def plot_erd_spatial_myelinmeeg(base_dir,ids):
    medial_wall = np.load('sch_medial_wall_8k.npy')
    conds = ['mov','mns']
    names = ['ERD (%), movement condition', 'ERD (%), somatosensory condition']
    for icond, cond in enumerate(conds):
        grand_average = []
        for subj in ids:
            dir_deriv = os.path.join(base_dir, 'derivatives', cond+'_source', subj, 'ses-1', 'meg')
            stc_env_fs_avg = np.load(os.path.join(dir_deriv, subj + '_ses-1_task-'+cond+'_avg_env_subtr_fs.npy'))
            grand_average.append(stc_env_fs_avg)
        grand_average = np.mean(grand_average, axis=0)
        times = np.load('myelinmeeg_'+cond+'_times_dwsmpl.npy')
        if cond == 'mov':
            t_baseline = time_to_samples([-2.25, -2.05], times)
            t_win = time_to_samples([-0.2, 0], times)
        else:
            t_baseline = time_to_samples([-.3, -.1], times)
            t_win = time_to_samples([0.25, 0.45], times)
        alpha_pre = grand_average[:,t_baseline[0]:t_baseline[1]].mean(1)
        alpha_post = grand_average[:,t_win[0]:t_win[1]].mean(1)
        alpha_erd = alpha_post / alpha_pre - 1
        X = alpha_erd
        X[medial_wall] = np.nan
        X_notnan = X[~np.isnan(X)]
        filename = os.path.join(os.getcwd(), 'plots', 'myelinmeeg_task-'+cond+'_ses-01_ERD.pdf')
        clim = dict(kind='value',
                    lims=[np.percentile(X_notnan, 1), np.percentile(X_notnan, 50),
                          np.percentile(X_notnan, 99)])
        plot_brain_views_with_parc(X, colorbar_label=names[icond], filename=filename,
                                   cmap='viridis',
                                   full=False, clim=clim)


def plot_erd_temporal_myelinmeeg(base_dir,ids):
    times_mov = np.load('myelinmeeg_mov_times_dwsmpl.npy')
    times_mns = np.load('myelinmeeg_mns_times_dwsmpl.npy')
    t_baseline_mov = time_to_samples([-2.25, -2.05], times_mov)
    t_baseline_mns = time_to_samples([-.3, -.1], times_mns)

    envelope_mov = []
    envelope_mns = []
    for subj in ids:
        data_mov = load(os.path.join(base_dir, 'derivatives', 'mov_source', subj, 'ses-1', 'meg',
                                     subj + '_ses-1_task-mov_char_subtr_fs_parc.joblib'))
        data_mns = load(os.path.join(base_dir, 'derivatives', 'mns_source', subj, 'ses-1', 'meg',
                                     subj + '_ses-1_task-mns_char_subtr_fs_parc.joblib'))

        envelope_mov.append(data_mov[region_groups['M1_left']])
        envelope_mns.append(data_mns[region_groups['S1_right']])

    envelope_mov = np.array(envelope_mov)
    envelope_mns = np.array(envelope_mns)

    env_baseline = np.mean(envelope_mov[:, t_baseline_mov[0]:t_baseline_mov[1]], axis=1)
    envelope_mov_scaled = np.array([envelope_mov[i_subj] / env_baseline[i_subj] - 1 for i_subj in range(len(ids))])
    env_baseline = np.mean(envelope_mns[:, t_baseline_mns[0]:t_baseline_mns[1]], axis=1)
    envelope_mns_scaled = np.array([envelope_mns[i_subj] / env_baseline[i_subj] - 1 for i_subj in range(len(ids))])

    plt.rcParams.update({"font.size": 14, "axes.titlesize": 20,
                         "axes.labelsize": 16, "figure.facecolor": "white"})

    fig, ax = plt.subplots(figsize=(8, 6))
    plot_with_sem(
            times_mov[100:-100], envelope_mov_scaled[:,100:-100]*100, ax,
            color="b", sem_color=None, alpha=0.3, label=None, xlabel="Time, s", ylabel="Amplitude change in %",
            xlim=[-2, .3], ylim=None, show_sem=True, legend=False,
    )
    plt.locator_params(nbins=4)
    plt.title('Alpha amplitude envelope, movement condition')
    plt.savefig(os.path.join(os.getcwd(), 'plots', 'myelinmeeg_JBA_M1_time_course.png'))
    plt.savefig(os.path.join(os.getcwd(), 'plots', 'myelinmeeg_JBA_M1_time_course.svg'))
    plt.close()


    fig, ax = plt.subplots(figsize=(8, 6))
    plot_with_sem(
            times_mns[100:-100], envelope_mns_scaled[:,100:-100]*100, ax, # *100 to make %
            color="b", sem_color=None, alpha=0.3, label=None, xlabel="Time, s", ylabel="Amplitude change in %",
            xlim=[-.5, 1.], ylim=None, show_sem=True, legend=False,
    )
    plt.locator_params(nbins=4)
    plt.title('Alpha amplitude envelope, somatosensory condition')
    plt.savefig(os.path.join(os.getcwd(), 'plots', 'myelinmeeg_JBA_S1_time_course.png'))
    plt.savefig(os.path.join(os.getcwd(), 'plots', 'myelinmeeg_JBA_S1_time_course.svg'))
    plt.close()


def plot_FA_components_delay(base_dir):
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'secondlevel', 'avg_mpm', 'anat')
    medial_wall = np.hstack([load_json('sch_medial_wall_full.json', os.getcwd())[0],
                             np.array(load_json('sch_medial_wall_full.json', os.getcwd())[1]) + n_verts_hemi])
    medial_wall_mt = np.load(os.path.join(derivatives_dir, 'MTsat_medial_wall_verts.npy'))
    mpms = ["R1map", "R2smap", "MTsat"]

    fa_selected = load_json('fa_selected.json', derivatives_dir)

    names = {'R1map':['R1 mid-cortical, 1/s', 'R1 superficial, 1/s', 'R1 deep, 1/s', 'R1 superficial, 1/s'],
             'R2smap':['R2* superficial','R2* superficial','R2* deep','R2* mid-cortical' ],
             'MTsat':['MTsat mid-cortical, 1/s', 'MTsat superficial, 1/s','MTsat deep, 1/s', 'MTsat superficial, 1/s']}

    for mpm in mpms:

        FA_comp_full = np.load(os.path.join(derivatives_dir, mpm + '_FA_components_projected.npy'))
        for i, comp in enumerate(fa_selected[mpm]):
            idx = np.abs(comp) if comp != 0 else 0
            filename = os.path.join(os.getcwd(),'plots', 'delay_'+ mpm + '_FA_comp_' + str(idx) + '_projected.pdf')
            X = FA_comp_full[idx]
            X[medial_wall] = np.nan
            X[medial_wall_mt] = np.nan
            X_notnan = X[~np.isnan(X)]
            clim = dict(kind='value',
                        lims=[np.percentile(X_notnan, 1), np.percentile(X_notnan, 50),
                              np.percentile(X_notnan, 99)])
            plot_brain_views_with_parc(X, colorbar_label=names[mpm][i],filename=filename,
                                       cmap='viridis',
                                       full=True, clim=clim)


def plot_myelin_profile_delay(base_dir):
    julich_mpm = siibra.get_map(space="FREESURFER_FSAVERAGE", parcellation="julich 3.1", maptype="labelled")
    mapimg_lh = julich_mpm.fetch(variant='pial', fragment='left')
    mapimg_rh = julich_mpm.fetch(variant='pial', fragment='right')
    label_names = {j: i for i, j in zip(julich_mpm.labels, julich_mpm.regions)}
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'secondlevel', 'avg_mpm', 'anat')
    mpms = ["R1map", "R2smap", "MTsat"]
    for impm, mpm in enumerate(mpms):
        mpm_data = np.load(os.path.join(derivatives_dir, mpm + '_11depths_avg.npy'))

        mpm_parc = {}
        for label_name, label_idx in label_names.items():
            mpm_parc.update(
                {label_name: np.nanmean(mpm_data[:,:n_verts_hemi][:,np.where(mapimg_lh['labels'] == label_idx)[0]], axis=1)})
            mpm_parc.update(
                {label_name[:-4]+'right': np.nanmean(mpm_data[:,n_verts_hemi:][:,np.where(mapimg_rh['labels'] == label_idx)[0]], axis=1)})

        plt.rcParams.update({"font.size": 14, "axes.titlesize": 20,
                             "axes.labelsize": 16, "figure.facecolor": "white"})

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(np.mean([mpm_parc[reg] for reg in np.hstack(A1_name)], axis=0), label='A1', lw=3,color="b")
        ax.set_xlabel('Cortical depth, pial <-> white matter')
        ax.set_ylabel(mpm)
        plt.locator_params(nbins=4)
        plt.title(mpm+' profile in A1, bilateral')
        plt.savefig(os.path.join(os.getcwd(), 'plots', 'delay_JBA_A1_myelin'+mpm+'.png'))
        plt.savefig(os.path.join(os.getcwd(), 'plots', 'delay_JBA_A1_myelin'+mpm+'.svg'))
        plt.close()

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(np.mean([mpm_parc[reg] for reg in np.hstack(V1_name)], axis=0), label='V1', lw=3,color="b")
        ax.set_xlabel('Cortical depth, pial <-> white matter')
        ax.set_ylabel(mpm)
        plt.locator_params(nbins=4)
        plt.title(mpm+' profile in V1, bilateral')
        plt.savefig(os.path.join(os.getcwd(), 'plots', 'delay_JBA_V1_myelin'+mpm+'.png'))
        plt.savefig(os.path.join(os.getcwd(), 'plots', 'delay_JBA_V1_myelin'+mpm+'.svg'))
        plt.close()


def plot_erd_spatial_delay(base_dir,ids):
    medial_wall = np.load('sch_medial_wall_8k.npy')
    conds = ['aud','vis']
    names = ['ERD (%), auditory condition', 'ERD (%), visual condition']
    for icond, cond in enumerate(conds):
        grand_average = []
        for subj in ids:
            dir_deriv = os.path.join(base_dir, 'derivatives', cond+'_source', subj, 'meg')
            stc_env_fs_avg = np.load(os.path.join(dir_deriv, subj + '_task-'+cond+'_avg_env_subtr_fs.npy'))
            grand_average.append(stc_env_fs_avg)
        grand_average = np.mean(grand_average, axis=0)
        times = np.load('delay_'+cond+'_times_dwsmpl.npy')
        t_baseline = time_to_samples([-.3, -.1], times)
        if cond == 'aud':
            t_win = time_to_samples([0.25, 0.45], times)
        else:
            t_win = time_to_samples([0.15, 0.35], times)
        alpha_pre = grand_average[:,t_baseline[0]:t_baseline[1]].mean(1)
        alpha_post = grand_average[:,t_win[0]:t_win[1]].mean(1)
        alpha_erd = alpha_post / alpha_pre - 1
        X = alpha_erd
        X[medial_wall] = np.nan
        X_notnan = X[~np.isnan(X)]
        filename = os.path.join(os.getcwd(), 'plots', 'delay_task-'+cond+'_ERD.pdf')
        clim = dict(kind='value',
                    lims=[np.percentile(X_notnan, 1), np.percentile(X_notnan, 50),
                          np.percentile(X_notnan, 99)])
        plot_brain_views_with_parc(X, colorbar_label=names[icond], filename=filename,
                                   cmap='viridis',
                                   full=False, clim=clim)


def plot_erd_temporal_delay(base_dir,ids):
    times_aud = np.load('delay_aud_times_dwsmpl.npy')
    times_vis = np.load('delay_vis_times_dwsmpl.npy')
    t_baseline_aud = time_to_samples([-.3, -.1], times_aud)
    t_baseline_vis = time_to_samples([-.3, -.1], times_vis)

    envelope_aud = []
    envelope_vis = []
    for subj in ids:
        data_aud = load(os.path.join(base_dir, 'derivatives', 'aud_source', subj, 'meg',
                                     subj + '_task-aud_char_subtr_fs_parc.joblib'))
        data_vis = load(os.path.join(base_dir, 'derivatives', 'vis_source', subj, 'meg',
                                     subj + '_task-vis_char_subtr_fs_parc.joblib'))

        envelope_aud.append(np.mean([data_aud[reg] for reg in np.hstack(A1_name)], axis=0))
        envelope_vis.append(np.mean([data_vis[reg] for reg in np.hstack(V1_name)], axis=0))

    envelope_aud = np.array(envelope_aud)
    envelope_vis = np.array(envelope_vis)

    env_baseline = np.mean(envelope_aud[:, t_baseline_aud[0]:t_baseline_aud[1]], axis=1)
    envelope_aud_scaled = np.array([envelope_aud[i_subj] / env_baseline[i_subj] - 1 for i_subj in range(len(ids))])
    env_baseline = np.mean(envelope_vis[:, t_baseline_vis[0]:t_baseline_vis[1]], axis=1)
    envelope_vis_scaled = np.array([envelope_vis[i_subj] / env_baseline[i_subj] - 1 for i_subj in range(len(ids))])

    plt.rcParams.update({"font.size": 14, "axes.titlesize": 20,
                         "axes.labelsize": 16, "figure.facecolor": "white"})

    fig, ax = plt.subplots(figsize=(8, 6))
    plot_with_sem(
            times_aud[100:-100], envelope_aud_scaled[:,100:-100]*100, ax,
            color="b", sem_color=None, alpha=0.3, label=None, xlabel="Time, s", ylabel="Amplitude change in %",
            xlim=[-.5, 1.], ylim=None, show_sem=True, legend=False,
    )
    plt.locator_params(nbins=4)
    plt.title('Alpha amplitude envelope, auditory condition')
    plt.savefig(os.path.join(os.getcwd(), 'plots', 'delay_JBA_A1_time_course.png'))
    plt.savefig(os.path.join(os.getcwd(), 'plots', 'delay_JBA_A1_time_course.svg'))
    plt.close()


    fig, ax = plt.subplots(figsize=(8, 6))
    plot_with_sem(
            times_vis[100:-100], envelope_vis_scaled[:,100:-100]*100, ax,
            color="b", sem_color=None, alpha=0.3, label=None, xlabel="Time, s", ylabel="Amplitude change in %",
            xlim=[-.5, 1.], ylim=None, show_sem=True, legend=False,
    )
    plt.locator_params(nbins=4)
    plt.title('Alpha amplitude envelope, visual condition')
    plt.savefig(os.path.join(os.getcwd(), 'plots', 'delay_JBA_V1_time_course.png'))
    plt.savefig(os.path.join(os.getcwd(), 'plots', 'delay_JBA_V1_time_course.svg'))
    plt.close()


def plot_FA_components_avg(base_dir_myelinmeeg, base_dir_delay):

    derivatives_dir_myelinmeeg = os.path.join(base_dir_myelinmeeg, 'derivatives', 'secondlevel', 'avg_mpm', 'ses-01','anat')
    derivatives_dir_delay = os.path.join(base_dir_delay, 'derivatives', 'secondlevel', 'avg_mpm', 'anat')
    medial_wall = np.hstack([load_json('sch_medial_wall_full.json', os.getcwd())[0],
                             np.array(load_json('sch_medial_wall_full.json', os.getcwd())[1]) + n_verts_hemi])
    medial_wall_mt_myelinmeeg = np.load(os.path.join(derivatives_dir_myelinmeeg, 'MTsat_ses-01_medial_wall_verts.npy'))
    medial_wall_mt_delay = np.load(os.path.join(derivatives_dir_delay, 'MTsat_medial_wall_verts.npy'))
    mpms = ["R1map", "R2smap", "MTsat"]

    names = {'R1map':[ 'R1 superficial, zscore', 'R1 mid-cortical, zscore','R1 deep, zscore'],
             'R2smap':['R2* superficial, zscore','R2* mid-cortical, zscore','R2* deep, zscore'],
             'MTsat':[ 'MTsat superficial, zscore','MTsat mid-cortical, zscore','MTsat deep, zscore']}

    correspondence = {'R1map':[ [1,2],[0,1],[2,0] ],
             'R2smap':[ [1,1],[3,0],[2,3] ],
             'MTsat':[ [1,2],[0,1],[2,0] ]} # delay first

    for mpm in mpms:

        FA_comp_full_delay = np.load(os.path.join(derivatives_dir_delay, mpm + '_FA_components_projected.npy'))
        FA_comp_full_myelinmeeg = np.load(os.path.join(derivatives_dir_myelinmeeg, mpm + '_ses-01_FA_components_projected.npy'))
        for i, comp in enumerate(correspondence[mpm]):
            idx_delay = np.abs(comp[0]) if comp[0] != 0 else 0
            idx_myelinmeeg = np.abs(comp[1]) if comp[1] != 0 else 0
            filename = os.path.join(os.getcwd(),'plots', 'avg_'+ mpm + '_FA_comp_' + str(i) + '_projected.pdf')
            X_delay = FA_comp_full_delay[idx_delay]
            X_delay[medial_wall] = np.nan
            X_delay[medial_wall_mt_delay] = np.nan
            X_delay[medial_wall_mt_myelinmeeg] = np.nan
            X_myelinmeeg = FA_comp_full_myelinmeeg[idx_myelinmeeg]
            X_myelinmeeg[medial_wall] = np.nan
            X_myelinmeeg[medial_wall_mt_delay] = np.nan
            X_myelinmeeg[medial_wall_mt_myelinmeeg] = np.nan
            X = .5*(zscore(X_delay,nan_policy='omit') + zscore(X_myelinmeeg,nan_policy='omit'))
            X_notnan = X[~np.isnan(X)]
            clim = dict(kind='value',
                        lims=[np.percentile(X_notnan, 1), np.percentile(X_notnan, 50),
                              np.percentile(X_notnan, 99)])
            plot_brain_views_with_parc(X, colorbar_label=names[mpm][i],filename=filename,
                                       cmap='viridis',
                                       full=True, clim=clim)

if __name__ == '__main__':
    plot_FA_components_myelinmeeg(base_dir_myelinmeeg_mri)
    plot_myelin_profile_myelinmeeg(base_dir_myelinmeeg_mri)
    plot_erd_spatial_myelinmeeg(base_dir_myelinmeeg_meg, ids_myelinmeeg)
    plot_erd_temporal_myelinmeeg(base_dir_myelinmeeg_meg, ids_myelinmeeg)

    plot_FA_components_delay(base_dir_delay)
    plot_myelin_profile_delay(base_dir_delay)
    plot_erd_spatial_delay(base_dir_delay, ids_delay)
    plot_erd_temporal_delay(base_dir_delay, ids_delay)

