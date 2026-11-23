"""
The script produces the visualization of ERD group-average amplitude changes with standard
     errors of the mean (SEM).

Output:
    Figures are saved in PNG, SVG, and/or PDF format in the
    `plots` directory under the current working directory.
"""

import os
import matplotlib as mpl
mpl.use("Qt5Agg")
from matplotlib import pyplot as plt
from joblib import load
import numpy as np
import pandas as pd
from tools_general import load_json
from tools_plotting import plot_with_sem
from tools_signal import time_to_samples


DIRS = load_json('dirs_files.json',os.getcwd())
base_dir_myelinmeeg_mri = DIRS["myelinmeeg_base_dir"]
base_dir_myelinmeeg_meg = DIRS["myelinmeeg_base_dir_meg"]
base_dir_delay = DIRS["delay_base_dir"]
ids_myelinmeeg = pd.read_csv(os.path.join(base_dir_myelinmeeg_mri, 'participants.tsv'), sep='\t')['participant_id'].to_numpy()
ids_delay = load_json('delay_ids.json',os.getcwd())

n_verts_hemi = 163842


def plot_erd_temporal_myelinmeeg(ids):
    times_mov = np.load('myelinmeeg_mov_times_dwsmpl.npy')
    times_mns = np.load('myelinmeeg_mns_times_dwsmpl.npy')
    t_baseline_mov = time_to_samples([-2.25, -2.05], times_mov)
    t_baseline_mns = time_to_samples([-.3, -.1], times_mns)

    envelope_mov = []
    envelope_mns = []
    for subj in ids:
        data_mov = load(os.path.join(base_dir_myelinmeeg_meg, 'derivatives', 'mov_source', subj, 'ses-1', 'meg',
                                     subj + '_ses-1_task-mov_char_subtr_native_parc.joblib'))
        data_mns = load(os.path.join(base_dir_myelinmeeg_meg, 'derivatives', 'mns_source', subj, 'ses-1', 'meg',
                                     subj + '_ses-1_task-mns_char_subtr_native_parc.joblib'))

        envelope_mov.append(data_mov)
        envelope_mns.append(data_mns)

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
    plt.savefig(os.path.join(os.getcwd(), 'plots', 'myelinmeeg_native_M1_time_course.png'))
    plt.savefig(os.path.join(os.getcwd(), 'plots', 'myelinmeeg_native_M1_time_course.svg'))
    plt.close()


    fig, ax = plt.subplots(figsize=(8, 6))
    plot_with_sem(
            times_mns[100:-100], envelope_mns_scaled[:,100:-100]*100, ax, # *100 to make %
            color="b", sem_color=None, alpha=0.3, label=None, xlabel="Time, s", ylabel="Amplitude change in %",
            xlim=[-.5, 1.], ylim=None, show_sem=True, legend=False,
    )
    plt.locator_params(nbins=4)
    plt.title('Alpha amplitude envelope, somatosensory condition')
    plt.savefig(os.path.join(os.getcwd(), 'plots', 'myelinmeeg_native_S1_time_course.png'))
    plt.savefig(os.path.join(os.getcwd(), 'plots', 'myelinmeeg_native_S1_time_course.svg'))
    plt.close()


def plot_erd_temporal_delay(ids):
    times_aud = np.load('delay_aud_times_dwsmpl.npy')
    times_vis = np.load('delay_vis_times_dwsmpl.npy')
    t_baseline_aud = time_to_samples([-.3, -.1], times_aud)
    t_baseline_vis = time_to_samples([-.3, -.1], times_vis)

    envelope_aud = []
    envelope_vis = []
    for subj in ids:
        data_aud = load(os.path.join(base_dir_delay, 'derivatives', 'aud_source', subj, 'meg',
                                     subj + '_task-aud_char_subtr_native_parc.joblib'))
        data_vis = load(os.path.join(base_dir_delay, 'derivatives', 'vis_source', subj, 'meg',
                                     subj + '_task-vis_char_subtr_native_parc.joblib'))

        envelope_aud.append(data_aud)
        envelope_vis.append(data_vis)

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
    plt.savefig(os.path.join(os.getcwd(), 'plots', 'delay_native_A1_time_course.png'))
    plt.savefig(os.path.join(os.getcwd(), 'plots', 'delay_native_A1_time_course.svg'))
    plt.close()


    fig, ax = plt.subplots(figsize=(8, 6))
    plot_with_sem(
            times_vis[100:-100], envelope_vis_scaled[:,100:-100]*100, ax,
            color="b", sem_color=None, alpha=0.3, label=None, xlabel="Time, s", ylabel="Amplitude change in %",
            xlim=[-.5, 1.], ylim=None, show_sem=True, legend=False,
    )
    plt.locator_params(nbins=4)
    plt.title('Alpha amplitude envelope, visual condition')
    plt.savefig(os.path.join(os.getcwd(), 'plots', 'delay_native_V1_time_course.png'))
    plt.savefig(os.path.join(os.getcwd(), 'plots', 'delay_native_V1_time_course.svg'))
    plt.close()


if '__main__' == __name__:
    plot_erd_temporal_myelinmeeg(ids_myelinmeeg)
    plot_erd_temporal_delay(ids_delay)