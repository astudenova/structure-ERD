"""
Analyze and visualize alpha-band amplitude envelope responses from HNN simulations
across parameter-sensitivity experiments.

The analysis pipeline includes:
    - Loading subject-level simulation data from experiment directories.
    - Computing alpha-band amplitude envelopes.
    - Calculating pre- versus post-stimulus correlations across subjects.
    - Calculating ERD and peak latency for each subject.
    - Correlating ERD and peak latency with parameter values.
    - Generating plots of correlations and average amplitude envelopes
      across parameter-sensitivity experiments.

The script supports three parameter-sensitivity experiment groups:
    - Inhibitory parameters (TUNABLE_PARAMS_INH).
    - Excitatory parameters (TUNABLE_PARAMS_EXC).
    - Combined inhibitory and excitatory parameters (TUNABLE_PARAMS_INH_EXC).

Outputs:
    Figures are saved in the directory specified by ``dir_figures``.

Main functions:
    load_data:
        Load simulation data for a specified experiment folder.

    compute_trial_correlation:
        Calculate pre- versus post-stimulus amplitude correlations
        across trials for each subject.

    compute_subject_correlation:
        Calculate the pre- versus post-stimulus amplitude correlation
        across subjects using trial-averaged envelopes.

    compute_erd_and_latency:
        Calculate subject-level ERD and the corresponding peak latency.

    plot_corr_erd_lat:
        Plot correlations between swept parameter values, ERD, and
        peak latency.

    run_analysis:
        Run the analysis pipeline for one experiment folder.

    run_sensitivity_analysis:
        Process a set of parameter-sensitivity experiments and generate
        the associated plots.

"""
import os
import numpy as np
import matplotlib as mpl
mpl.use("Qt5Agg")
from tools_general import load_json
from tools_plotting import plot_with_sem
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from tools_signal import compute_envelope, time_to_samples, pk_latencies_amplitudes, filter_in_alpha_band

DIRS = load_json('dirs_files.json', os.getcwd())
hnn_dir = DIRS['hnn_dir']
dir_figures = './plots'

# --------------------------------------------------------------------------
# loading / envelope
# --------------------------------------------------------------------------

def load_data(folder_name, n_subjects):
    data_dir = os.path.join(hnn_dir, folder_name)
    return np.array([
        np.load(os.path.join(data_dir, f'subj_{i_subj + 1}.npy'))
        for i_subj in range(n_subjects)
    ])


def build_sweep_arrays(n_subjects):
    return {
        'weights_subj_exo': np.linspace(2, 12, n_subjects) * 1e-3,        # 0.8 is the threshold for firing
        'weights_subj_std': np.linspace(2, 30, n_subjects),               # burst_std
        'weights_subj_conn': np.linspace(1, 50, n_subjects),              # connectivity multiplier
        'weights_subj_delays': np.linspace(0.05, 0.15, n_subjects) * 10,  # delays
        'weights_subj_freq': np.linspace(8, 12, n_subjects),
        'weights_subj_mult': np.linspace(0.5, 1.5, n_subjects),           # weight multiplier
    }


# --------------------------------------------------------------------------
# plots
# --------------------------------------------------------------------------

def plot_all_envelopes(time, env, n_subjects, folder_name):
    """Average envelope per subject, plotting all subjects."""
    plt.rcParams.update({"font.size": 14, "axes.titlesize": 20,
                         "axes.labelsize": 16, "figure.facecolor": "white"})
    colors = plt.cm.viridis(np.linspace(0.15, 0.9, n_subjects))

    for i_subj in range(n_subjects):
        plt.plot(time, np.mean(env[i_subj], axis=0), c=colors[i_subj])

    # plt.axvline(x=550., linestyle='--')
    # plt.axvline(x=700.-550.)
    plt.xlim([200, 1000])
    plt.xlabel('Time, ms')
    plt.ylabel('Alpha amplitude envelope, a.u.')
    plt.locator_params(nbins=4)
    plt.savefig(os.path.join(dir_figures, f'{folder_name}_all.png'))
    plt.savefig(os.path.join(dir_figures, f'{folder_name}_all.svg'))
    plt.close()


def plot_filtered_erp(time, data, n_subjects, folder_name, fs=4000, padlen=200):
    """Optional: same idea as plot_first_last_envelope but on the filtered
    ERP instead of the envelope."""
    colors = plt.cm.Blues(np.linspace(0.3, 1, n_subjects))
    for i_subj in range(n_subjects):
        if i_subj < 10 or i_subj > n_subjects - 10:
            filtered = filter_in_alpha_band(data[i_subj], fs=fs, padlen=padlen)
            plt.plot(time, np.mean(filtered, axis=0), c=colors[i_subj])
    plt.axvline(x=550.)
    plt.axvline(x=700.)
    plt.xlim([200, 1000])
    plt.xlabel('Time, ms')
    plt.ylabel('Amplitude, a.u.')
    plt.title('ERP')
    plt.savefig(os.path.join(dir_figures, f'{folder_name}_erp_filtered.png'))
    plt.close()


def plot_random_pick(time, data, n_trials, folder_name, n_panels=15):
    """Plot a random selection of individual trials across subjects."""
    fig, ax = plt.subplots(5, 3, sharey=True, sharex=True)
    ax = ax.flatten()
    subj_pick = np.arange(5, 5 + n_panels)
    trial_pick = np.random.randint(0, n_trials, n_panels)
    for i in range(n_panels):
        ax[i].plot(time, data[subj_pick[i], trial_pick[i]])
        ax[i].axvline(x=550.)
        ax[i].axvline(x=700.)
        ax[i].set_xlim([200, 1000])
        ax[i].set_xlabel('Time, ms')
        ax[i].set_ylabel('Amplitude, a.u.')
    ax[0].set_ylim([-40, 10])
    plt.savefig(os.path.join(dir_figures, f'{folder_name}_random_pick.png'))
    plt.close()


def bin_by_pretrial_amplitude(env, time, n_subjects, win_pre=(200, 400), n_bins=5):
    """For each subject, bin trials by their pre-stimulus amplitude and
    average the envelope within each bin."""
    win_pre_idx = time_to_samples(list(win_pre), times=time)
    env_binned = np.zeros((n_subjects, n_bins, len(time)))
    for i_subj in range(n_subjects):
        env_t = env[i_subj]
        pre_amp = np.mean(env_t[:, win_pre_idx[0]:win_pre_idx[1]], axis=-1)
        bin_edges = np.append(np.percentile(pre_amp, np.arange(0, 100, 100 // n_bins)), np.max(pre_amp))
        for i in range(len(bin_edges) - 1):
            idx = np.multiply(pre_amp > bin_edges[i], pre_amp < bin_edges[i + 1])
            env_binned[i_subj, i] = np.mean(env_t[idx], axis=0)
    return env_binned


def plot_trial_sort(time, env_trial_binned, folder_name):
    plt.plot(time, np.mean(env_trial_binned, axis=0).T)
    plt.xlim([200, 1000])
    plt.xlabel('Time, ms')
    plt.ylabel('Amplitude, a.u.')
    plt.title('Alpha amplitude envelope')
    plt.savefig(os.path.join(dir_figures, f'{folder_name}_trial_sort.png'))
    plt.close()


def compute_trial_correlation(env, time, n_subjects, win_pre=(200, 400), win_post=(600, 800)):
    """Correlate pre- vs post-stimulus amplitude across trials, per subject."""
    win_pre_idx = time_to_samples(list(win_pre), times=time)
    win_post_idx = time_to_samples(list(win_post), times=time)
    corr_tr = np.zeros((n_subjects,))
    for i_subj in range(n_subjects):
        env_t = env[i_subj]
        pre_amp = np.mean(env_t[:, win_pre_idx[0]:win_pre_idx[1]], axis=-1)
        post_amp = np.mean(env_t[:, win_post_idx[0]:win_post_idx[1]], axis=-1)
        corr_tr[i_subj] = pearsonr(pre_amp, post_amp)[0]
    print('Mean pre/post trial correlation:', np.mean(corr_tr))
    return corr_tr


def bin_by_subject_amplitude(env, time, win_pre=(200, 400), n_bins=5):
    """Bin subjects by their average pre-stimulus amplitude."""
    win_pre_idx = time_to_samples(list(win_pre), times=time)
    env_avg = np.mean(env, axis=1)
    pre_amp = np.mean(env_avg[:, win_pre_idx[0]:win_pre_idx[1]], axis=-1)
    bin_edges = np.append(np.percentile(pre_amp, np.arange(0, 100, 100 // n_bins)), np.max(pre_amp))
    env_binned = np.zeros((n_bins, env.shape[-1]))
    for i in range(len(bin_edges) - 1):
        idx = np.multiply(pre_amp > bin_edges[i], pre_amp < bin_edges[i + 1])
        env_binned[i] = np.mean(env_avg[idx], axis=0)
    return env_binned


def plot_subject_sort(time, env_subject_binned, folder_name):
    plt.plot(time, env_subject_binned.T)
    plt.xlim([200, 1000])
    plt.xlabel('Time, ms')
    plt.ylabel('Amplitude, a.u.')
    plt.title('Alpha amplitude envelope')
    plt.savefig(os.path.join(dir_figures, f'{folder_name}_subject_sort.png'))
    plt.close()


def compute_subject_correlation(env, time, win_pre=(200, 400), win_post=(600, 800)):
    """Correlate pre- vs post-stimulus amplitude across subjects (grand average)."""
    win_pre_idx = time_to_samples(list(win_pre), times=time)
    win_post_idx = time_to_samples(list(win_post), times=time)
    env_t = np.mean(env, axis=1)
    pre_amp = np.mean(env_t[:, win_pre_idx[0]:win_pre_idx[1]], axis=-1)
    post_amp = np.mean(env_t[:, win_post_idx[0]:win_post_idx[1]], axis=-1)
    corr_subj = pearsonr(pre_amp, post_amp)[0]
    print('Subject-level pre/post correlation:', corr_subj)
    return corr_subj


def compute_erd_and_latency(env, time, n_subjects, win_pre=(250, 350),
                             peak_window=(480, 800), default_peak=650.):
    """Per-subject event-related desynchronization and its latency."""
    win_pre_idx = time_to_samples(list(win_pre), times=time)
    env_t = np.mean(env, axis=1)

    pks = [pk_latencies_amplitudes(env_t[i_subj], list(peak_window), time, direction='neg')[0][1]
           for i_subj in range(n_subjects)]
    pks = [default_peak if pk == 0.0 else pk for pk in pks]

    win_post_idx = [time_to_samples([pks[i_subj] - 25, pks[i_subj] + 25], times=time)
                     for i_subj in range(n_subjects)]

    pre_amp = np.mean(env_t[:, win_pre_idx[0]:win_pre_idx[1]], axis=-1)
    post_amp = np.array([
        np.mean(env_t[i_subj, win_post_idx[i_subj][0]:win_post_idx[i_subj][1]])
        for i_subj in range(n_subjects)
    ])
    erd = post_amp / pre_amp - 1
    return erd, pks


def plot_corr_erd_lat(erd, pks, weights_subj, folder_name):
    plt.rcParams.update({
        "font.size": 14,
        "axes.titlesize": 20,
        "axes.labelsize": 16,
        "figure.facecolor": "white"
    })

    colors = plt.cm.viridis(np.linspace(0.15, 0.65, 2))

    # Calculate correlations
    r_erd, p_erd = pearsonr(erd, weights_subj)
    r_lat, p_lat = pearsonr(pks, weights_subj)

    # Function to assign significance stars
    def significance_stars(p):
        if p < 0.001:
            return "***"
        elif p < 0.01:
            return "**"
        elif p < 0.05:
            return "*"
        else:
            return ""

    # Format legend labels
    label_erd = f"r = {r_erd:.3f}{significance_stars(p_erd)}"
    label_lat = f"r = {r_lat:.3f}{significance_stars(p_lat)}"

    fig, ax = plt.subplots(1, 2, sharex=True, figsize=(12, 5))

    ax[0].scatter(weights_subj,erd, s=120, c=[colors[1]], label=label_erd)
    ax[0].set_xlabel('weights')
    ax[0].set_ylabel('ERD')
    ax[0].legend(frameon=False)

    ax[1].scatter(weights_subj,pks, s=120, c=[colors[0]], label=label_lat)
    ax[1].set_xlabel('weights')
    ax[1].set_ylabel('latency')
    ax[1].legend(frameon=False)
    plt.locator_params(nbins=4, axis="both")

    plt.savefig(os.path.join(dir_figures, f'{folder_name}_corr_erd_lat.png'))
    plt.savefig(os.path.join(dir_figures, f'{folder_name}_corr_erd_lat.svg'))
    plt.close()


def plot_exemplar(time, env, folder_name):
    plt.rcParams.update({"font.size": 14, "axes.titlesize": 20,
                         "axes.labelsize": 16, "figure.facecolor": "white"})
    colors = plt.cm.viridis(np.linspace(0.15, 0.65, 2))
    fig, ax = plt.subplots(figsize=(8, 6))
    plot_with_sem(time, env, ax, color=colors[0], sem_color=None, alpha=0.3, label=None,
            xlabel="Time, ms", ylabel="Alpha amplitude envelope, a.u.", xlim=[200, 1000],
            ylim=None,  show_sem=True, legend=False)
    plt.locator_params(nbins=4)
    # plt.axvline(x=550.)
    # plt.axvline(x=700.-550)
    # plt.title('Alpha amplitude envelope')
    plt.savefig(os.path.join(dir_figures, f'{folder_name}exemplar.png'))
    plt.savefig(os.path.join(dir_figures, f'{folder_name}exemplar.svg'))
    plt.close()

# --------------------------------------------------------------------------
# pipeline
# --------------------------------------------------------------------------

def run_analysis(data_folder, n_subjects=40, n_trials=50, weights_subj=None, label=None):
    """Run the full load -> envelope -> plots pipeline for one experiment folder.

    data_folder is relative to hnn_dir. `label` controls the saved plot filenames;
    defaults to the folder's own name.
    """

    label = label or os.path.basename(os.path.normpath(data_folder))

    data = load_data(data_folder, n_subjects)
    fs = 4000
    env = compute_envelope(
        data, n_epoch=n_subjects, n_ch=n_trials, fs=fs,
        alpha_peaks=np.ones((n_trials,)) * 10.)
    time = np.load('hnn_time.npy')

    # plot_all_envelopes(time, env, n_subjects, label)
    # plot_random_pick(time, data, n_subjects, n_trials, label)

    # env_trial_binned = bin_by_pretrial_amplitude(env, time, n_subjects)
    # plot_trial_sort(time, env_trial_binned, label)
    # compute_trial_correlation(env, time, n_subjects)

    # env_subject_binned = bin_by_subject_amplitude(env, time)
    # plot_subject_sort(time, env_subject_binned, label)
    compute_subject_correlation(env, time)

    if weights_subj is not None:
        erd, pks = compute_erd_and_latency(env, time, n_subjects)
        plot_corr_erd_lat(erd, pks, weights_subj, label)


TUNABLE_PARAMS_INH_EXC = [
    'burst_std_prox1', 'burst_std_dist1', 'burst_std_prox3', 'burst_std_prox4',
    'weights_ampa_p', 'syn_delays_p', 'weights_ampa_p_ex', 'weights_ampa_p_inh',
    'weights_ampa_d', 'syn_delays_d',
    'conn_L5basket_L5pyramidal', 'conn_L2basket_L5pyramidal',
]
TUNABLE_PARAMS_EXC = [
    'burst_std_prox1', 'burst_std_dist1','burst_std_prox4',
    'weights_ampa_p_ex',
    'weights_ampa_p', 'syn_delays_p', 'weights_ampa_d', 'syn_delays_d',
    'conn_L5basket_L5pyramidal', 'conn_L2basket_L5pyramidal',
]

TUNABLE_PARAMS_INH = [
    'burst_std_prox1', 'burst_std_dist1', 'burst_std_prox3',
    'weights_ampa_p', 'syn_delays_p', 'weights_ampa_p_ex', 'weights_ampa_p_inh',
    'weights_ampa_d', 'syn_delays_d',
    'conn_L5basket_L5pyramidal', 'conn_L2basket_L5pyramidal',
]

def compute_swept_values(param_name, n_subjects, fraction_range=(-0.5, 0.5)):
    if param_name == 'weights_ampa_p_ex':
        return np.linspace(5, 50, n_subjects) * 1e-6
    return np.linspace(fraction_range[0], fraction_range[1], n_subjects)


def run_sensitivity_analysis(tunable_params=TUNABLE_PARAMS_EXC,
                              output_root=hnn_dir+'sensitivity_exc/',
                              n_subjects=40, n_trials=50, label_tag='hnn_'):
    all_data = []
    for param_name in tunable_params:
        folder_path = os.path.join(output_root, param_name)
        weights_subj = compute_swept_values(param_name, n_subjects)
        run_analysis(folder_path, n_subjects=n_subjects, n_trials=n_trials,
                     weights_subj=weights_subj, label=label_tag+param_name)
        data = load_data(folder_path, n_subjects)
        fs = 4000
        env = compute_envelope(
            data, n_epoch=n_subjects, n_ch=n_trials, fs=fs,
            alpha_peaks=np.ones((n_trials,)) * 10.)
        all_data.append(env)
    time = np.load('hnn_time.npy')
    plot_exemplar(time, np.array(all_data).mean((0,2)), label_tag)


if __name__ == '__main__':
    run_sensitivity_analysis(tunable_params=TUNABLE_PARAMS_INH,
                             output_root=hnn_dir+'sensitivity_inh/',
                             n_subjects=40, n_trials=50, label_tag='hnn_inh_')
    run_sensitivity_analysis(tunable_params=TUNABLE_PARAMS_INH_EXC,
                             output_root=hnn_dir+'sensitivity_inh+exc/',
                             n_subjects=40, n_trials=50, label_tag='hnn_inh+exc_')
    run_sensitivity_analysis(tunable_params=TUNABLE_PARAMS_EXC,
                             output_root=hnn_dir+'sensitivity_exc/',
                             n_subjects=40, n_trials=50, label_tag='hnn_exc_')