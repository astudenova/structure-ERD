"""
MEG preprocessing pipeline for delay-task recordings using MNE-Python.

Processing steps
----------------
1. Raw data inspection
    - Visual inspection of power spectral density (PSD)
    - Manual channel quality assessment

2. Head movement estimation
    - Continuous head position indicator (cHPI) extraction
    - Head position smoothing
    - Head movement visualization

3. Maxwell filtering and bad channel detection
    - Automatic noisy/flat channel detection
    - Manual bad channel integration
    - Temporal Signal Space Separation (tSSS)
    - Head position correction and movement compensation

4. Artifact annotation
    - Muscle artifact detection using z-score thresholding
    - Automatic annotation of contaminated segments

5. Filtering
    - Filtering of cleaned recordings

6. Event extraction
    - Detection and storage of auditory and visual trigger events

7. Independent Component Analysis (ICA)
    - ICA fitting on filtered MEG data
    - Visualization of component properties
    - Manual component rejection support

8. ICA application
    - Removal of ECG/EOG-related components
    - Export of cleaned recordings

9. Epoching
    - Creation of stimulus-locked epochs
    - Optional automated rejection thresholding
    - Epoch quality visualization

Notes
-----
- Empty-room recordings are processed separately where required.
- ICA rejection components and manually rejected channels are loaded
  from JSON configuration files.
- The preprocessing pipeline assumes Elekta/Neuromag MEG recordings.
"""

import json
import os.path as op
import os
import sys
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

import mne
from mne.preprocessing import find_bad_channels_maxwell, annotate_muscle_zscore, ICA, read_ica, \
    compute_average_dev_head_t
mne.viz.set_browser_backend('matplotlib')
from tools_external import _get_global_reject_epochs
from tools_general import save_json, load_json

DIRS = load_json('dirs_files.json', os.getcwd())
data_dir = DIRS['delay_raw_dir']
max_filter_dir = DIRS['delay_max_filter_dir']
preproc_dir = os.path.join(DIRS['delay_base_dir_derivatives'],'meg_preproc')
id_table = pd.read_csv(os.path.join(DIRS['delay_base_dir'],'id_table.tsv'),sep='\t')
blocks = ['1', '2', '5', '6',  'b', 'd']
block_to_task = {'1': ['aud-vis', '1'],
                 '2': ['aud-vis', '2'],
                 '3': ['speech', '1'],
                 '4': ['speech', '2'],
                 '5': ['aud-vis', '3'],
                 '6': ['aud-vis', '4'],
                 'b': ['emptyroom', '1'],
                 'd': ['emptyroom', '2']}
tasks = ['aud-vis']
runs = {'aud-vis': 4, 'emptyroom': 2}


def inspect_raw(subj):
    # Set path to preprocessing derivatives and create the related folders
    prep_deriv_root = op.join(preproc_dir, subj, "meg")
    if not op.exists(prep_deriv_root):
        os.makedirs(prep_deriv_root)
    prep_figure_root = op.join(prep_deriv_root, "figures")
    if not op.exists(prep_figure_root):
        os.makedirs(prep_figure_root)

    print("Processing subject: %s" % subj)
    print("Compare channels with database!")

    iid = id_table.loc[id_table['BIDS_id'] == int(subj[4:]), 'meg_id'].values[0]

    # Loop over runs
    data_path = os.path.join(data_dir, iid)

    for block in blocks:
        fname = iid + block + '.fif'
        task, run = block_to_task[block]

        # Read raw data
        raw = mne.io.read_raw_fif(os.path.join(data_path, fname))

        # Show original and filtered power
        fig1 = raw.compute_psd(picks=['meg'], fmin=0, fmax=500).plot()
        fname_fig1 = op.join(prep_figure_root, f'00_task-{task}_run-{run}_plot_psd_raw.png')
        fig1.savefig(fname_fig1)
        plt.show(block=True)


def head_movements(subj):
    # Set path to preprocessing derivatives and create the related folders
    prep_deriv_root = op.join(preproc_dir, subj, "meg")
    prep_figure_root = op.join(prep_deriv_root, "figures")

    print("Processing subject: %s" % subj)

    # Loop over runs
    iid = id_table.loc[id_table['BIDS_id'] == int(subj[4:]), 'meg_id'].values[0]
    data_path = os.path.join(data_dir, iid)

    for block in blocks[:4]:  # no empty room
        fname = iid + block + '.fif'
        task, run = block_to_task[block]

        # Read raw data
        raw = mne.io.read_raw_fif(os.path.join(data_path, fname))

        chpi_amplitudes = mne.chpi.compute_chpi_amplitudes(raw)
        chpi_locs = mne.chpi.compute_chpi_locs(raw.info, chpi_amplitudes)
        head_pos = mne.chpi.compute_head_pos(raw.info, chpi_locs, verbose=True)

        # smooth for further correction
        head_pos_smoothed = np.copy(head_pos)
        window_size = 50
        half_window = window_size // 2  # Half window size for centering
        for col in range(1, 9):  # Smooth only head position/rotation columns
            padded = np.pad(head_pos[:, col], pad_width=(half_window,), mode='reflect')  # Mirror padding
            convolved = np.convolve(padded, np.ones(window_size) / window_size, mode='valid')  # Centered smoothing
            # Ensure output length matches input
            head_pos_smoothed[:, col] = convolved[:len(head_pos)]  # Trim excess values

        original_head_dev_t = mne.transforms.invert_transform(raw.info["dev_head_t"])
        average_head_dev_t = mne.transforms.invert_transform(
            compute_average_dev_head_t(raw, head_pos)
        )
        fig = mne.viz.plot_head_positions(head_pos)
        for ax, val, val_ori in zip(
                fig.axes[::2],
                average_head_dev_t["trans"][:3, 3],
                original_head_dev_t["trans"][:3, 3],
        ):
            ax.axhline(1000 * val, color="r")
            ax.axhline(1000 * val_ori, color="g")
        fname_fig = op.join(prep_figure_root, f'00_task-{task}_run-{run}_head_movements.png')
        fig.savefig(fname_fig)

        # save head position
        np.save(os.path.join(prep_deriv_root, f'{subj}_task-{task}_run-{run}_head_pos.npy'), head_pos)
        np.save(os.path.join(prep_deriv_root, f'{subj}_task-{task}_run-{run}_head_pos_smoothed.npy'),
                head_pos_smoothed)


def run_maxwell_filter(subj):
    # Set path to preprocessing derivatives and create the related folders
    prep_deriv_root = op.join(preproc_dir, subj, "meg")
    prep_figure_root = op.join(prep_deriv_root, "figures")

    print("Processing subject: %s" % subj)

    # Loop over runs
    iid = id_table.loc[id_table['BIDS_id'] == int(subj[4:]), 'meg_id'].values[0]
    data_path = os.path.join(data_dir, iid)

    # read manual channel rejection
    with open(op.join(prep_deriv_root, 'P00_rej_ch.json'), 'r') as openfile:
        rej_ch_json = json.load(openfile)

    for block in blocks:
        fname = iid + block + '.fif'
        task, run = block_to_task[block]

        if subj=='sub-29' and block=='b': # no emptyroom for this subject
            continue
        rej_ch_block = rej_ch_json[block]

        # Read raw data
        raw = mne.io.read_raw_fif(os.path.join(data_path, fname))

        if task == 'emptyroom':
            raw_real = mne.io.read_raw_fif(os.path.join(data_path, iid + '1' + '.fif'))
            raw = mne.preprocessing.maxwell_filter_prepare_emptyroom(raw, raw=raw_real, bads='keep')

        # load head position
        head_pos = np.load(
            os.path.join(prep_deriv_root,
                         f'{subj}_task-{task}_run-{run}_head_pos_smoothed.npy')) if block not in ['b',
                                                                                                        'd'] else None

        # Find initial head position
        if block == '1':
            destination = raw.info['dev_head_t']

        # Set coordinate frame
        destination = destination if block not in ['b', 'd'] else None
        coord_frame = 'head' if block not in ['b', 'd'] else 'meg'

        # Detect bad channels
        raw.info['bads'] = []
        raw.load_data()

        raw_check = raw.copy()
        if block not in ['b', 'd']:
            raw_check = mne.chpi.filter_chpi(raw_check, include_line=True, t_step=0.01, verbose=True)
        auto_noisy_chs, auto_flat_chs, auto_scores = find_bad_channels_maxwell(
            raw_check,
            cross_talk=os.path.join(max_filter_dir, 'maxfilter', 'ct_sparse_leipzig_061201.fif'),
            calibration=os.path.join(max_filter_dir, 'maxfilter', 'sss_cal_3029-Leipzig_140903.dat'),
            return_scores=True,
            coord_frame=coord_frame,
            verbose=True)
        raw.info['bads'].extend(auto_noisy_chs + auto_flat_chs + rej_ch_block)
        print(raw.info['bads'])

        # Visualize the scoring used to classify channels as noisy or flat
        ch_type = 'grad'
        fig = viz_badch_scores(auto_scores, ch_type)
        fname_fig = op.join(prep_figure_root, f'01_task-{task}_run-{run}_badchannels_{ch_type}score.png')
        fig.savefig(fname_fig)
        plt.close(fig)
        ch_type = 'mag'
        fig = viz_badch_scores(auto_scores, ch_type)
        fname_fig = op.join(prep_figure_root, f'01_task-{task}_run-{run}_badchannels_{ch_type}score.png')
        fig.savefig(fname_fig)
        plt.close(fig)

        # Fix Elekta magnetometer coil types
        raw.fix_mag_coil_types()

        # Perform tSSS/SSS and Maxwell filtering
        raw_sss = mne.preprocessing.maxwell_filter(
            raw,
            cross_talk=os.path.join(max_filter_dir, 'maxfilter', 'ct_sparse_leipzig_061201.fif'),
            calibration=os.path.join(max_filter_dir, 'maxfilter', 'sss_cal_3029-Leipzig_140903.dat'),
            origin='auto',
            destination=destination,  # align head location to first run
            coord_frame=coord_frame,
            head_pos=head_pos,
            st_duration=31,
            verbose=True)
        if block not in ['b', 'd']:
            raw_sss = mne.chpi.filter_chpi(raw_sss, include_line=True, t_step=0.01, verbose=True)

        # Show original and filtered power
        fig1 = raw.compute_psd(picks=['meg'], fmin=1, fmax=100).plot()
        fname_fig1 = op.join(prep_figure_root, f'01_task-{task}_run-{run}_plot_psd_raw100.png')
        fig1.savefig(fname_fig1)
        plt.close(fig1)
        fig2 = raw_sss.compute_psd(picks=['meg'], fmin=1, fmax=100).plot()
        fname_fig2 = op.join(prep_figure_root, f'01_task-{task}_run-{run}_plot_psd_raw100sss.png')
        fig2.savefig(fname_fig2)
        plt.close(fig2)

        raw_sss.save(os.path.join(prep_deriv_root, f'{subj}_task-{task}_run-{run}_sss_raw.fif'), overwrite=True)


def viz_badch_scores(auto_scores, ch_type):
    fig, ax = plt.subplots(1, 4, figsize=(12, 8))
    fig.suptitle(f'Automated noisy/flat channel detection: {ch_type}',
                 fontsize=16, fontweight='bold')

    #### Noisy channels ####
    ch_subset = auto_scores['ch_types'] == ch_type
    ch_names = auto_scores['ch_names'][ch_subset]
    scores = auto_scores['scores_noisy'][ch_subset]
    limits = auto_scores['limits_noisy'][ch_subset]
    bins = auto_scores['bins']  # the windows that were evaluated

    # Label each segment by its start and stop time (3 digits / 1 ms precision)
    bin_labels = [f'{start:3.3f} - {stop:3.3f}'
                  for start, stop in bins]

    # Store  data in DataFrame
    data_to_plot = pd.DataFrame(data=scores,
                                columns=pd.Index(bin_labels, name='Time (s)'),
                                index=pd.Index(ch_names, name='Channel'))

    # First, plot the raw scores
    sns.heatmap(data=data_to_plot,
                cmap='Reds',
                cbar=False,
                # cbar_kws=dict(label='Score'),
                ax=ax[0])
    [ax[0].axvline(x, ls='dashed', lw=0.25, dashes=(25, 15), color='gray')
     for x in range(1, len(bins))]
    ax[0].set_title('Noisy: All Scores', fontweight='bold')

    # Second, highlight segments that exceeded the 'noisy' limit
    sns.heatmap(data=data_to_plot,
                vmin=np.nanmin(limits),
                cmap='Reds',
                cbar=True,
                # cbar_kws=dict(label='Score'),
                ax=ax[1])
    [ax[1].axvline(x, ls='dashed', lw=0.25, dashes=(25, 15), color='gray')
     for x in range(1, len(bins))]
    ax[1].set_title('Noisy: Scores > Limit', fontweight='bold')

    #### Flat channels ####
    ch_subset = auto_scores['ch_types'] == ch_type
    ch_names = auto_scores['ch_names'][ch_subset]
    scores = auto_scores['scores_flat'][ch_subset]
    limits = auto_scores['limits_flat'][ch_subset]
    bins = auto_scores['bins']  # the windows that were evaluated

    # Label each segment by its start and stop time (3 digits / 1 ms precision)
    bin_labels = [f'{start:3.3f} - {stop:3.3f}'
                  for start, stop in bins]

    # Store  data in DataFrame
    data_to_plot = pd.DataFrame(data=scores,
                                columns=pd.Index(bin_labels, name='Time (s)'),
                                index=pd.Index(ch_names, name='Channel'))

    # First, plot the raw scores
    sns.heatmap(data=data_to_plot,
                cmap='Reds',
                cbar=False,
                # cbar_kws=dict(label='Score'),
                ax=ax[2])
    [ax[2].axvline(x, ls='dashed', lw=0.25, dashes=(25, 15), color='gray')
     for x in range(1, len(bins))]
    ax[2].set_title('Flat: All Scores', fontweight='bold')

    # Second, highlight segments that exceeded the 'noisy' limit
    sns.heatmap(data=data_to_plot,
                vmax=np.nanmax(limits),
                cmap='Reds',
                cbar=True,
                # cbar_kws=dict(label='Score'),
                ax=ax[3])
    [ax[3].axvline(x, ls='dashed', lw=0.25, dashes=(25, 15), color='gray')
     for x in range(1, len(bins))]
    ax[3].set_title('Flat: Scores > Limit', fontweight='bold')

    # Fit figure title to not overlap with the subplots
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    return fig


def artifact_annotation(subj, threshold_muscle=7):
    prep_deriv_root = op.join(preproc_dir, subj, "meg")
    prep_figure_root = op.join(prep_deriv_root, "figures")

    print("Processing subject: %s" % subj)

    for task in tasks:
        for run in range(runs[task]):
            # Read raw data
            raw = mne.io.read_raw_fif(
                os.path.join(prep_deriv_root, f'{subj}_task-{task}_run-{run + 1}_sss_raw.fif')).load_data()
            # Notch filter
            raw_muscle = raw.copy().notch_filter([50, 100, 150, 200])

            # Choose one channel type, select magnetometers as they are more sensitive to muscle activity.
            annot_muscle, scores_muscle = annotate_muscle_zscore(
                raw_muscle,
                ch_type="mag",
                threshold=threshold_muscle,
                min_length_good=0.3,
                filter_freq=[110, 140])

            # Plot muscle z-scores across recording
            fig1, ax = plt.subplots()
            ax.plot(raw.times, scores_muscle)
            ax.axhline(y=threshold_muscle, color='r')
            ax.set(xlabel='time, (s)', ylabel='zscore', title='Muscle activity (threshold = %s)' % threshold_muscle)
            fname_fig1 = op.join(prep_figure_root, f'02_task-{task}_run-{run}__artifact_muscle.png')
            fig1.savefig(fname_fig1)
            plt.close()

            annot_artifact = mne.Annotations(onset=annot_muscle.onset + raw._first_time,
                                             duration=annot_muscle.duration,
                                             description=annot_muscle.description,
                                             orig_time=raw.info['meas_date'])

            # Add artifact annotations in raw
            raw.set_annotations(raw.annotations + annot_artifact)

            raw.save(os.path.join(prep_deriv_root, f'{subj}_task-{task}_run-{run + 1}_sss_anot_raw.fif'),
                     overwrite=True)

            # View raw with annotations
            channel_picks = mne.pick_types(raw.info,
                                           meg='mag', eog=True)
            fig2 = raw.plot(duration=50,
                            start=100,
                            order=channel_picks)
            fname_fig2 = op.join(prep_figure_root, f'02_task-{task}_run-{run}_artifact_annot.png')
            fig2.savefig(fname_fig2)
            plt.close()

            del raw
            del raw_muscle


def filter_bandpass(subj):
    prep_deriv_root = op.join(preproc_dir, subj, "meg")
    prep_figure_root = op.join(prep_deriv_root, "figures")

    print("Processing subject: %s" % subj)

    for task in tasks:
        for run in range(runs[task]):
            # Read raw data
            raw = mne.io.read_raw_fif(
                os.path.join(prep_deriv_root, f'{subj}_task-{task}_run-{run + 1}_sss_anot_raw.fif')).load_data()
            # Notch filter
            # raw.notch_filter([50, 100, 150, 200])
            raw.filter(l_freq=None, h_freq=100)

            raw.save(os.path.join(prep_deriv_root, f'{subj}_task-{task}_run-{run + 1}_sss_anot_filt_raw.fif'),
                     overwrite=True)

            # View raw
            channel_picks = mne.pick_types(raw.info,
                                           meg='mag', eog=True)
            fig1 = raw.plot(duration=50,
                            start=100,
                            order=channel_picks)
            fname_fig2 = op.join(prep_figure_root, f'03_task-{task}_run-{run + 1}_filtered.png')
            fig1.savefig(fname_fig2)
            plt.close()

            fig2 = raw.compute_psd().plot()
            fname_fig2 = op.join(prep_figure_root, f'03_task-{task}_run-{run + 1}_filtered_psd.png')
            fig2.savefig(fname_fig2)
            plt.close()

    # repeat for empty room
    for run in range(runs['emptyroom']):
        if subj=='sub-29' and run==0: # no emptyroom for this subject
            continue
        # Read raw data
        raw = mne.io.read_raw_fif(
            os.path.join(prep_deriv_root, f'{subj}_task-emptyroom_run-{run + 1}_sss_raw.fif')).load_data()
        # Notch filter
        # raw.notch_filter([50, 100, 150, 200])
        raw.filter(l_freq=None, h_freq=100)

        raw.save(os.path.join(prep_deriv_root, f'{subj}_task-emptyroom_run-{run + 1}_sss_filt_raw.fif'),
                 overwrite=True)


def run_events(subj):

    prep_deriv_root = op.join(preproc_dir, subj, "meg")
    prep_figure_root = op.join(prep_deriv_root, "figures")

    print("Processing subject: %s" % subj)

    # Loop over runs
    iid = id_table.loc[id_table['BIDS_id'] == int(subj[4:]), 'meg_id'].values[0]
    data_path = os.path.join(data_dir, iid)

    for block in blocks[:4]:  # without empty room
        fname = iid + block + '.fif'
        task, run = block_to_task[block]

        # Read raw data
        raw = mne.io.read_raw_fif(os.path.join(data_path, fname))

        # Find response events
        events_all = mne.find_events(raw,
                                     stim_channel='STI101',
                                     consecutive=False
                                     )
        plt.plot(raw.get_data()[312][(raw.get_data()[312] < 100) * (raw.get_data()[312] > 0)])
        fname_fig = op.join(prep_figure_root, f'04_task-{task}_run-{run}_events.png')
        plt.savefig(fname_fig)
        plt.close()

        if 30 in np.unique(events_all[:, 2]):  # it's auditory stimulation
            events = events_all[events_all[:, 2] == 30]
            print(len(events))

            # Show events
            fig = mne.viz.plot_events(events, show=False)
            fname_fig = op.join(prep_figure_root, f'04_task-aud_run-{run}_events.png')
            fig.savefig(fname_fig)
            plt.close(fig)

            mne.write_events(os.path.join(prep_deriv_root, f'{subj}_task-aud_run-{run}_eve.fif'), events,
                             overwrite=True)
        if 60 in np.unique(events_all[:, 2]):  # it's checker
            events = events_all[events_all[:, 2] == 60]
            print(len(events))
            # Show events
            fig = mne.viz.plot_events(events, show=False)
            fname_fig = op.join(prep_figure_root, f'04_task-vis_run-{run}_events.png')
            fig.savefig(fname_fig)
            plt.close(fig)

            mne.write_events(os.path.join(prep_deriv_root, f'{subj}_task-vis_run-{run}_eve.fif'), events,
                             overwrite=True)


def run_ica(subj):
    prep_deriv_root = op.join(preproc_dir, subj, "meg")
    prep_figure_root = op.join(prep_deriv_root, "figures")

    for task in tasks:
        for run in range(runs[task]):
            run += 1
            # Read raw data
            raw = mne.io.read_raw_fif(
                os.path.join(prep_deriv_root, f'{subj}_task-{task}_run-{run}_sss_anot_raw.fif')).load_data()
            raw.info['bads'] = []

            # Band-pass filter raw between 1 and 40 Hz
            raw.filter(1, 40)

            # Downsample raw to 200 Hz
            raw.resample(200)

            # Define ICA settings
            ica = ICA(method='fastica',
                      random_state=1688,
                      n_components=0.99,
                      verbose=True)

            # Run ICA on filtered raw data
            ica.fit(raw,
                    picks='meg',
                    reject_by_annotation=True,
                    verbose=True)

            # Plot timecourse and topography of the ICs
            # before, get the total number of ICs and divide them into n sets of 20
            n_comp_list = range(ica.n_components_)
            plot_comp_list = [n_comp_list[i:i + 20] for i in range(0, len(n_comp_list), 20)]

            for i in range(len(plot_comp_list)):
                # Plot timecourse
                fig = ica.plot_sources(raw,
                                       picks=plot_comp_list[i],
                                       start=100,
                                       show=False,
                                       show_scrollbars=False,
                                       title='ICA_MEG')
                fname_fig = op.join(prep_figure_root, f'05_task-{task}_run-{run}_ica_time{i}.png')
                fig.savefig(fname_fig)
                plt.close(fig)

                # Plot topography
                fig = ica.plot_components(title='ICA_MEG',
                                          picks=plot_comp_list[i],
                                          show=False)
                fname_fig = op.join(prep_figure_root, f'05_task-{task}_run-{run}_ica_topo{i}.png')
                fig.savefig(fname_fig)
                plt.close(fig)

            # Plot properties of individual ICs
            figs = ica.plot_properties(raw, picks=range(ica.n_components_), show=False)
            for idx, fig in enumerate(figs):
                fname_fig = op.join(prep_figure_root, f'05_task-{task}_run-{run}_ica_comp{idx}_properties.png')
                fig.savefig(fname_fig)
                plt.close(fig)

            # Save ICA file
            ica.save(os.path.join(prep_deriv_root, f'{subj}_task-{task}_run-{run}_ica.fif'), overwrite=True)


def apply_ica(subj):
    prep_deriv_root = op.join(preproc_dir, subj, "meg")
    prep_figure_root = op.join(prep_deriv_root, "figures")

    with open(op.join(prep_deriv_root, 'P04_rej_comp.json'), 'r') as openfile:
        rej_comp_json = json.load(openfile)

    for block in blocks[:4]:  # without empty room
        # Read what component to reject from the JSON file
        rej_comp_block = rej_comp_json[block]
        task, run = block_to_task[block]

        meg_ica_eog = rej_comp_block.get('meg_ica_eog')
        meg_ica_ecg = rej_comp_block.get('meg_ica_ecg')

        if meg_ica_eog + meg_ica_ecg != []:
            ica_meg = read_ica(os.path.join(prep_deriv_root, f'{subj}_task-{task}_run-{run}_ica.fif'))
            ica_meg.exclude.extend(meg_ica_eog + meg_ica_ecg)

        raw = mne.io.read_raw_fif(
            os.path.join(prep_deriv_root, f'{subj}_task-{task}_run-{run}_sss_anot_filt_raw.fif')).load_data()

        chs = ['MEG0421', 'MEG1111', 'MEG2121', 'MEG1011']
        chan_idxs = [raw.ch_names.index(ch) for ch in chs]
        fig1 = raw.plot(order=chan_idxs,
                        duration=20,
                        start=100, scalings='auto')
        fname_fig1 = op.join(prep_figure_root, f'06_task-{task}_run-{run}_raw_beforeica.png')
        fig1.savefig(fname_fig1)
        plt.close()

        # Remove component from MEG signal
        if meg_ica_eog + meg_ica_ecg != []:
            ica_meg.apply(raw)

        raw.save(os.path.join(prep_deriv_root, f'{subj}_task-{task}_run-{run}_sss_anot_filt_ica_raw.fif'),
                 overwrite=True)

        # Show cleaned signal
        fig_ica = raw.plot(order=chan_idxs,
                           duration=20,
                           start=100)
        fname_fig_ica = op.join(prep_figure_root, f'06_task-{task}_run-{run}_raw_afterica.png')
        fig_ica.savefig(fname_fig_ica)
        plt.close()


def detect_autoreject(subj):
    prep_deriv_root = op.join(preproc_dir, subj, "meg")

    block_thresholds = {}
    for block in blocks[:4]:  # without empty room
        task, run = block_to_task[block]
        raw = mne.io.read_raw_fif(
            os.path.join(prep_deriv_root, f'{subj}_task-{task}_run-{run}_sss_anot_filt_ica_raw.fif'))

        reject = _get_global_reject_epochs(raw.copy(), decim=5)
        block_thresholds.update({block: reject})

    save_json('P07_rej_th.json', prep_deriv_root, block_thresholds)


def run_epochs(subj, reject=False):
    prep_deriv_root = op.join(preproc_dir, subj, "meg")
    prep_figure_root = op.join(prep_deriv_root, "figures")

    epoch_duration = {'aud': [-1, 1.5],
                      'vis': [-1, 1.5]}
    events_ids = {'aud': 30,
                  'vis': 60}

    block_thresholds = load_json('P07_rej_th.json', prep_deriv_root) if reject else {'1': None, '2': None, '3': None,
                                                                                     '4': None, '5': None, '6': None}

    for block in blocks[:4]:  # without empty room
        task, run = block_to_task[block]
        raw = mne.io.read_raw_fif(
            os.path.join(prep_deriv_root, f'{subj}_task-{task}_run-{run}_sss_anot_filt_ica_raw.fif'))

        # Select sensor types
        picks = mne.pick_types(raw.info,
                               meg=True,
                               eeg=False,
                               stim=True,
                               eog=True,
                               ecg=True,
                               emg=True)

        for event_name, event_id in events_ids.items():
            events = mne.read_events(
                os.path.join(prep_deriv_root, f'{subj}_task-{event_name}_run-{run}_eve.fif'))
            # Epoch raw data
            epochs = mne.Epochs(raw,
                                events,
                                events_ids[event_name],
                                epoch_duration[event_name][0], epoch_duration[event_name][1],
                                baseline=None,
                                proj=True,
                                picks=picks,
                                detrend=None,
                                reject=block_thresholds[block],
                                reject_by_annotation=True,  # reject muscle artifacts
                                preload=True,
                                verbose=True)

            # Plot percentage of rejected epochs per channel
            fig1 = epochs.plot_drop_log()
            fname_fig1 = op.join(prep_figure_root, f'08_task-{event_name}_run-{run}_epoch_drop.png')
            fig1.savefig(fname_fig1)
            plt.close()

            # Plot evoked by epochs
            fig2 = epochs.plot(picks='meg',
                               title='meg',
                               n_epochs=10,
                               show=False)
            fname_fig2 = op.join(prep_figure_root, f'08_task-{event_name}_run-{run}_epoch.png')
            fig2.savefig(fname_fig2)
            plt.close(fig2)

            # Count the number of epochs defined by different events
            save_json(f'P07_make_epochs-count_task-{event_name}_run-{run}_event_{str(events_ids[event_name])}.csv',
                      prep_figure_root, int(np.sum(epochs.events[:, 2] == events_ids[event_name])))

            epochs.save(os.path.join(prep_deriv_root, f'{subj}_task-{event_name}_run-{run}_epo.fif'), overwrite=True)


if __name__ == '__main__':
    # iid = sys.argv[1]
    # subj = 'sub-' + iid[2:-1]
    # inspect_raw(subj)
    # ==========================
    # inspect channels and save rejects to the file
    # ==========================
    # subj = sys.argv[1]
    # print(subj)
    # head_movements(subj)
    # run_maxwell_filter(subj)
    # artifact_annotation(subj)
    # filter_bandpass(subj)
    # run_events(subj)
    # run_ica(subj)
    # ==========================
    # after these inspect ica and store it to the file
    # ==========================
    subj = sys.argv[1]
    apply_ica(subj)
    detect_autoreject(subj)
    run_epochs(subj, reject=False)
