"""
Compute alpha-band amplitude envelopes for auditory MEG epochs.

Processing steps
----------------
For each participant:

1. Load all auditory task epochs across runs.
2. Load previously estimated sensor-wise alpha peak frequencies.
3. Select an alpha peak frequency using:
    - the target sensor peak if available,
    - neighboring sensors if the target is invalid,
    - or the global sensor average otherwise.
4. Compute alpha-band envelopes using the selected peak frequency.
5. Save epoched envelopes as NumPy arrays.
6. Store participant trial counts and selected alpha peaks.

Input
-----
Required configuration files:
    - dirs_files.json
    - delay_ids.json
    - variables/delay_aud_max_sen.json

Required data:
    derivatives/meg_preproc/<subj>/meg/*_epo.fif
    derivatives/alphaENV_aud/<subj>/ses-1/meg/alpha_peaks.npy

Outputs
-------
Per participant:
    derivatives/alphaENV_aud/<subj>/ses-1/meg/<subj>_env.npy

Group-level:
    variables/delay_aud_trial_count.json
    variables/delay_aud_alpha_peaks.json
    delay_aud_info.fif
    delay_aud_times.npy

Notes
-----
- If no valid alpha peak is found, a default frequency of 10 Hz is used.
"""

import os
import mne
import numpy as np
from tools_general import save_json, load_json
from tools_signal import compute_envelope


DIRS = load_json('dirs_files.json', os.getcwd())
dir_preproc = os.path.join(DIRS['delay_base_dir_derivatives'], 'meg_preproc')
base_dir = DIRS['delay_base_dir']
ids = load_json('delay_ids.json',os.getcwd())
dir_save = os.path.join(base_dir,'derivatives','alphaENV_aud')
max_sen = load_json('variables/delay_aud_max_sen.json',os.getcwd())

trial_count = {}
alpha_peaks_all = {}
for i_subj, subj in enumerate(ids):
    print(subj)
    epochs_list = [mne.read_epochs(os.path.join(dir_preproc, subj, 'meg', subj + '_task-aud_run-' + str(
        run) + '_epo.fif')) for run in ['1', '2', '3', '4']]

    epochs = mne.concatenate_epochs(epochs_list, on_mismatch='ignore')
    epochs.info.save('delay_aud_info.fif')
    np.save('delay_aud_times.npy',epochs.times)
    picks = mne.pick_types(epochs.info, meg=True)
    fs = epochs.info['sfreq']

    print(subj)
    alpha_peaks = np.load(os.path.join(dir_save, subj, 'ses-1', 'meg', 'alpha_peaks.npy'))
    max_sen_idx = [np.where(np.array(epochs.info['ch_names']) == sen)[0][0] for sen in max_sen]
    if ~np.isnan(alpha_peaks[max_sen_idx][0]):
        print('Target sensor has alpha peak')
        alpha_peak = alpha_peaks[max_sen_idx][0]
    else:
        print('Target sensor doesnt have alpha peak')
        # find neighbour sensors
        if max_sen[0][-1] == '1':
            nei_sen = [max_sen[0][:-1] + '2', max_sen[0][:-1] + '3']
        elif max_sen[0][-1] == '2':
            nei_sen = [max_sen[0][:-1] + '1', max_sen[0][:-1] + '3']
        else:
            nei_sen = [max_sen[0][:-1] + '1', max_sen[0][:-1] + '2']
        nei_sen_idx = [np.where(np.array(epochs.info['ch_names']) == sen)[0][0] for sen in nei_sen]
        if ~np.isnan(np.nanmean(alpha_peaks[nei_sen_idx])):
            print('Neighbour sensors have alpha peak')
            alpha_peak = np.nanmean(alpha_peaks[nei_sen_idx])
        else:
            print('Neighbour sensors dont have alpha peak, taking the average')
            alpha_peak = np.nanmean(alpha_peaks)
    alpha_peak = 10 if np.isnan(alpha_peak) else alpha_peak
    alpha_peaks_all.update({subj: alpha_peak})

    trial_count.update({subj: epochs._data.shape[0]})

    # compute alpha envelope
    epochs_data = epochs._data
    env_epoched = compute_envelope(epochs_data,
                                n_epoch=epochs.events.shape[0], n_ch=len(epochs.ch_names), fs=fs,
                                alpha_peaks=np.tile(alpha_peak, (len(epochs.ch_names), 1)), subtract=True)


    np.save(os.path.join(dir_save, subj, 'ses-1', 'meg', subj + '_env.npy'), env_epoched)

    print('================ ' + str(i_subj) + ' ' + subj + ' is finished ===================')
save_json('variables/delay_aud_trial_count.json', os.getcwd(), trial_count)
save_json('variables/delay_aud_alpha_peaks.json', os.getcwd(), alpha_peaks_all)
