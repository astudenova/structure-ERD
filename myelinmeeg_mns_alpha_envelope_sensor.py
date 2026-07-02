"""
Compute median-nerve stimulation alpha-band envelopes using subject-specific
alpha peak frequencies .

This script performs the following processing steps for each participant:

1. Load and concatenate mns-task MEG epochs from all runs.
2. Retrieve previously estimated sensor-level alpha peak frequencies.
3. Select the alpha peak from a predefined target sensor or nearby
   sensors if the target sensor lacks a detectable peak.
4. Compute alpha-band amplitude envelopes using the subject-specific
   alpha frequency.
5. Save envelopes for subsequent analyses.

Additionally, the script stores:
    - Number of valid trials per participant.
    - Selected alpha peak frequency per participant.

Inputs
------
- Preprocessed MNE Epochs files.
- Sensor alpha peak estimates (alpha_peaks.npy).
- Sensor selection file
  (variables/myelinmeeg_mns_max_sen.json).

Outputs
-------
Per participant:
    <subj>_env.npy
        Alpha-band envelope epochs aligned to stimulus onset.

Group-level:
    variables/myelinmeeg_mns_trial_count.json
    variables/myelinmeeg_mns_alpha_peaks.json

"""
import os
import mne
import numpy as np
import pandas as pd
from tools_general import load_json, save_json
from tools_signal import compute_envelope

DIRS = load_json('dirs_files.json',os.getcwd())
base_dir = DIRS["myelinmeeg_base_dir"]
dir_preproc = os.path.join(DIRS["myelinmeeg_base_dir_meg"],'preproc')
ids = pd.read_csv(os.path.join(base_dir, 'participants.tsv'), sep='\t')['participant_id'].to_numpy()
dir_save = os.path.join(DIRS["myelinmeeg_base_dir_meg"],'derivatives','alphaENV_mns')
max_sen = load_json('variables/myelinmeeg_mov_max_sen.json',os.getcwd())

trial_count = {}
alpha_peaks_all = {}
tfr_all = []
for i_subj, subj in enumerate(ids):

    epochs_list = [mne.read_epochs(os.path.join(dir_preproc, subj, 'ses-1', 'meg', subj + '_ses-1_task-mns_run-' + str(
        run) + '_epo.fif')) for run in ['1', '2', '3']]

    epochs = mne.concatenate_epochs(epochs_list, on_mismatch='ignore')

    epochs.resample(250)
    epochs.info.save('myelinmeeg_mns_info.fif')
    np.save('myelinmeeg_mns_times.npy',epochs.times)
    fs = epochs.info['sfreq']

    print(subj)
    alpha_peaks = np.load(os.path.join(dir_save,subj,'ses-1','meg', 'alpha_peaks.npy'))
    max_sen_idx = [np.where(np.array(epochs.info['ch_names']) == sen)[0][0] for sen in max_sen]
    if ~np.isnan(alpha_peaks[max_sen_idx][0]):
        print('Target sensor has alpha peak')
        alpha_peak = alpha_peaks[max_sen_idx][0]
    else:
        print('Target sensor doesnt have alpha peak')
        # find neighbour sensors
        if max_sen[0][-1] == '1':
            nei_sen = [max_sen[0][:-1]+'2',max_sen[0][:-1]+'3']
        elif max_sen[0][-1] == '2':
            nei_sen = [max_sen[0][:-1] + '1', max_sen[0][:-1] + '3']
        else:
            nei_sen = [max_sen[0][:-1]+'1',max_sen[0][:-1]+'2']
        nei_sen_idx = [np.where(np.array(epochs.info['ch_names']) == sen)[0][0] for sen in nei_sen]
        if ~np.isnan(np.nanmean(alpha_peaks[nei_sen_idx])):
            print('Neighbour sensors have alpha peak')
            alpha_peak = np.nanmean(alpha_peaks[nei_sen_idx])
        else:
            print('Neighbour sensors dont have alpha peak, taking the average')
            alpha_peak = np.nanmean(alpha_peaks)
    alpha_peak = 10 if np.isnan(alpha_peak) else alpha_peak
    alpha_peaks_all.update({subj:alpha_peak})

    trial_count.update({subj: epochs._data.shape[0]})

    # compute alpha envelope
    epochs_data = epochs._data
    env_epoched = compute_envelope(epochs_data,
                                n_epoch=epochs.events.shape[0], n_ch=len(epochs.ch_names), fs=fs,
                                alpha_peaks=np.tile(alpha_peak, (len(epochs.ch_names), 1)), subtract=True)

    np.save(os.path.join(dir_save,subj,'ses-1','meg', subj + '_env.npy'),env_epoched)

    print('================ ' + str(i_subj) + ' ' + subj + ' is finished ===================')
save_json('variables/myelinmeeg_mns_trial_count.json', os.getcwd(), trial_count)
save_json('variables/myelinmeeg_mns_alpha_peaks.json', os.getcwd(),alpha_peaks_all)
