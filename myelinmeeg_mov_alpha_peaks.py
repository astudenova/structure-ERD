"""
Compute subject-specific alpha peak frequencies and identify sensors
with maximal movement-related evoked responses.

1. Alpha peak estimation
   ---------------------
   For each subject, epochs from all runs are concatenated and Welch
   power spectral density estimates are computed for all MEG sensors.
   The dominant alpha-band frequency (8–13 Hz) is identified for each
   sensor and saved to disk.

2. Grand-average ERP analysis
   ---------------------------
   Movement-locked evoked responses are computed for each subject,
   baseline-corrected, and averaged across participants. The sensors
   showing the largest mean response amplitude are identified for:
       - all MEG channels
       - magnetometers only

   The selected sensor names are stored as a JSON file for subsequent
   analyses.

Inputs
------
- Preprocessed MNE Epochs files (*.fif) from four movement-task runs.

Outputs
-------
For each subject:
    alpha_peaks.npy
        Alpha peak frequency for every MEG sensor.

For the group:
    variables/myelinmeeg_mov_max_sen.json
        Names of sensors with maximal average ERP amplitude.
"""
import os
import mne
import numpy as np
import pandas as pd
from scipy.signal import welch
from tools_general import save_json, load_json
from tools_signal import peak_in_spectrum

DIRS = load_json('dirs_files.json',os.getcwd())
base_dir = DIRS["myelinmeeg_base_dir"]
dir_preproc = os.path.join(DIRS["myelinmeeg_base_dir_meg"],'preproc')
ids = pd.read_csv(os.path.join(base_dir, 'participants.tsv'), sep='\t')['participant_id'].to_numpy()
dir_save = os.path.join(DIRS["myelinmeeg_base_dir_meg"],'derivatives','alphaENV_mov')

for i_subj, subj in enumerate(ids):
    print(subj)
    epochs_list = [mne.read_epochs(os.path.join(dir_preproc, subj, 'ses-1', 'meg', subj + '_ses-1_task-mov_run-' + str(
        run) + '_epo.fif')) for run in ['1', '2', '3', '4']]

    epochs = mne.concatenate_epochs(epochs_list, on_mismatch='ignore')
    picks = mne.pick_types(epochs.info, meg=True)
    fs = epochs.info['sfreq']

    # find alpha peaks over vertex
    f, psd = welch(epochs._data[:,picks], fs=fs, nfft=10 * fs, nperseg=1 * fs, noverlap=0.5 * fs)
    alpha_peaks = np.array([peak_in_spectrum(np.mean(psd[:,ch],axis=0), f, band_lb=8., band_hb=13., fillin_value=np.nan) for ch in range(len(picks))])

    dir_save_subj = os.path.join(dir_save,subj,'ses-1','meg')
    if not os.path.exists(dir_save_subj):
        os.makedirs(dir_save_subj)
    np.save(os.path.join(dir_save_subj, 'alpha_peaks.npy'), alpha_peaks)

    print('================ ' + str(i_subj) + ' ' + subj + ' is finished ===================')


# compute avg erp
erp_all = []
for i_subj, subj in enumerate(ids):
    print(subj)
    epochs_list = [mne.read_epochs(os.path.join(dir_preproc, subj, 'ses-1', 'meg', subj + '_ses-1_task-mov_run-' + str(
        run) + '_epo.fif')) for run in ['1', '2', '3', '4']]

    epochs = mne.concatenate_epochs(epochs_list, on_mismatch='ignore')
    picks = mne.pick_types(epochs.info, meg=True)
    fs = epochs.info['sfreq']

    erp = epochs.average()
    erp.apply_baseline(baseline=(-2.5, -2))
    erp.crop(tmin=-2, tmax=0)
    erp_all.append(erp)

erp_avg_data = np.mean([erp_all[i_subj].data for i_subj in range(len(ids))], axis=0)
erp_avg = erp_all[0].copy()
erp_avg.data = erp_avg_data
erp_avg.crop(tmin=-.05, tmax=0)
max_sen = []
max_sen.append(str(np.array(erp_avg.info['ch_names'])[np.argmax(erp_avg.data.mean(1))]))
picks = mne.pick_types(erp_avg.info, meg='mag')
max_sen.append(str(np.array(erp_avg.info['ch_names'])[picks][np.argmax(erp_avg.data.mean(1)[picks])]))
save_json('variables/myelinmeeg_mov_max_sen.json',os.getcwd(),max_sen)
