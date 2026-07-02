"""
Compute subject-specific alpha peak frequencies and grand-average auditory ERP.

This script performs two analyses on preprocessed auditory MEG epochs:

1. Alpha peak estimation
------------------------
For each participant:
    - Load all auditory task epochs across runs.
    - Compute power spectral density (PSD) using Welch's method.
    - Estimate alpha peak frequency (8–13 Hz) for each MEG sensor.
    - Save sensor-wise alpha peak frequencies as NumPy arrays.

2. Grand-average ERP computation
--------------------------------
Across all participants:
    - Compute participant-level auditory evoked responses.
    - Apply baseline correction and crop the ERP window.
    - Compute a grand-average ERP.
    - Identify sensors with maximal average response amplitude.
    - Save selected sensor labels to JSON.

Input
-----
Expected files:
    derivatives/meg_preproc/<subj>/meg/*_epo.fif

Configuration:
    dirs_files.json
    delay_ids.json

Outputs
-------
Per-subject:
    derivatives/alphaENV_aud/<subj>/ses-1/meg/alpha_peaks.npy

Group-level:
    variables/delay_aud_max_sen.json
"""
import os
import mne
import numpy as np
from scipy.signal import welch
from tools_general import save_json, load_json
from tools_signal import peak_in_spectrum

DIRS = load_json('dirs_files.json', os.getcwd())
dir_preproc = os.path.join(DIRS['delay_base_dir_derivatives'], 'meg_preproc')
base_dir = DIRS['delay_base_dir']
ids = load_json('delay_ids.json',os.getcwd())
dir_save = os.path.join(base_dir,'derivatives','alphaENV_aud')

for i_subj, subj in enumerate(ids):
    print(subj)
    epochs_list = [mne.read_epochs(os.path.join(dir_preproc, subj, 'meg', subj + '_task-aud_run-' + str(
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
    epochs_list = [mne.read_epochs(os.path.join(dir_preproc, subj, 'meg', subj + '_task-aud_run-' + str(
        run) + '_epo.fif')) for run in ['1', '2', '3', '4']]

    epochs = mne.concatenate_epochs(epochs_list, on_mismatch='ignore')
    picks = mne.pick_types(epochs.info, meg=True)
    fs = epochs.info['sfreq']

    erp = epochs.average()
    erp.apply_baseline(baseline=(-.2, -0.05))
    erp.crop(tmin=0.0, tmax=0.2)
    erp_all.append(erp)

erp_avg_data = np.mean([erp_all[i_subj].data for i_subj in range(len(ids))], axis=0)
erp_avg = erp_all[0].copy()
erp_avg.data = erp_avg_data
max_sen = []
max_sen.append(str(np.array(erp_avg.info['ch_names'])[np.argmax(erp_avg.data.mean(1))]))
picks = mne.pick_types(erp_avg.info, meg='mag')
max_sen.append(str(np.array(erp_avg.info['ch_names'])[picks][np.argmax(erp_avg.data.mean(1)[picks])]))
save_json('variables/delay_aud_max_sen.json',os.getcwd(),max_sen)
