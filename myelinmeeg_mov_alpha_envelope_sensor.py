"""
Compute movement-locked alpha-band envelopes using subject-specific
alpha peak frequencies and EMG-derived movement onsets.

This script performs the following processing steps for each participant:

1. Load and concatenate movement-task MEG epochs from all runs.
2. Retrieve previously estimated sensor-level alpha peak frequencies.
3. Select the alpha peak from a predefined target sensor or nearby
   sensors if the target sensor lacks a detectable peak.
4. Detect movement onset from EMG activity using a Teager–Kaiser
   energy operator.
5. Realign epochs to EMG-derived movement onset.
6. Compute alpha-band amplitude envelopes using the subject-specific
   alpha frequency.
7. Save movement-locked alpha envelopes for subsequent analyses.

Additionally, the script stores:
    - Number of valid trials per participant.
    - Selected alpha peak frequency per participant.

Inputs
------
- Preprocessed MNE Epochs files.
- Sensor alpha peak estimates (alpha_peaks.npy).
- Sensor selection file
  (variables/myelinmeeg_mov_max_sen.json).

Outputs
-------
Per participant:
    <subj>_env.npy
        Alpha-band envelope epochs aligned to EMG onset.

Group-level:
    variables/myelinmeeg_mov_trial_count.json
    variables/myelinmeeg_mov_alpha_peaks.json

"""
import os
import mne
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from tools_general import load_json, save_json
from tools_signal import compute_envelope, time_to_samples

DIRS = load_json('dirs_files.json',os.getcwd())
base_dir = DIRS["myelinmeeg_base_dir"]
dir_preproc = os.path.join(DIRS["myelinmeeg_base_dir_meg"],'preproc')
ids = pd.read_csv(os.path.join(base_dir, 'participants.tsv'), sep='\t')['participant_id'].to_numpy()
dir_save = os.path.join(DIRS["myelinmeeg_base_dir_meg"],'derivatives','alphaENV_mov')
max_sen = load_json('variables/myelinmeeg_mov_max_sen.json',os.getcwd())

trial_count = {}
alpha_peaks_all = {}
for i_subj, subj in enumerate(ids):
    print(subj)

    epochs_list = [mne.read_epochs(os.path.join(dir_preproc, subj, 'ses-1', 'meg', subj + '_ses-1_task-mov_run-' + str(
        run) + '_epo.fif')) for run in ['1', '2', '3','4']]

    epochs = mne.concatenate_epochs(epochs_list, on_mismatch='ignore')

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
    alpha_peaks_all.update({subj:alpha_peak})

    trial_count.update({subj: epochs._data.shape[0]})

    # create new triggers based on EMG
    if subj=='sub-002':
        emg = epochs.get_data()[:, 310]
    else:
        emg = epochs.get_data()[:, 309]
    bhf, ahf = butter(N=4, Wn=10 / fs * 2, btype='highpass')
    emg = filtfilt(bhf, ahf, emg)
    eventstart = []
    for itrial in range(epochs._data.shape[0]):
        butt_sample = time_to_samples([-.3, 0], epochs.times)
        emg_trial = emg[itrial, butt_sample[0]:butt_sample[1]]
        time_trial = epochs.times[butt_sample[0]:butt_sample[1]]
        tkfilsig = np.zeros(emg_trial.shape)
        tkfilsig[1: -1] = emg_trial[1: - 1] ** 2 - np.multiply(emg_trial[0: - 2], emg_trial[2:])
        thr = np.mean(tkfilsig) + 1 * np.std(tkfilsig)
        tkfilsig_mask = tkfilsig > thr
        try:
            eventstart.append(time_trial[np.where(tkfilsig_mask)[0][0]])
        except:
            # if not found use button press
            print('not found on trial ' + str(itrial + 1) + ', setting the button press')
            eventstart.append(0)
    eventstart_smpl = time_to_samples(eventstart, epochs.times)

    # adjust epochs based on EMG
    new_rp_array = np.zeros((epochs._data.shape[0], epochs._data.shape[1], len(epochs.times) - 1000))
    for itrial in range(epochs._data.shape[0]):
        new_zero = eventstart_smpl[itrial]
        new_rp_array[itrial] = epochs._data[itrial, :, new_zero - 3500:new_zero + 501]

    new_rp = mne.EpochsArray(new_rp_array, epochs.info, tmin=-3.5)
    new_rp.info.save('myelinmeeg_mov_info.fif')
    np.save('myelinmeeg_mov_times.npy',new_rp.times)

    # compute alpha envelope
    new_rp_data = new_rp._data
    t0 = time_to_samples([0], new_rp.times)[0]
    padlen = len(new_rp.times) - t0
    new_rp_data_padd = np.array([np.hstack([new_rp_data[iep,:,:t0],new_rp_data[iep,:,:t0][:,-padlen:][:,::-1]]) for iep in range(new_rp.events.shape[0])])
    env_epoched = compute_envelope(new_rp_data_padd,
                                n_epoch=new_rp.events.shape[0], n_ch=len(new_rp.ch_names), fs=fs,
                                alpha_peaks=np.tile(alpha_peak, (len(new_rp.ch_names), 1)), subtract=True)

    np.save(os.path.join(dir_save,subj,'ses-1','meg', subj + '_env.npy'),env_epoched)

    print('================ ' + str(i_subj) + ' ' + subj + ' is finished ===================')
save_json('variables/myelinmeeg_mov_trial_count.json', os.getcwd(), trial_count)
save_json('variables/myelinmeeg_mov_alpha_peaks.json', os.getcwd(), alpha_peaks_all)
