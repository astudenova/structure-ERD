"""
Source-space alpha-envelope analysis for movement and median nerve stimulation tasks.

This script computes trial-averaged alpha-band envelope activity in source
space after removal of the phase-locked evoked response (ERP/ERF). Source
reconstruction is performed using eLORETA, and alpha envelopes are computed
using subject-specific peak alpha frequencies estimated from sensor-space
data.

## Processing steps

1. Load preprocessed MEG epochs and subject-specific forward models.
2. Estimate empty-room noise covariance matrices.
3. Compute eLORETA source reconstructions for all trials.
4. Remove the source-space ERP from each trial.
5. Compute alpha-band amplitude envelopes using subject-specific alpha
   peak frequencies.
6. Average envelopes across trials.
7. Save results in:
   * Native source space.
   * fsaverage source space after morphing.

## Output files

Movement task:
*_ses-1_task-mov_avg_env_subtr_native.npy
*_ses-1_task-mov_avg_env_subtr_fs.npy

Median nerve stimulation task:
*_ses-1_task-mns_avg_env_subtr_native.npy
*_ses-1_task-mns_avg_env_subtr_fs.npy

"""

import os
import sys
import mne
import numpy as np
from scipy.signal import butter, filtfilt
from tools_general import load_json
from tools_signal import from_epoch_to_cont, from_cont_to_epoch, time_to_samples, compute_envelope


DIRS = load_json('dirs_files.json',os.getcwd())
mri_dir = DIRS["myelinmeeg_base_dir"]
base_dir = DIRS["myelinmeeg_base_dir_meg"]

subjects_dir = DIRS["subjects_dir_fs"]
subject = 'fsaverage'
src_fs = mne.setup_source_space(subject, spacing='oct6', subjects_dir=subjects_dir, add_dist=False, n_jobs=10)


def save_env_mov_subtrerp(subj, base_dir):
    alpha_peaks = load_json('variables/myelinmeeg_mov_alpha_peaks.json',os.getcwd())
    dir_preproc = os.path.join(base_dir, 'preproc', subj, 'ses-1', 'meg')
    dir_deriv = os.path.join(base_dir, 'derivatives', 'mov_source', subj, 'ses-1', 'meg')
    if not os.path.exists(dir_deriv):
        os.makedirs(dir_deriv)

    fwd = mne.read_forward_solution(os.path.join(base_dir, 'preproc', subj, 'ses-1', 'anat', subj + '_ses-1-fwd.fif'))

    print(subj)
    epochs_list = [mne.read_epochs(os.path.join(dir_preproc, subj + '_ses-1_task-mov_run-' + str(
        run) + '_epo.fif')) for run in ['1', '2', '3', '4']]

    epochs = mne.concatenate_epochs(epochs_list, on_mismatch='ignore')

    fs = epochs.info['sfreq']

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
    new_epochs_array = np.zeros((epochs._data.shape[0], epochs._data.shape[1], len(epochs.times) - 1000))
    for itrial in range(epochs._data.shape[0]):
        new_zero = eventstart_smpl[itrial]
        new_epochs_array[itrial] = epochs._data[itrial, :, new_zero - 3500:new_zero + 501]

    new_epochs = mne.EpochsArray(new_epochs_array, epochs.info, tmin=-3.5)

    # resample
    new_epochs.resample(500.0)
    fs = new_epochs.info['sfreq']

    n_epochs = new_epochs.events.shape[0]
    alpha_peak = alpha_peaks[subj]

    data_empty_room = mne.concatenate_raws([mne.io.read_raw_fif(
        os.path.join(dir_preproc, subj+'_ses-1_task-emptyroom_run-'+run+'_sss_filt_resampl_raw.fif')) for run in ['1','2']],
        on_mismatch='ignore')
    data_empty_room.pick(picks='meg').load_data()
    data_empty_room.filter(l_freq=0.1, h_freq=100)
    # resample the data
    data_empty_room.resample(500.0)

    # create noise covariance from empty-room recording
    noise_cov = mne.compute_raw_covariance(data_empty_room)
    # source reconstruction with eLORETA
    inv_op = mne.minimum_norm.make_inverse_operator(new_epochs.info, fwd, noise_cov,
                                                    loose=1.0, fixed=False)
    stc_el = mne.minimum_norm.apply_inverse_epochs(new_epochs.copy(), inverse_operator=inv_op,
                                                   lambda2=0.05, method='eLORETA', pick_ori='normal')

    print('eLORETA fit is completed.')

    n_source = stc_el[0].data.shape[0]
    stc_el_erp = np.mean([stc_el[iep].data for iep in range(n_epochs)], axis=0)
    stc_el_subtr = np.array([stc_el[iep].data - stc_el_erp for iep in range(n_epochs)])
    # cut at 0 and padd
    t0 = time_to_samples([0],stc_el[0].times)[0]
    padlen = len(stc_el[0].times) - t0
    stc_el_padded = [np.hstack([stc_el_subtr[iep][:,:t0],stc_el_subtr[iep][:,:t0][:,-padlen:][:,::-1]]) for iep in range(n_epochs)]
    stc_cont = from_epoch_to_cont(np.array([stc_el_padded[iep] for iep in range(n_epochs)]),n_epoch=n_epochs,n_ch=n_source)

    # compute averaged envelope for each vertex
    stc_env_native = from_cont_to_epoch(compute_envelope(stc_cont[np.newaxis, :, :], 1, n_source, fs=fs,
                                                  alpha_peaks=np.tile(alpha_peak, n_source))[0],
                                 n_epochs, int(len(stc_el[0].times)))
    stc_env_native_avg = np.mean(stc_env_native, axis=0)

    np.save(os.path.join(dir_deriv,subj+'_ses-1_task-mov_avg_env_subtr_native.npy'), stc_env_native_avg)

    # morph
    morph = mne.compute_source_morph(
        fwd['src'],
        subject_from="freesurfer",
        subject_to="fsaverage",
        src_to=src_fs,
        subjects_dir=os.path.join(mri_dir, 'derivatives', 'mpm_fs_1mm', subj, 'ses-01', 'anat'),
        precompute=True
    )

    stc_fs = [morph.apply(stc_el[iep]) for iep in range(len(stc_el))]
    stc_fs_erp = np.mean([stc_fs[iep].data for iep in range(n_epochs)], axis=0)
    stc_fs_subtr = np.array([stc_fs[iep].data - stc_fs_erp for iep in range(n_epochs)])
    n_source = 8196
    # cut at 0 and padd
    t0 = time_to_samples([0],stc_fs[0].times)[0]
    padlen = len(stc_fs[0].times) - t0
    stc_fs_padded = [np.hstack([stc_fs_subtr[iep][:,:t0],stc_fs_subtr[iep][:,:t0][:,-padlen:][:,::-1]]) for iep in range(n_epochs)]
    stc_cont = from_epoch_to_cont(np.array([stc_fs_padded[iep] for iep in range(n_epochs)]),n_epoch=n_epochs,n_ch=n_source)

    # compute averaged envelope for each vertex
    stc_env_fs = from_cont_to_epoch(compute_envelope(stc_cont[np.newaxis, :, :], 1, n_source, fs=fs,
                                                  alpha_peaks=np.tile(alpha_peak, n_source))[0],
                                 n_epochs, int(len(stc_fs[0].times)))
    stc_env_fs_avg = np.mean(stc_env_fs, axis=0)

    np.save(os.path.join(dir_deriv, subj + '_ses-1_task-mov_avg_env_subtr_fs.npy'), stc_env_fs_avg)


def save_env_mns_subtrerp(subj, base_dir):
    alpha_peaks = load_json('variables/myelinmeeg_mns_alpha_peaks.json',os.getcwd())
    dir_preproc = os.path.join(base_dir, 'preproc', subj, 'ses-1', 'meg')
    dir_deriv = os.path.join(base_dir, 'derivatives', 'mns_source', subj, 'ses-1', 'meg')
    if not os.path.exists(dir_deriv):
        os.makedirs(dir_deriv)

    fwd = mne.read_forward_solution(os.path.join(base_dir, 'preproc', subj, 'ses-1', 'anat', subj + '_ses-1-fwd.fif'))

    print(subj)
    epochs_list = [mne.read_epochs(os.path.join(dir_preproc, subj + '_ses-1_task-mns_run-' + str(
        run) + '_epo.fif')) for run in ['1', '2', '3']]

    epochs = mne.concatenate_epochs(epochs_list, on_mismatch='ignore')

    # resample
    epochs.resample(500.0)
    fs = epochs.info['sfreq']

    n_epochs = epochs.events.shape[0]
    alpha_peak = alpha_peaks[subj]

    data_empty_room = mne.concatenate_raws([mne.io.read_raw_fif(
        os.path.join(dir_preproc, subj+'_ses-1_task-emptyroom_run-'+run+'_sss_filt_resampl_raw.fif')) for run in ['1','2']],
        on_mismatch='ignore')
    data_empty_room.pick(picks='meg').load_data()
    data_empty_room.filter(l_freq=0.1, h_freq=100)
    # resample the data
    data_empty_room.resample(500.0)

    # create noise covariance from empty-room recording
    noise_cov = mne.compute_raw_covariance(data_empty_room)
    # source reconstruction with eLORETA
    inv_op = mne.minimum_norm.make_inverse_operator(epochs.info, fwd, noise_cov,
                                                    loose=1.0, fixed=False)
    stc_el = mne.minimum_norm.apply_inverse_epochs(epochs.copy(), inverse_operator=inv_op,
                                                   lambda2=0.05, method='eLORETA', pick_ori='normal')

    print('eLORETA fit is completed.')

    n_source = stc_el[0].data.shape[0]
    stc_el_erp = np.mean([stc_el[iep].data for iep in range(n_epochs)], axis=0)
    stc_el_subtr = np.array([stc_el[iep].data - stc_el_erp for iep in range(n_epochs)])
    stc_cont = from_epoch_to_cont(stc_el_subtr,n_epoch=n_epochs,n_ch=n_source)

    # compute averaged envelope for each vertex
    stc_env_native = from_cont_to_epoch(compute_envelope(stc_cont[np.newaxis, :, :], 1, n_source, fs=fs,
                                                  alpha_peaks=np.tile(alpha_peak, n_source))[0],
                                 n_epochs, int(len(stc_el[0].times)))
    stc_env_native_avg = np.mean(stc_env_native, axis=0)

    np.save(os.path.join(dir_deriv,subj+'_ses-1_task-mns_avg_env_subtr_native.npy'), stc_env_native_avg)

    # morph
    morph = mne.compute_source_morph(
        fwd['src'],
        subject_from="freesurfer",
        subject_to="fsaverage",
        src_to=src_fs,
        subjects_dir=os.path.join(mri_dir, 'derivatives', 'mpm_fs_1mm', subj, 'ses-01', 'anat'),
        precompute=True
    )

    stc_fs = [morph.apply(stc_el[iep]) for iep in range(len(stc_el))]
    stc_fs_erp = np.mean([stc_fs[iep].data for iep in range(n_epochs)], axis=0)
    stc_fs_subtr = np.array([stc_fs[iep].data - stc_fs_erp for iep in range(n_epochs)])
    n_source = 8196
    stc_cont = from_epoch_to_cont(stc_fs_subtr,n_epoch=n_epochs,n_ch=n_source)

    # compute averaged envelope for each vertex
    stc_env_fs = from_cont_to_epoch(compute_envelope(stc_cont[np.newaxis, :, :], 1, n_source, fs=fs,
                                                  alpha_peaks=np.tile(alpha_peak, n_source))[0],
                                 n_epochs, int(len(stc_fs[0].times)))
    stc_env_fs_avg = np.mean(stc_env_fs, axis=0)

    np.save(os.path.join(dir_deriv, subj + '_ses-1_task-mns_avg_env_subtr_fs.npy'), stc_env_fs_avg)


if __name__ == '__main__':
    iid = sys.argv[1]
    subj = 'sub-0' + iid[2:-1]
    print(subj)
    save_env_mov_subtrerp(subj, base_dir)
    save_env_mns_subtrerp(subj, base_dir)

