"""
Source-space envelope estimation pipeline using MNE inverse solutions.

Key steps
---------
1. Load epoched MEG data for multiple runs and concatenate
2. Resample data to a common sampling rate (500 Hz)
3. Load empty-room recordings and compute noise covariance
4. Compute eLORETA inverse solution for each epoch
5. Compute ERP and subtract from single-trial source activity
6. Convert epoched source estimates to continuous representation
7. Compute band-limited amplitude envelope using subject-specific alpha peaks
8. Average envelopes across epochs
9. Morph source estimates to fsaverage space
10. Save native and fsaverage envelope representations

Inputs
------
- Epoched MEG data:
    derivatives/meg_preproc/<subj>/meg/*_epo.fif
- Empty-room recordings:
    *_emptyroom_*_sss_filt_raw.fif
- Forward solution:
    derivatives/meg_preproc/<subj>/anat/*-fwd.fif
- Alpha peak definitions:
    delay_<cond>_alpha_peaks.json

Outputs
-------
- Subject-space ERP-subtracted envelope:
    *_avg_env_subtr_native.npy
- fsaverage-space ERP-subtracted envelope:
    *_avg_env_subtr_fs.npy

Notes
-----
- Morphing assumes Freesurfer recon-all outputs exist for each subject.
"""

import os
import sys
import mne
import numpy as np
from tools_general import load_json
from tools_signal import from_epoch_to_cont, from_cont_to_epoch, compute_envelope

DIRS = load_json('dirs_files.json', os.getcwd())
base_dir = DIRS["delay_base_dir"]

subjects_dir = DIRS["subjects_dir_fs"]
subject = 'fsaverage'
src_fs = mne.setup_source_space(subject, spacing='oct6', subjects_dir=subjects_dir, add_dist=False, n_jobs=10)


def save_env_subtr_erp(subj, base_dir, cond):
    alpha_peaks = load_json('variables/delay_'+cond+'_alpha_peaks.json',os.getcwd())
    dir_preproc = os.path.join(base_dir, 'derivatives','meg_preproc', subj, 'meg')
    dir_deriv = os.path.join(base_dir, 'derivatives', cond+'_source', subj, 'meg')
    if not os.path.exists(dir_deriv):
        os.makedirs(dir_deriv)

    fwd = mne.read_forward_solution(os.path.join(base_dir, 'derivatives','meg_preproc', subj, 'anat', subj + '-fwd.fif'))

    print(subj)
    epochs_list = [mne.read_epochs(os.path.join(dir_preproc, subj + '_task-'+cond+'_run-' + str(run) + '_epo.fif'))
                   for run in ['1', '2', '3', '4']]

    epochs = mne.concatenate_epochs(epochs_list, on_mismatch='ignore')

    # resample
    epochs.resample(500.0)
    fs = epochs.info['sfreq']

    n_epochs = epochs.events.shape[0]
    alpha_peak = alpha_peaks[subj]

    if subj=='sub-29':
        data_empty_room = mne.io.read_raw_fif(
            os.path.join(dir_preproc, subj + '_task-emptyroom_run-2_sss_filt_raw.fif'))
        data_empty_room.pick(picks='meg').load_data()
        data_empty_room.filter(l_freq=0.1, h_freq=100)
        # resample the data
        data_empty_room.resample(500.0)
    else:
        data_empty_room = mne.concatenate_raws([mne.io.read_raw_fif(
            os.path.join(dir_preproc, subj + '_task-emptyroom_run-'+run+'_sss_filt_raw.fif')) for run in ['1','2']],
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

    np.save(os.path.join(dir_deriv,subj+'_task-'+cond+'_avg_env_subtr_native.npy'), stc_env_native_avg)
    np.save(os.path.join(dir_deriv, subj + '_task-' + cond + '_avg_erp_native.npy'), stc_el_erp)

    # morph
    morph = mne.compute_source_morph(
        fwd['src'],
        subject_from="freesurfer",
        subject_to="fsaverage",
        src_to=src_fs,
        subjects_dir=os.path.join(base_dir, 'derivatives', 'mprage', subj),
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

    np.save(os.path.join(dir_deriv, subj + '_task-'+cond+'_avg_env_subtr_fs.npy'), stc_env_fs_avg)
    np.save(os.path.join(dir_deriv, subj + '_task-' + cond + '_avg_erp_fs.npy'), stc_fs_erp)


if __name__ == '__main__':
    subj = sys.argv[1]
    print(subj)
    save_env_subtr_erp(subj, base_dir, cond='aud')
    save_env_subtr_erp(subj, base_dir, cond='vis')
