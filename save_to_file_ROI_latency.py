"""
Create a subject-level dataframe containing electrophysiological latency
measures and cortical microstructural properties for between-subject
correlation analyses.

The script combines data from the two datasets and
extracts, for each participant:

    - Peak response latency derived from source-reconstructed MEG signals
      (somatosensory, auditory, or visual conditions).
    - Layer-specific quantitative MRI measures:
        * R1
        * R2*
        * MT saturation
    - Total brain volume obtained from FreeSurfer statistics.
    - Mean skull thickness estimated from BEM surfaces.
    - Participant age and acquisition field strength.

For MyelinMEG participants, latency and MRI measures are extracted from
the somatosensory (S1) region. For DELAY participants, corresponding
metrics are extracted from auditory (A1) and visual (V1) regions.

The resulting dataframe is saved as:

    stats/parc_native_latency.csv

"""
import os
from joblib import load
import numpy as np
import pandas as pd
from tools_general import load_json
from tools_signal import time_to_samples, pk_latencies_amplitudes

DIRS = load_json('dirs_files.json',os.getcwd())
base_dir_myelinmeeg_mri = DIRS["myelinmeeg_base_dir"]
base_dir_myelinmeeg_meg = DIRS["myelinmeeg_base_dir_meg"]
base_dir_delay = DIRS["delay_base_dir"]

ids_myelinmeeg = pd.read_csv(os.path.join(base_dir_myelinmeeg_mri, 'participants.tsv'), sep='\t')[
    'participant_id'].to_numpy()
ids_delay = load_json('delay_ids.json', os.getcwd())
age_file_myelinmeeg = load_json('ids_age.json', os.path.join(base_dir_myelinmeeg_meg, 'preproc'))
age_file_delay = load_json('ids_age.json', os.path.join(base_dir_delay, 'derivatives', 'meg_preproc'))


def extract_brain_volume(filepath):
    with open(filepath, 'r') as f:
        for line in f:
            if "BrainSegVol" in line and not "BrainSegVolNotVent" in line:
                # Split the line by commas and strip whitespace
                parts = line.strip().split(',')
                if len(parts) >= 4:
                    # Extract the volume (4th item)
                    volume = float(parts[3])
                    return volume
    raise ValueError("BrainSegVol not found in file.")


# save brain volumes
brain_vol_myelinmeeg = {subj: extract_brain_volume(
    os.path.join(base_dir_myelinmeeg_mri, 'derivatives', 'mp2rage_preproc', subj, 'ses-01', 'anat', 'freesurfer',
                 'stats',
                 'brainvol.stats')) for subj in ids_myelinmeeg}
brain_vol_delay = {subj: extract_brain_volume(
    os.path.join(base_dir_delay, 'derivatives', 'mpm_fs_1mm', subj, 'anat', 'freesurfer', 'stats',
                 'brainvol.stats')) for subj in ids_delay}
# load skull thickness
skull_thickness_myelinmeeg = {subj: np.load(
    os.path.join(base_dir_myelinmeeg_mri, 'derivatives', 'mpm_fs_1mm', subj, 'ses-01', 'anat', 'freesurfer', 'bem',
                 'avg_thickness.npy')) for subj in ids_myelinmeeg}
skull_thickness_delay = {subj: np.load(
    os.path.join(base_dir_delay, 'derivatives', 'mprage', subj, 'freesurfer', 'bem',
                 'avg_thickness.npy')) for subj in ids_delay}

# age
age_myelinmeeg = {iid: age_file_myelinmeeg[origid] for iid, origid in
                  pd.read_csv(os.path.join(base_dir_myelinmeeg_mri, 'participants.tsv'), sep='\t').to_numpy()}
age_delay = {f"sub-{int(iid):02d}": age_file_delay[origid] for origid, iid in
             load_json('delay_id_table.json', os.getcwd()).items()}

# save to file
columns_list = ['region', 'subj', 'dataset', 'field', 'age', 'latency',
             'r1_supra', 'r1_gran', 'r1_infra',
             'r2s_supra', 'r2s_gran', 'r2s_infra',
             'mt_supra', 'mt_gran', 'mt_infra',
             'brain_vol', 'skull_thick']
df = pd.DataFrame(columns=columns_list)

# MYELINMEEG
for i_subj, subj in enumerate(ids_myelinmeeg):
    data_mns = load(os.path.join(base_dir_myelinmeeg_meg, 'derivatives', 'mns_source', subj, 'ses-1', 'meg',
                                 subj + '_ses-1_task-mns_char_subtr_native_parc.joblib'))
    r1_parc = load(os.path.join(base_dir_myelinmeeg_meg, 'derivatives', 'mns_source', subj, 'ses-1', 'anat',
                                subj + '_ses-1_R1map_subtr_parc.joblib'))
    r2s_parc = load(os.path.join(base_dir_myelinmeeg_meg, 'derivatives', 'mns_source', subj, 'ses-1', 'anat',
                                 subj + '_ses-1_R2smap_subtr_parc.joblib'))
    mt_parc = load(os.path.join(base_dir_myelinmeeg_meg, 'derivatives', 'mns_source', subj, 'ses-1', 'anat',
                                subj + '_ses-1_MTsat_subtr_parc.joblib'))

    # mns condition
    times = np.load('myelinmeeg_mns_times_dwsmpl.npy')
    # find peaks for all regions
    pks = pk_latencies_amplitudes(data_mns[np.newaxis, :], [.2, .8], times, 'neg')[0][1]


    todataframe = []
    todataframe.append(['S1_right', subj, 'myelinmeeg', '7T', age_myelinmeeg[subj],
                        pks,
                        r1_parc[2], r1_parc[1], r1_parc[0],
                        r2s_parc[1], r2s_parc[0], r2s_parc[2],
                        mt_parc[2], mt_parc[1], mt_parc[0],
                        brain_vol_myelinmeeg[subj], skull_thickness_myelinmeeg[subj]])

    df = pd.concat([df, pd.DataFrame(np.array(todataframe), columns=columns_list)])

# DELAY
for i_subj, subj in enumerate(ids_delay):
    data_aud = load(os.path.join(base_dir_delay, 'derivatives', 'aud_source', subj, 'meg',
                                 subj + '_task-aud_char_subtr_native_parc.joblib'))
    data_vis = load(os.path.join(base_dir_delay, 'derivatives', 'vis_source', subj, 'meg',
                                 subj + '_task-vis_char_subtr_native_parc.joblib'))
    r1_parc_aud = load(os.path.join(base_dir_delay, 'derivatives', 'aud_source', subj, 'anat',
                                subj + '_R1map_subtr_parc.joblib'))
    r2s_parc_aud = load(os.path.join(base_dir_delay, 'derivatives', 'aud_source', subj, 'anat',
                                 subj + '_R2smap_subtr_parc.joblib'))
    mt_parc_aud = load(os.path.join(base_dir_delay, 'derivatives', 'aud_source', subj, 'anat',
                                subj + '_MTsat_subtr_parc.joblib'))
    r1_parc_vis = load(os.path.join(base_dir_delay, 'derivatives', 'vis_source', subj, 'anat',
                                subj + '_R1map_subtr_parc.joblib'))
    r2s_parc_vis = load(os.path.join(base_dir_delay, 'derivatives', 'vis_source', subj, 'anat',
                                 subj + '_R2smap_subtr_parc.joblib'))
    mt_parc_vis = load(os.path.join(base_dir_delay, 'derivatives', 'vis_source', subj, 'anat',
                                subj + '_MTsat_subtr_parc.joblib'))

    # auditory condition
    times = np.load('delay_aud_times_dwsmpl.npy')
    if subj == 'sub-34' or subj == 'sub-29':
        pks_aud = pk_latencies_amplitudes(data_aud[np.newaxis, :], [.1, .8], times, 'neg')[0][1]
    else:
        pks_aud = pk_latencies_amplitudes(data_aud[np.newaxis, :], [.2, .8], times, 'neg')[0][1]

    # visual condition
    times = np.load('delay_vis_times_dwsmpl.npy')
    t_baseline = time_to_samples([-.3, -.1], times)
    if subj == 'sub-27':
        pks_vis = pk_latencies_amplitudes(data_vis[np.newaxis, :], [.19, .8], times, 'neg')[0][1]
    else:
        pks_vis = pk_latencies_amplitudes(data_vis[np.newaxis, :], [.2, .8], times, 'neg')[0][1]


    todataframe = []
    todataframe.append(['A1', subj, 'delay', '3T', age_delay[subj],
                        pks_aud,
                        r1_parc_aud[1], r1_parc_aud[0],r1_parc_aud[2],
                        r2s_parc_aud[1], r2s_parc_aud[3], r2s_parc_aud[2],
                        mt_parc_aud[1], mt_parc_aud[0], mt_parc_aud[2],
                        brain_vol_delay[subj], skull_thickness_delay[subj]])
    todataframe.append(['V1', subj, 'delay', '3T', age_delay[subj],
                        pks_vis,
                        r1_parc_vis[1], r1_parc_vis[0], r1_parc_vis[2],
                        r2s_parc_vis[1], r2s_parc_vis[3], r2s_parc_vis[2],
                        mt_parc_vis[1], mt_parc_vis[0], mt_parc_vis[2],
                        brain_vol_delay[subj], skull_thickness_delay[subj]])

    df = pd.concat([df, pd.DataFrame(np.array(todataframe), columns=columns_list)])

df.to_csv(os.path.join(os.getcwd(), 'stats', 'parc_native_latency.csv'), encoding='utf-8', index=False,
          header=columns_list)
