"""
Create a subject-level dataframe for cross-subject analyses relating MEG response
latencies to cortical microstructure and subcortical MRI-derived measures.

The script combines data from two independent datasets:

1. MyelinMEG (7T MRI + MEG)
   - Somatosensory responses (S1)
   - Cortical quantitative MRI measures (R1, R2*, MT)
   - Cortical depth-profile metrics (supragranular, granular, infragranular)
   - Laminar contrast metrics (difference and slope)
   - Subcortical MASSP-derived measures from thalamus (THA),
     lateral geniculate nucleus (LGN), and medial geniculate nucleus (MGN)
   - Brain volume and skull thickness

2. DELAY (3T MRI + MEG)
   - Auditory responses (A1)
   - Visual responses (V1)
   - Equivalent cortical and subcortical MRI measures

For each participant, the script estimates a characteristic evoked-response
latency from source-space MEG signals using peak detection within a predefined
time window. Regional MRI metrics are then extracted and combined with
demographic and anatomical variables.

The final dataframe is written to:

    stats/parc_JBA31_latency.csv

"""
import os
from joblib import load
import numpy as np
import pandas as pd
from tools_general import load_json
from tools_signal import pk_latencies_amplitudes

DIRS = load_json('dirs_files.json',os.getcwd())
base_dir_myelinmeeg_mri = DIRS["myelinmeeg_base_dir"]
base_dir_myelinmeeg_meg = DIRS["myelinmeeg_base_dir_meg"]
base_dir_delay = DIRS["delay_base_dir"]

ids_myelinmeeg = pd.read_csv(os.path.join(base_dir_myelinmeeg_mri, 'participants.tsv'), sep='\t')[
    'participant_id'].to_numpy()
ids_delay = load_json('delay_ids.json', os.getcwd())
age_file_myelinmeeg = load_json('ids_age.json', os.path.join(base_dir_myelinmeeg_meg, 'preproc'))
age_file_delay = load_json('ids_age.json', os.path.join(base_dir_delay, 'derivatives', 'meg_preproc'))


V1_name = ['Area hOc1 (V1, 17, CalcS) left', 'Area hOc1 (V1, 17, CalcS) right']
S1_name = ['Area 3b (PostCG) left', 'Area 3b (PostCG) right']
M1_name = ['Area 4a (PreCG) left', 'Area 4a (PreCG) right']
A1_name = [['Area Te 1.0 (HESCHL) left', 'Area Te 1.1 (HESCHL) left', 'Area Te 1.2 (HESCHL) left'],
           ['Area Te 1.0 (HESCHL) right', 'Area Te 1.1 (HESCHL) right', 'Area Te 1.2 (HESCHL) right']]

region_groups = {
    'V1_left': V1_name[0],
    'S1_left': S1_name[0],
    'M1_left': M1_name[0],
    'A1_left': A1_name[0],
    'V1_right': V1_name[1],
    'S1_right': S1_name[1],
    'M1_right': M1_name[1],
    'A1_right': A1_name[1]
}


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

# THALAMUS

myelinmeeg_tha_vol_massp = load_json('variables/myelinmeg_tha_vol.json',os.getcwd())
myelinmeeg_tha_myR1_massp = load_json('variables/myelinmeg_tha_myelinR1.json',os.getcwd())
myelinmeeg_tha_myR2s_massp = load_json('variables/myelinmeg_tha_myelinR2s.json',os.getcwd())
myelinmeeg_tha_myMT_massp = load_json('variables/myelinmeg_tha_myelinMT.json',os.getcwd())
myelinmeeg_b1_tha_massp = load_json('variables/myelinmeg_tha_B1.json',os.getcwd())
myelinmeeg_lgn_vol_massp = load_json('variables/myelinmeg_lgn_vol.json',os.getcwd())
myelinmeeg_lgn_myR1_massp = load_json('variables/myelinmeg_lgn_myelinR1.json',os.getcwd())
myelinmeeg_lgn_myR2s_massp = load_json('variables/myelinmeg_lgn_myelinR2s.json',os.getcwd())
myelinmeeg_lgn_myMT_massp = load_json('variables/myelinmeg_lgn_myelinMT.json',os.getcwd())
myelinmeeg_b1_lgn_massp = load_json('variables/myelinmeg_lgn_B1.json',os.getcwd())
myelinmeeg_mgn_vol_massp = load_json('variables/myelinmeg_mgn_vol.json',os.getcwd())
myelinmeeg_mgn_myR1_massp = load_json('variables/myelinmeg_mgn_myelinR1.json',os.getcwd())
myelinmeeg_mgn_myR2s_massp = load_json('variables/myelinmeg_mgn_myelinR2s.json',os.getcwd())
myelinmeeg_mgn_myMT_massp = load_json('variables/myelinmeg_mgn_myelinMT.json',os.getcwd())
myelinmeeg_b1_mgn_massp = load_json('variables/myelinmeg_mgn_B1.json',os.getcwd())

delay_tha_vol_massp = load_json('variables/delay_tha_vol.json',os.getcwd())
delay_tha_myR1_massp = load_json('variables/delay_tha_myelinR1.json',os.getcwd())
delay_tha_myR2s_massp = load_json('variables/delay_tha_myelinR2s.json',os.getcwd())
delay_tha_myMT_massp = load_json('variables/delay_tha_myelinMT.json',os.getcwd())
delay_b1_tha_massp = load_json('variables/delay_tha_B1.json',os.getcwd())
delay_lgn_vol_massp = load_json('variables/delay_lgn_vol.json',os.getcwd())
delay_lgn_myR1_massp = load_json('variables/delay_lgn_myelinR1.json',os.getcwd())
delay_lgn_myR2s_massp = load_json('variables/delay_lgn_myelinR2s.json',os.getcwd())
delay_lgn_myMT_massp = load_json('variables/delay_lgn_myelinMT.json',os.getcwd())
delay_b1_lgn_massp = load_json('variables/delay_lgn_B1.json',os.getcwd())
delay_mgn_vol_massp = load_json('variables/delay_mgn_vol.json',os.getcwd())
delay_mgn_myR1_massp = load_json('variables/delay_mgn_myelinR1.json',os.getcwd())
delay_mgn_myR2s_massp = load_json('variables/delay_mgn_myelinR2s.json',os.getcwd())
delay_mgn_myMT_massp = load_json('variables/delay_mgn_myelinMT.json',os.getcwd())
delay_b1_mgn_massp = load_json('variables/delay_mgn_B1.json',os.getcwd())

# save to file
column_list = ['region', 'subj', 'dataset', 'field', 'age', 'latency',
             'r1_supra', 'r1_gran', 'r1_infra',
             'r2s_supra', 'r2s_gran', 'r2s_infra',
             'mt_supra', 'mt_gran', 'mt_infra',
             'r1_diff', 'r1_slope',
             'r2s_diff', 'r2s_slope',
             'mt_diff', 'mt_slope',
             'tha_massp', 'tha_myelinR1', 'tha_myelinR2s', 'tha_myelinMT', 'tha_myelinB1',
             'lgn_massp', 'lgn_myelinR1', 'lgn_myelinR2s', 'lgn_myelinMT', 'lgn_myelinB1',
             'mgn_massp', 'mgn_myelinR1', 'mgn_myelinR2s', 'mgn_myelinMT', 'mgn_myelinB1',
             'brain_vol', 'skull_thick']
df = pd.DataFrame(columns=column_list)

# MYELINMEEG
for i_subj, subj in enumerate(ids_myelinmeeg):
    data_mns = load(os.path.join(base_dir_myelinmeeg_meg, 'derivatives', 'mns_source', subj, 'ses-1', 'meg',
                                 subj + '_ses-1_task-mns_char_subtr_fs_parc.joblib'))
    r1_parc = load(os.path.join(base_dir_myelinmeeg_mri, 'derivatives', 'secondlevel', 'JBA31', 'ses-01', 'anat',
                                subj + '_ses-1_R1map_parc.joblib'))
    r2s_parc = load(os.path.join(base_dir_myelinmeeg_mri, 'derivatives', 'secondlevel', 'JBA31', 'ses-01', 'anat',
                                 subj + '_ses-1_R2smap_parc.joblib'))
    mt_parc = load(os.path.join(base_dir_myelinmeeg_mri, 'derivatives', 'secondlevel', 'JBA31', 'ses-01', 'anat',
                                subj + '_ses-1_MTsat_parc.joblib'))
    r1_diff = load(os.path.join(base_dir_myelinmeeg_mri,'derivatives','secondlevel','JBA31','ses-01','anat', subj + '_ses-1_R1map_parc_diff.joblib'))
    r2s_diff = load(os.path.join(base_dir_myelinmeeg_mri,'derivatives','secondlevel','JBA31','ses-01','anat', subj + '_ses-1_R2smap_parc_diff.joblib'))
    mt_diff = load(os.path.join(base_dir_myelinmeeg_mri,'derivatives','secondlevel','JBA31','ses-01','anat', subj + '_ses-1_MTsat_parc_diff.joblib'))
    r1_slope = load(os.path.join(base_dir_myelinmeeg_mri,'derivatives','secondlevel','JBA31','ses-01','anat', subj + '_ses-1_R1map_parc_slope.joblib'))
    r2s_slope = load(os.path.join(base_dir_myelinmeeg_mri,'derivatives','secondlevel','JBA31','ses-01','anat', subj + '_ses-1_R2smap_parc_slope.joblib'))
    mt_slope = load(os.path.join(base_dir_myelinmeeg_mri,'derivatives','secondlevel','JBA31','ses-01','anat', subj + '_ses-1_MTsat_parc_slope.joblib'))

    # mns condition
    times = np.load('myelinmeeg_mns_times_dwsmpl.npy')

    # find peaks for all regions
    pks = {reg: pk_latencies_amplitudes(val[np.newaxis, :], [.2, .8], times, 'neg')[0][1]
    if ~np.isnan(val).any() else np.nan
           for reg, val in data_mns.items()}
    if pks[region_groups['S1_right']] == 0:
        print('Peak is average for subj ' + subj)
        data_mns_avg = np.mean([val for val in data_mns.values() if ~np.isnan(val).any()], axis=0)
        pk = pk_latencies_amplitudes(data_mns_avg[np.newaxis, :], [.2, .8], times, 'neg')[0][1]
    elif np.isnan(pks[region_groups['S1_right']]):
        print('Peak is average for subj ' + subj)
        data_mns_avg = np.mean([val for val in data_mns.values() if ~np.isnan(val).any()], axis=0)
        pk = pk_latencies_amplitudes(data_mns_avg[np.newaxis, :], [.2, .8], times, 'neg')[0][1]
    else:
        pk = pks[region_groups['S1_right']]


    todataframe = []
    todataframe.append(['S1_right', subj, 'myelinmeeg', '7T', age_myelinmeeg[subj],
                        pk,
                        r1_parc[region_groups['S1_right']][2], r1_parc[region_groups['S1_right']][1],
                        r1_parc[region_groups['S1_right']][0],
                        r2s_parc[region_groups['S1_right']][1], r2s_parc[region_groups['S1_right']][0],
                        r2s_parc[region_groups['S1_right']][2],
                        mt_parc[region_groups['S1_right']][2], mt_parc[region_groups['S1_right']][1],
                        mt_parc[region_groups['S1_right']][0],
                        r1_diff[region_groups['S1_right']], r1_slope[region_groups['S1_right']],
                        r2s_diff[region_groups['S1_right']], r2s_slope[region_groups['S1_right']],
                        mt_diff[region_groups['S1_right']], mt_slope[region_groups['S1_right']],

                        myelinmeeg_tha_vol_massp['rh'][subj], myelinmeeg_tha_myR1_massp['rh'][subj],
                        myelinmeeg_tha_myR2s_massp['rh'][subj], myelinmeeg_tha_myMT_massp['rh'][subj],
                        myelinmeeg_b1_tha_massp['rh'][subj],

                        myelinmeeg_lgn_vol_massp['rh'][subj], myelinmeeg_lgn_myR1_massp['rh'][subj],
                        myelinmeeg_lgn_myR2s_massp['rh'][subj], myelinmeeg_lgn_myMT_massp['rh'][subj],
                        myelinmeeg_b1_lgn_massp['rh'][subj],

                        myelinmeeg_mgn_vol_massp['rh'][subj], myelinmeeg_mgn_myR1_massp['rh'][subj],
                        myelinmeeg_mgn_myR2s_massp['rh'][subj], myelinmeeg_mgn_myMT_massp['rh'][subj],
                        myelinmeeg_b1_mgn_massp['rh'][subj],

                        brain_vol_myelinmeeg[subj], skull_thickness_myelinmeeg[subj]])

    df = pd.concat([df, pd.DataFrame(np.array(todataframe), columns=column_list)])

# DELAY
for i_subj, subj in enumerate(ids_delay):
    data_aud = load(os.path.join(base_dir_delay, 'derivatives', 'aud_source', subj, 'meg',
                                 subj + '_task-aud_char_subtr_fs_parc.joblib'))
    data_vis = load(os.path.join(base_dir_delay, 'derivatives', 'vis_source', subj, 'meg',
                                 subj + '_task-vis_char_subtr_fs_parc.joblib'))
    r1_parc = load(os.path.join(base_dir_delay, 'derivatives', 'secondlevel', 'JBA31', 'anat',
                                subj + '_R1map_parc.joblib'))
    r2s_parc = load(os.path.join(base_dir_delay, 'derivatives', 'secondlevel', 'JBA31', 'anat',
                                 subj + '_R2smap_parc.joblib'))
    mt_parc = load(os.path.join(base_dir_delay, 'derivatives', 'secondlevel', 'JBA31', 'anat',
                                subj + '_MTsat_parc.joblib'))
    r1_diff = load(os.path.join(base_dir_delay, 'derivatives', 'secondlevel', 'JBA31', 'anat',
                                subj + '_R1map_parc_diff.joblib'))
    r2s_diff = load(os.path.join(base_dir_delay, 'derivatives', 'secondlevel', 'JBA31', 'anat',
                                 subj + '_R2smap_parc_diff.joblib'))
    mt_diff = load(os.path.join(base_dir_delay, 'derivatives', 'secondlevel', 'JBA31','anat',
                                subj + '_MTsat_parc_diff.joblib'))
    r1_slope = load(os.path.join(base_dir_delay, 'derivatives', 'secondlevel', 'JBA31', 'anat',
                                subj + '_R1map_parc_slope.joblib'))
    r2s_slope = load(os.path.join(base_dir_delay, 'derivatives', 'secondlevel', 'JBA31', 'anat',
                                 subj + '_R2smap_parc_slope.joblib'))
    mt_slope = load(os.path.join(base_dir_delay, 'derivatives', 'secondlevel', 'JBA31','anat',
                                subj + '_MTsat_parc_slope.joblib'))

    # auditory condition
    times = np.load('delay_aud_times_dwsmpl.npy')
    pks = {reg: pk_latencies_amplitudes(val[np.newaxis, :], [.2, .8], times, 'neg')[0][1]
    if ~np.isnan(val).any() else np.nan
           for reg, val in data_aud.items()}
    if np.nanmean([pks[reg] for reg in np.hstack(A1_name) if pks[reg] > 0]) == 0:
        print('Peak is average for subj ' + subj)
        data_aud_avg = np.mean([val for val in data_aud.values() if ~np.isnan(val).any()], axis=0)
        pk = pk_latencies_amplitudes(data_aud_avg[np.newaxis, :], [.2, .8], times, 'neg')[0][1]
    else:
        pk = np.nanmean([pks[reg] for reg in np.hstack(A1_name) if pks[reg] > 0])
    pk_aud = pk

    # visual condition
    times = np.load('delay_vis_times_dwsmpl.npy')
    pks = {reg: pk_latencies_amplitudes(val[np.newaxis, :], [.2, .8], times, 'neg')[0][1]
    if ~np.isnan(val).any() else np.nan
           for reg, val in data_vis.items()}
    if np.nanmean([pks[reg] for reg in np.hstack(V1_name) if pks[reg] > 0]) == 0:
        print('Peak is average for subj ' + subj)
        data_vis_avg = np.mean([val for val in data_vis.values() if ~np.isnan(val).any()], axis=0)
        pk = pk_latencies_amplitudes(data_vis_avg[np.newaxis, :], [.2, .8], times, 'neg')[0][1]
    else:
        pk = np.nanmean([pks[reg] for reg in np.hstack(V1_name) if pks[reg] > 0])
    pk_vis = pk

    tha_vol_tmp = np.mean([delay_tha_vol_massp['lh'][subj], delay_tha_vol_massp['rh'][subj]])
    tha_R1_tmp = np.mean([delay_tha_myR1_massp['lh'][subj], delay_tha_myR1_massp['rh'][subj]])
    tha_R2s_tmp = np.mean([delay_tha_myR2s_massp['lh'][subj], delay_tha_myR2s_massp['rh'][subj]])
    tha_MT_tmp = np.mean([delay_tha_myMT_massp['lh'][subj], delay_tha_myMT_massp['rh'][subj]])
    tha_B1_tmp = np.mean([delay_b1_tha_massp['lh'][subj], delay_b1_tha_massp['rh'][subj]])

    lgn_vol_tmp = np.mean([delay_lgn_vol_massp['lh'][subj], delay_lgn_vol_massp['rh'][subj]])
    lgn_R1_tmp = np.mean([delay_lgn_myR1_massp['lh'][subj], delay_lgn_myR1_massp['rh'][subj]])
    lgn_R2s_tmp = np.mean([delay_lgn_myR2s_massp['lh'][subj], delay_lgn_myR2s_massp['rh'][subj]])
    lgn_MT_tmp = np.mean([delay_lgn_myMT_massp['lh'][subj], delay_lgn_myMT_massp['rh'][subj]])
    lgn_B1_tmp = np.mean([delay_b1_lgn_massp['lh'][subj], delay_b1_lgn_massp['rh'][subj]])

    mgn_vol_tmp = np.mean([delay_mgn_vol_massp['lh'][subj], delay_mgn_vol_massp['rh'][subj]])
    mgn_R1_tmp = np.mean([delay_mgn_myR1_massp['lh'][subj], delay_mgn_myR1_massp['rh'][subj]])
    mgn_R2s_tmp = np.mean([delay_mgn_myR2s_massp['lh'][subj], delay_mgn_myR2s_massp['rh'][subj]])
    mgn_MT_tmp = np.mean([delay_mgn_myMT_massp['lh'][subj], delay_mgn_myMT_massp['rh'][subj]])
    mgn_B1_tmp = np.mean([delay_b1_mgn_massp['lh'][subj], delay_b1_mgn_massp['rh'][subj]])

    todataframe = []
    todataframe.append(['A1_both', subj, 'delay', '3T', age_delay[subj],
                        pk_aud,
                        np.nanmean([r1_parc[reg] for reg in np.hstack(A1_name)], axis=0)[1],
                        np.nanmean([r1_parc[reg] for reg in np.hstack(A1_name)], axis=0)[0],
                        np.nanmean([r1_parc[reg] for reg in np.hstack(A1_name)], axis=0)[2],
                        np.nanmean([r2s_parc[reg] for reg in np.hstack(A1_name)], axis=0)[1],
                        np.nanmean([r2s_parc[reg] for reg in np.hstack(A1_name)], axis=0)[3],
                        np.nanmean([r2s_parc[reg] for reg in np.hstack(A1_name)], axis=0)[2],
                        np.nanmean([mt_parc[reg] for reg in np.hstack(A1_name)], axis=0)[1],
                        np.nanmean([mt_parc[reg] for reg in np.hstack(A1_name)], axis=0)[0],
                        np.nanmean([mt_parc[reg] for reg in np.hstack(A1_name)], axis=0)[2],
                        np.nanmean([r1_diff[reg] for reg in np.hstack(A1_name)], axis=0),
                        np.nanmean([r1_slope[reg] for reg in np.hstack(A1_name)], axis=0),
                        np.nanmean([r2s_diff[reg] for reg in np.hstack(A1_name)], axis=0),
                        np.nanmean([r2s_slope[reg] for reg in np.hstack(A1_name)], axis=0),
                        np.nanmean([mt_diff[reg] for reg in np.hstack(A1_name)], axis=0),
                        np.nanmean([mt_slope[reg] for reg in np.hstack(A1_name)], axis=0),
                        tha_vol_tmp, tha_R1_tmp, tha_R2s_tmp, tha_MT_tmp, tha_B1_tmp,
                        lgn_vol_tmp, lgn_R1_tmp, lgn_R2s_tmp, lgn_MT_tmp, lgn_B1_tmp,
                        mgn_vol_tmp, mgn_R1_tmp, mgn_R2s_tmp, mgn_MT_tmp, mgn_B1_tmp,

                        brain_vol_delay[subj], skull_thickness_delay[subj]])
    todataframe.append(['V1_both', subj, 'delay', '3T', age_delay[subj],
                        pk_vis,
                        np.nanmean([r1_parc[reg] for reg in np.hstack(V1_name)], axis=0)[1],
                        np.nanmean([r1_parc[reg] for reg in np.hstack(V1_name)], axis=0)[0],
                        np.nanmean([r1_parc[reg] for reg in np.hstack(V1_name)], axis=0)[2],
                        np.nanmean([r2s_parc[reg] for reg in np.hstack(V1_name)], axis=0)[1],
                        np.nanmean([r2s_parc[reg] for reg in np.hstack(V1_name)], axis=0)[3],
                        np.nanmean([r2s_parc[reg] for reg in np.hstack(V1_name)], axis=0)[2],
                        np.nanmean([mt_parc[reg] for reg in np.hstack(V1_name)], axis=0)[1],
                        np.nanmean([mt_parc[reg] for reg in np.hstack(V1_name)], axis=0)[0],
                        np.nanmean([mt_parc[reg] for reg in np.hstack(V1_name)], axis=0)[2],
                        np.nanmean([r1_diff[reg] for reg in np.hstack(V1_name)], axis=0),
                        np.nanmean([r1_slope[reg] for reg in np.hstack(V1_name)], axis=0),
                        np.nanmean([r2s_diff[reg] for reg in np.hstack(V1_name)], axis=0),
                        np.nanmean([r2s_slope[reg] for reg in np.hstack(V1_name)], axis=0),
                        np.nanmean([mt_diff[reg] for reg in np.hstack(V1_name)], axis=0),
                        np.nanmean([mt_slope[reg] for reg in np.hstack(V1_name)], axis=0),
                        tha_vol_tmp, tha_R1_tmp, tha_R2s_tmp, tha_MT_tmp, tha_B1_tmp,
                        lgn_vol_tmp, lgn_R1_tmp, lgn_R2s_tmp, lgn_MT_tmp, lgn_B1_tmp,
                        mgn_vol_tmp, mgn_R1_tmp, mgn_R2s_tmp, mgn_MT_tmp, mgn_B1_tmp,

                        brain_vol_delay[subj], skull_thickness_delay[subj]])

    df = pd.concat([df, pd.DataFrame(np.array(todataframe), columns=column_list)])

df.to_csv(os.path.join(os.getcwd(), 'stats', 'parc_JBA31_latency.csv'), encoding='utf-8', index=False,
          header=column_list)
