"""
This script saves dataframe with region-based data for between-subject correlation.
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

# find hemi in delay
aud_hemi = [0 if np.mean(np.array(load_json(subj + '_task-aud_top_verts_native_8k.json',
                                     os.path.join(base_dir_delay, 'derivatives', 'aud_source', subj, 'meg')))
                  < 4098) else 1 for subj in ids_delay]
vis_hemi = [0 if np.mean(np.array(load_json(subj + '_task-vis_top_verts_native_8k.json',
                                     os.path.join(base_dir_delay, 'derivatives', 'vis_source', subj, 'meg')))
                  < 4098) else 1 for subj in ids_delay]
# save to file
column_list = ['region', 'subj', 'dataset', 'field', 'age', 'alpha_erd', 'alpha_pre', 'alpha_post',
             'r1_supra', 'r1_gran', 'r1_infra',
             'r2s_supra', 'r2s_gran', 'r2s_infra',
             'mt_supra', 'mt_gran', 'mt_infra',
             'gm_vol','cthick',
             'tha_massp','tha_myelinR1','tha_myelinR2s','tha_myelinMT','tha_myelinB1',
            'lgn_massp','lgn_myelinR1','lgn_myelinR2s','lgn_myelinMT','lgn_myelinB1',
            'mgn_massp','mgn_myelinR1','mgn_myelinR2s','mgn_myelinMT','mgn_myelinB1',
             'brain_vol', 'skull_thick']
df = pd.DataFrame(columns=column_list)

# MYELINMEEG
for i_subj, subj in enumerate(ids_myelinmeeg):
    data_mov = load(os.path.join(base_dir_myelinmeeg_meg, 'derivatives', 'mov_source', subj, 'ses-1', 'meg',
                                 subj + '_ses-1_task-mov_char_subtr_native_parc.joblib'))
    data_mns = load(os.path.join(base_dir_myelinmeeg_meg, 'derivatives', 'mns_source', subj, 'ses-1', 'meg',
                                 subj + '_ses-1_task-mns_char_subtr_native_parc.joblib'))
    r1_parc_mov = load(os.path.join(base_dir_myelinmeeg_meg, 'derivatives', 'mov_source', subj, 'ses-1', 'anat',
                                subj + '_ses-1_R1map_subtr_parc.joblib'))
    r2s_parc_mov = load(os.path.join(base_dir_myelinmeeg_meg, 'derivatives', 'mov_source', subj, 'ses-1', 'anat',
                                 subj + '_ses-1_R2smap_subtr_parc.joblib'))
    mt_parc_mov = load(os.path.join(base_dir_myelinmeeg_meg, 'derivatives', 'mov_source', subj, 'ses-1', 'anat',
                                subj + '_ses-1_MTsat_subtr_parc.joblib'))
    r1_parc_mns = load(os.path.join(base_dir_myelinmeeg_meg, 'derivatives', 'mns_source', subj, 'ses-1', 'anat',
                                subj + '_ses-1_R1map_subtr_parc.joblib'))
    r2s_parc_mns = load(os.path.join(base_dir_myelinmeeg_meg, 'derivatives', 'mns_source', subj, 'ses-1', 'anat',
                                 subj + '_ses-1_R2smap_subtr_parc.joblib'))
    mt_parc_mns = load(os.path.join(base_dir_myelinmeeg_meg, 'derivatives', 'mns_source', subj, 'ses-1', 'anat',
                                subj + '_ses-1_MTsat_subtr_parc.joblib'))
    gm_vol_mov, cor_thick_mov = load(os.path.join(base_dir_myelinmeeg_meg, 'derivatives', 'mov_source', subj, 'ses-1', 'anat',
                                subj + '_ses-1_gm_thick_subtr_parc.joblib'))
    gm_vol_mns, cor_thick_mns = load(os.path.join(base_dir_myelinmeeg_meg, 'derivatives', 'mns_source', subj, 'ses-1', 'anat',
                                subj + '_ses-1_gm_thick_subtr_parc.joblib'))

    # movement condition
    times = np.load('myelinmeeg_mov_times_dwsmpl.npy')
    t_baseline = time_to_samples([-2.25, -2.05], times)
    t_win = time_to_samples([-0.3, -0.1], times)
    mov_alpha_pre = data_mov[t_baseline[0]:t_baseline[1]].mean()
    mov_alpha_post = data_mov[t_win[0]:t_win[1]].mean()
    mov_alpha_erd = mov_alpha_post / mov_alpha_pre - 1

    # mns condition
    times = np.load('myelinmeeg_mns_times_dwsmpl.npy')
    t_baseline = time_to_samples([-.3, -.1], times)

    # find peaks for all regions
    pks = pk_latencies_amplitudes(data_mns[np.newaxis, :], [.2, .8], times, 'neg')[0][1]
    if pks == 0 or np.isnan(pks):
        print('Peak is not found for ' + subj)
        mns_alpha_pre = np.nan
        mns_alpha_post = np.nan
        mns_alpha_erd = np.nan
    else:
        pk = pks
        t_win = time_to_samples([pk - .1, pk + .1], times)
        mns_alpha_pre = data_mns[t_baseline[0]:t_baseline[1]].mean()
        mns_alpha_post = data_mns[t_win[0]:t_win[1]].mean()
        mns_alpha_erd = mns_alpha_post / mns_alpha_pre - 1


    todataframe = []
    todataframe.append(['M1_left', subj, 'myelinmeeg', '7T', age_myelinmeeg[subj],
                        mov_alpha_erd, mov_alpha_pre, mov_alpha_post,
                        r1_parc_mov[2], r1_parc_mov[1], r1_parc_mov[0],
                        r2s_parc_mov[1], r2s_parc_mov[0], r2s_parc_mov[2],
                        mt_parc_mov[2], mt_parc_mov[1], mt_parc_mov[0],
                        gm_vol_mov, cor_thick_mov,
                        
                        myelinmeeg_tha_vol_massp['lh'][subj],myelinmeeg_tha_myR1_massp['lh'][subj],
                        myelinmeeg_tha_myR2s_massp['lh'][subj],myelinmeeg_tha_myMT_massp['lh'][subj],
                        myelinmeeg_b1_tha_massp['lh'][subj],
                        
                        myelinmeeg_lgn_vol_massp['lh'][subj], myelinmeeg_lgn_myR1_massp['lh'][subj],
                        myelinmeeg_lgn_myR2s_massp['lh'][subj], myelinmeeg_lgn_myMT_massp['lh'][subj],
                        myelinmeeg_b1_lgn_massp['lh'][subj],

                        myelinmeeg_mgn_vol_massp['lh'][subj], myelinmeeg_mgn_myR1_massp['lh'][subj],
                        myelinmeeg_mgn_myR2s_massp['lh'][subj], myelinmeeg_mgn_myMT_massp['lh'][subj],
                        myelinmeeg_b1_mgn_massp['lh'][subj],

                        brain_vol_myelinmeeg[subj], skull_thickness_myelinmeeg[subj]])
    todataframe.append(['S1_right', subj, 'myelinmeeg', '7T', age_myelinmeeg[subj],
                        mns_alpha_erd, mns_alpha_pre, mns_alpha_post,
                        r1_parc_mns[2], r1_parc_mns[1], r1_parc_mns[0],
                        r2s_parc_mns[1], r2s_parc_mns[0], r2s_parc_mns[2],
                        mt_parc_mns[2], mt_parc_mns[1], mt_parc_mns[0],
                        gm_vol_mns, cor_thick_mns,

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
    gm_vol_aud, cor_thick_aud = load(os.path.join(base_dir_delay, 'derivatives', 'aud_source', subj, 'anat',
                                subj + '_gm_thick_subtr_parc.joblib'))
    gm_vol_vis, cor_thick_vis = load(os.path.join(base_dir_delay, 'derivatives', 'vis_source', subj, 'anat',
                                subj + '_gm_thick_subtr_parc.joblib'))

    # auditory condition
    times = np.load('delay_aud_times_dwsmpl.npy')
    t_baseline = time_to_samples([-.3, -.1], times)
    if subj=='sub-34' or subj=='sub-29':
        pks = pk_latencies_amplitudes(data_aud[np.newaxis, :], [.1, .8], times, 'neg')[0][1]
    else:
        pks = pk_latencies_amplitudes(data_aud[np.newaxis, :], [.2, .8], times, 'neg')[0][1]
    if pks == 0 or np.isnan(pks):
        print('Peak is not found for ' + subj)
        aud_alpha_pre = np.nan
        aud_alpha_post = np.nan
        aud_alpha_erd = np.nan
    else:
        pk = pks
        t_win = time_to_samples([pk - .1, pk + .1], times)
        aud_alpha_pre = data_aud[t_baseline[0]:t_baseline[1]].mean()
        aud_alpha_post = data_aud[t_win[0]:t_win[1]].mean()
        aud_alpha_erd = aud_alpha_post / aud_alpha_pre - 1

    # visual condition
    times = np.load('delay_vis_times_dwsmpl.npy')
    t_baseline = time_to_samples([-.3, -.1], times)
    if subj == 'sub-27':
        pks = pk_latencies_amplitudes(data_vis[np.newaxis, :], [.19, .8], times, 'neg')[0][1]
    else:
        pks = pk_latencies_amplitudes(data_vis[np.newaxis, :], [.2, .8], times, 'neg')[0][1]
    if pks == 0 or np.isnan(pks):
        print('Peak is not found for ' + subj)
        vis_alpha_pre = np.nan
        vis_alpha_post = np.nan
        vis_alpha_erd = np.nan
    else:
        pk = pks
        t_win = time_to_samples([pk - .1, pk + .1], times)
        vis_alpha_pre = data_vis[t_baseline[0]:t_baseline[1]].mean()
        vis_alpha_post = data_vis[t_win[0]:t_win[1]].mean()
        vis_alpha_erd = vis_alpha_post / vis_alpha_pre - 1

    tha_vol_aud_tmp = delay_tha_vol_massp['lh'][subj] if aud_hemi[i_subj] == 0 else delay_tha_vol_massp['rh'][subj]
    tha_vol_vis_tmp = delay_tha_vol_massp['lh'][subj] if vis_hemi[i_subj] == 0 else delay_tha_vol_massp['rh'][subj]
    tha_R1_aud_tmp = delay_tha_myR1_massp['lh'][subj] if aud_hemi[i_subj] == 0 else delay_tha_myR1_massp['rh'][subj]
    tha_R1_vis_tmp = delay_tha_myR1_massp['lh'][subj] if vis_hemi[i_subj] == 0 else delay_tha_myR1_massp['rh'][subj]
    tha_R2s_aud_tmp = delay_tha_myR2s_massp['lh'][subj] if aud_hemi[i_subj] == 0 else delay_tha_myR2s_massp['rh'][subj]
    tha_R2s_vis_tmp = delay_tha_myR2s_massp['lh'][subj] if vis_hemi[i_subj] == 0 else delay_tha_myR2s_massp['rh'][subj]
    tha_MT_aud_tmp = delay_tha_myMT_massp['lh'][subj] if aud_hemi[i_subj] == 0 else delay_tha_myMT_massp['rh'][subj]
    tha_MT_vis_tmp = delay_tha_myMT_massp['lh'][subj] if vis_hemi[i_subj] == 0 else delay_tha_myMT_massp['rh'][subj]
    tha_B1_aud_tmp = delay_b1_tha_massp['lh'][subj] if aud_hemi[i_subj] == 0 else delay_b1_tha_massp['rh'][subj]
    tha_B1_vis_tmp = delay_b1_tha_massp['lh'][subj] if vis_hemi[i_subj] == 0 else delay_b1_tha_massp['rh'][subj]
    
    lgn_vol_aud_tmp = delay_lgn_vol_massp['lh'][subj] if aud_hemi[i_subj] == 0 else delay_lgn_vol_massp['rh'][subj]
    lgn_vol_vis_tmp = delay_lgn_vol_massp['lh'][subj] if vis_hemi[i_subj] == 0 else delay_lgn_vol_massp['rh'][subj]
    lgn_R1_aud_tmp = delay_lgn_myR1_massp['lh'][subj] if aud_hemi[i_subj] == 0 else delay_lgn_myR1_massp['rh'][subj]
    lgn_R1_vis_tmp = delay_lgn_myR1_massp['lh'][subj] if vis_hemi[i_subj] == 0 else delay_lgn_myR1_massp['rh'][subj]
    lgn_R2s_aud_tmp = delay_lgn_myR2s_massp['lh'][subj] if aud_hemi[i_subj] == 0 else delay_lgn_myR2s_massp['rh'][subj]
    lgn_R2s_vis_tmp = delay_lgn_myR2s_massp['lh'][subj] if vis_hemi[i_subj] == 0 else delay_lgn_myR2s_massp['rh'][subj]
    lgn_MT_aud_tmp = delay_lgn_myMT_massp['lh'][subj] if aud_hemi[i_subj] == 0 else delay_lgn_myMT_massp['rh'][subj]
    lgn_MT_vis_tmp = delay_lgn_myMT_massp['lh'][subj] if vis_hemi[i_subj] == 0 else delay_lgn_myMT_massp['rh'][subj]
    lgn_B1_aud_tmp = delay_b1_lgn_massp['lh'][subj] if aud_hemi[i_subj] == 0 else delay_b1_lgn_massp['rh'][subj]
    lgn_B1_vis_tmp = delay_b1_lgn_massp['lh'][subj] if vis_hemi[i_subj] == 0 else delay_b1_lgn_massp['rh'][subj]
    
    mgn_vol_aud_tmp = delay_mgn_vol_massp['lh'][subj] if aud_hemi[i_subj] == 0 else delay_mgn_vol_massp['rh'][subj]
    mgn_vol_vis_tmp = delay_mgn_vol_massp['lh'][subj] if vis_hemi[i_subj] == 0 else delay_mgn_vol_massp['rh'][subj]
    mgn_R1_aud_tmp = delay_mgn_myR1_massp['lh'][subj] if aud_hemi[i_subj] == 0 else delay_mgn_myR1_massp['rh'][subj]
    mgn_R1_vis_tmp = delay_mgn_myR1_massp['lh'][subj] if vis_hemi[i_subj] == 0 else delay_mgn_myR1_massp['rh'][subj]
    mgn_R2s_aud_tmp = delay_mgn_myR2s_massp['lh'][subj] if aud_hemi[i_subj] == 0 else delay_mgn_myR2s_massp['rh'][subj]
    mgn_R2s_vis_tmp = delay_mgn_myR2s_massp['lh'][subj] if vis_hemi[i_subj] == 0 else delay_mgn_myR2s_massp['rh'][subj]
    mgn_MT_aud_tmp = delay_mgn_myMT_massp['lh'][subj] if aud_hemi[i_subj] == 0 else delay_mgn_myMT_massp['rh'][subj]
    mgn_MT_vis_tmp = delay_mgn_myMT_massp['lh'][subj] if vis_hemi[i_subj] == 0 else delay_mgn_myMT_massp['rh'][subj]
    mgn_B1_aud_tmp = delay_b1_mgn_massp['lh'][subj] if aud_hemi[i_subj] == 0 else delay_b1_mgn_massp['rh'][subj]
    mgn_B1_vis_tmp = delay_b1_mgn_massp['lh'][subj] if vis_hemi[i_subj] == 0 else delay_b1_mgn_massp['rh'][subj]
    
    
    todataframe = []
    todataframe.append(['A1', subj, 'delay', '3T', age_delay[subj],
                        aud_alpha_erd, aud_alpha_pre, aud_alpha_post,
                        r1_parc_aud[1], r1_parc_aud[0],r1_parc_aud[2],
                        r2s_parc_aud[1], r2s_parc_aud[3], r2s_parc_aud[2],
                        mt_parc_aud[1], mt_parc_aud[0], mt_parc_aud[2],
                        gm_vol_aud, cor_thick_aud,
                        
                        tha_vol_aud_tmp, tha_R1_aud_tmp,tha_R2s_aud_tmp,tha_MT_aud_tmp,tha_B1_aud_tmp,
                        lgn_vol_aud_tmp, lgn_R1_aud_tmp, lgn_R2s_aud_tmp, lgn_MT_aud_tmp, lgn_B1_aud_tmp,
                        mgn_vol_aud_tmp, mgn_R1_aud_tmp, mgn_R2s_aud_tmp, mgn_MT_aud_tmp, mgn_B1_aud_tmp,
                        
                        brain_vol_delay[subj], skull_thickness_delay[subj]])
    todataframe.append(['V1', subj, 'delay', '3T', age_delay[subj],
                        vis_alpha_erd, vis_alpha_pre, vis_alpha_post,
                        r1_parc_vis[1], r1_parc_vis[0], r1_parc_vis[2],
                        r2s_parc_vis[1], r2s_parc_vis[3], r2s_parc_vis[2],
                        mt_parc_vis[1], mt_parc_vis[0], mt_parc_vis[2],
                        gm_vol_vis, cor_thick_vis,

                        tha_vol_vis_tmp, tha_R1_vis_tmp, tha_R2s_vis_tmp, tha_MT_vis_tmp, tha_B1_vis_tmp,
                        lgn_vol_vis_tmp, lgn_R1_vis_tmp, lgn_R2s_vis_tmp, lgn_MT_vis_tmp, lgn_B1_vis_tmp,
                        mgn_vol_vis_tmp, mgn_R1_vis_tmp, mgn_R2s_vis_tmp, mgn_MT_vis_tmp, mgn_B1_vis_tmp,
                        
                        brain_vol_delay[subj], skull_thickness_delay[subj]])

    df = pd.concat([df, pd.DataFrame(np.array(todataframe), columns=column_list)])

df.to_csv(os.path.join(os.getcwd(), 'stats', 'parc_native_subtr.csv'), encoding='utf-8', index=False,
          header=column_list)
