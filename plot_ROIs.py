"""
Generate brain-surface visualizations of Julich-Brain regions and
individual region-of-interest (ROI) vertex distributions across
participants.

The script produces two sets of plots:
1. Julich-Brain 3.1 regions
2. Individual ROI vertex distributions

Configuration and input data are obtained from JSON configuration
files and dataset-specific directories. Output figures are saved
to the `plots` directory in the current working directory.
"""
import os
import matplotlib as mpl
mpl.use("Qt5Agg")
from tools_general import load_json
from tools_plotting import plot_brain_regions, plot_brain_views
import numpy as np
import pandas as pd
import mne
mne.viz.set_3d_options(antialias=False)

cmap=mpl.cm.get_cmap('viridis')
colors = cmap(np.linspace(0,1,260))

# =====================================
# JBA
# =====================================

V1_name = ['Area hOc1 (V1, 17, CalcS) left','Area hOc1 (V1, 17, CalcS) right']
S1_name = ['Area 3b (PostCG) right']
M1_name = ['Area 4a (PreCG) left']
A1_name = [['Area Te 1.0 (HESCHL) left','Area Te 1.1 (HESCHL) left','Area Te 1.2 (HESCHL) left'],
           ['Area Te 1.0 (HESCHL) right','Area Te 1.1 (HESCHL) right','Area Te 1.2 (HESCHL) right']]

unique_regions = np.hstack([V1_name, S1_name, M1_name, A1_name[0],A1_name[1]])

DIRS = load_json('dirs_files.json',os.getcwd())
subjects_dir = DIRS["subjects_dir_fs"]
parcellation = dict(name='JulichBrain_3.1', abb='jba')
labels_jba = mne.read_labels_from_annot(subject='fsaverage',
                                        subjects_dir=subjects_dir,
                                        parc=parcellation['name'])


plot_brain_regions(np.array(unique_regions), [label for i, label in enumerate(labels_jba)],
                   os.path.join(os.getcwd(), 'plots', 'jba31_regions.png'),
                   correct_names='3.1',colors=colors[[10, 80, 150, 150, 150, 150, 150, 150, 210, 210, 210, 210],:], borders=False, surface='inflated', cortex='low_contrast')
plot_brain_regions(np.array(unique_regions), [label for i, label in enumerate(labels_jba)],
                   os.path.join(os.getcwd(), 'plots', 'jba31_regions.pdf'),
                   correct_names='3.1',colors=colors[[10, 80, 150, 150, 150, 150, 150, 150, 210, 210, 210, 210],:], borders=False, surface='inflated', cortex='low_contrast')

# =====================================
# Individual ROIs
# =====================================
DIRS = load_json('dirs_files.json',os.getcwd())
base_dir_myelinmeeg_mri = DIRS["myelinmeeg_base_dir"]
base_dir_myelinmeeg_meg = DIRS["myelinmeeg_base_dir_meg"]
base_dir_delay = DIRS["delay_base_dir"]

ids_myelinmeeg = pd.read_csv(os.path.join(base_dir_myelinmeeg_mri, 'participants.tsv'), sep='\t')[
    'participant_id'].to_numpy()
ids_delay = load_json('delay_ids.json', os.getcwd())

conds = ['mov', 'mns']
cond_names = ['motor condition', 'somatosensory condition']
for icond, cond in enumerate(conds):
    all_idx = []
    for i_subj, subj in enumerate(ids_myelinmeeg):
        idx = load_json( subj + '_ses-1_task-' + cond + '_top_verts_fsaverage_16k.json', os.path.join(base_dir_myelinmeeg_meg, 'derivatives', cond+'_source', subj, 'ses-1', 'meg'))
        idx_full = np.zeros((327684,))
        idx_full[idx] = 1
        all_idx.append(idx_full)

    plot_brain_views(np.mean(all_idx, axis=0),
                               filename=os.path.join(os.getcwd(), 'plots','myelinmeeg_'+cond+'_native_verts.png'), cmap=cmap,
                     transparent=True, full=True, surface='inflated', title='Individual ROI, '+ cond_names[icond])
    plot_brain_views(np.mean(all_idx, axis=0),
                               filename=os.path.join(os.getcwd(), 'plots','myelinmeeg_'+cond+'_native_verts.pdf'), cmap=cmap,
                     transparent=True, full=True, surface='inflated', title='Individual ROI, '+ cond_names[icond])

roi_count = {}
for cond in conds:
    all_rois = []
    for subj in ids_myelinmeeg:
        megdata_dir = os.path.join(base_dir_myelinmeeg_meg, 'derivatives', cond+'_source', subj, 'ses-1', 'meg')
        locations = load_json(subj + '_' + cond + '_ica_locs.json', megdata_dir)
        sel_loc = load_json(subj + '_' + cond + '_sel_ica.json', megdata_dir)
        all_rois.append(locations[sel_loc])
    all_rois = np.hstack(all_rois)
    unique_names = np.unique(all_rois)
    roi_count[cond] = {n:np.sum(all_rois==n) for n in unique_names}


conds = ['aud', 'vis']
cond_names = ['auditory condition', 'visual condition']
for icond, cond in enumerate(conds):
    all_idx = []
    for i_subj, subj in enumerate(ids_delay):
        idx = load_json( subj + '_task-' + cond + '_top_verts_fsaverage_16k.json', os.path.join(base_dir_delay, 'derivatives', cond+'_source', subj, 'meg'))
        idx_full = np.zeros((327684,))
        idx_full[idx] = 1
        all_idx.append(idx_full)

    plot_brain_views(np.mean(all_idx, axis=0),
                               filename=os.path.join(os.getcwd(), 'plots','delay_'+cond+'_native_verts.png'), cmap=cmap,
                     transparent=True, full=True, surface='inflated', title='Individual ROI, '+ cond_names[icond])
    plot_brain_views(np.mean(all_idx, axis=0),
                               filename=os.path.join(os.getcwd(), 'plots','delay_'+cond+'_native_verts.pdf'), cmap=cmap,
                     transparent=True, full=True, surface='inflated', title='Individual ROI, '+ cond_names[icond])


for cond in conds:
    all_rois = []
    for subj in ids_delay:
        megdata_dir = os.path.join(base_dir_delay, 'derivatives', cond + '_source', subj, 'meg')
        locations = load_json(subj + '_' + cond + '_ica_locs.json', megdata_dir)
        sel_loc = load_json(subj + '_' + cond + '_sel_ica.json', megdata_dir)
        all_rois.append(locations[sel_loc])
    all_rois = np.hstack(all_rois)
    unique_names = np.unique(all_rois)
    roi_count[cond] = {n:np.sum(all_rois==n) for n in unique_names}

print(roi_count)
