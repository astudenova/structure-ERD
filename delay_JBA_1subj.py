"""
Surface-based parcellation pipeline for multimodal MRI and MEG data.

Key steps
---------
1. Load Julich Brain Atlas in fsaverage space using Siibra
2. Map fsaverage surface data to atlas parcels
3. Aggregate MRI-derived maps per parcel
4. Aggregate MEG source-space envelopes per parcel
5. Compute parcel-wise morphometric metrics (thickness, area, GM)
6. Project atlas labels to subject-native surface space
7. Compute SWM-based parcel statistics
8. Save results as joblib dictionaries

Inputs
------
- MRI surface maps (fsaverage-aligned or native-morphed):
    derivatives/secondlevel/avg_mpm/anat/
- MEG source envelopes:
    derivatives/<cond>_source/<subj>/meg/
- Freesurfer reconstructions:
    derivatives/mprage/<subj>/freesurfer/
- SWM maps:
    derivatives/mpm_ev_surf/<subj>/anat/
- Julich Brain Atlas (via Siibra)

Outputs
-------
All outputs are stored as Python joblib dictionaries:

- MRI parcellations:
    *_R1map_parc.joblib, *_R2smap_parc.joblib, *_MTsat_parc.joblib
- MRI derivative parcellations:
    *_parc_diff.joblib, *_parc_slope.joblib
- MEG parcellations:
    *_avg_env_fs_parc.joblib, *_avg_env_subtr_fs_parc.joblib
- Morphometric parcellations:
    *_thick_parc.joblib, *_gm_parc.joblib
- SWM parcellations:
    *_R1map_parc_swm.joblib, etc.

"""

import os
import sys
import mne
import nibabel
import numpy as np
import siibra
from joblib import dump
from tools_general import load_json

DIRS = load_json('dirs_files.json', os.getcwd())
base_dir = DIRS["delay_base_dir"]
jba_dir = os.path.join(DIRS["jba_dir"],'fsaverage_surface')

julich_mpm = siibra.get_map(space="FREESURFER_FSAVERAGE", parcellation="julich 3.1", maptype="labelled")
mapimg = julich_mpm.fetch(variant='pial')
mapimg_lh = julich_mpm.fetch(variant='pial',fragment='left')
mapimg_rh = julich_mpm.fetch(variant='pial',fragment='right')
label_names = {j:i for i, j in zip(julich_mpm.labels, julich_mpm.regions)}
n_verts = 327684
n_vert_8k = 8196
n_verts_hemi = 163842
n_vert_hemi_8k = 4098

subjects_dir = DIRS["subjects_dir_fs"]
subject = 'fsaverage'
_oct = '6'
src = mne.setup_source_space(subject, spacing='oct6', subjects_dir=subjects_dir, add_dist=False, n_jobs=10)

def surf_to_parc_mri(subj, base_dir):
    mpm_dir = os.path.join(base_dir, 'derivatives', 'secondlevel', 'avg_mpm',  'anat')

    # read mpms
    mpms = ["R1map", "R2smap", "MTsat"]
    for mpm in mpms:
        filename = os.path.join(mpm_dir, mpm + '_' + subj + '_fa_components_selected_sm.npy')
        fa_comps_sel = np.load(filename)

        mpm_parc = {}
        for label_name, label_idx in label_names.items():
            mpm_parc.update(
                {label_name: np.nanmean(fa_comps_sel[:,:n_verts_hemi][:, np.where(mapimg_lh['labels'] == label_idx)[0]], axis=1)})
            mpm_parc.update(
                {label_name[:-4]+'right': np.nanmean(fa_comps_sel[:,n_verts_hemi:][:, np.where(mapimg_rh['labels'] == label_idx)[0]], axis=1)})

        filename = os.path.join(base_dir,'derivatives','secondlevel','JBA31','anat', subj + '_'+mpm+'_parc.joblib')
        dump(mpm_parc,filename)


def surf_to_parc_meg(subj, base_dir, cond, subtr=False):
    megdata_dir = os.path.join(base_dir, 'derivatives', cond+'_source', subj, 'meg')

    # collaps meg data to parcels
    if subtr:
        stc_env_fs_avg = np.load(os.path.join(megdata_dir, subj + '_task-' + cond + '_avg_env_subtr_fs.npy'))
    else:
        stc_env_fs_avg = np.load(os.path.join(megdata_dir, subj + '_task-'+cond+'_avg_env_fs.npy'))

    # parcellate
    stc_env_fs_avg_parc = {}
    for label_name, label_idx in label_names.items():

        stc_env_fs_avg_parc.update({label_name:np.nanmean(stc_env_fs_avg[np.where(mapimg_lh['labels'][src[0]['vertno']]==label_idx)[0],:], axis=0)})
        stc_env_fs_avg_parc.update({label_name[:-4]+'right':np.nanmean(stc_env_fs_avg[np.where(mapimg_rh['labels'][src[1]['vertno']]==label_idx)[0]+n_vert_hemi_8k,:], axis=0)})

    if subtr:
        dump(stc_env_fs_avg_parc,os.path.join(megdata_dir, subj + '_task-'+cond+'_char_subtr_fs_parc.joblib'))
    else:
        dump(stc_env_fs_avg_parc,
             os.path.join(megdata_dir, subj + '_task-' + cond + '_char_fs_parc.joblib'))


def surf_to_parc_mri_cc(subj, base_dir, subject=subject, subjects_dir=subjects_dir):
    mpm_dir = os.path.join(base_dir, 'derivatives', 'mpm_ev_surf', subj, 'anat')
    parcellation = dict(name='JulichBrain_3.1', abb='jba')
    labels_jba = mne.read_labels_from_annot(subject=subject,
                                            subjects_dir=subjects_dir,
                                            parc=parcellation['name'])
    regions = ['CorpusCallosumMask-lh','CorpusCallosumMask-rh']
    labels_verts = [label.vertices  if label.hemi=='lh' else label.vertices+n_verts_hemi for label in labels_jba if label.name in regions]
    # read mpms
    mpms = ["R1map", "R2smap", "MTsat"]
    for mpm in mpms:
        filename = os.path.join(mpm_dir, subj +'_' +mpm + '_mid_surface.npy')
        mpm_val = np.load(filename)
        mpm_cc = [mpm_val[labels_verts[0]].mean(),mpm_val[labels_verts[1]].mean()]
        filename = os.path.join(base_dir,'derivatives','secondlevel','JBA31','anat', subj + '_'+mpm+'_cc.joblib')
        dump(mpm_cc,filename)


def surf_to_parc_mri_der(subj, base_dir):
    mpm_dir = os.path.join(base_dir, 'derivatives', 'secondlevel', 'avg_mpm',  'anat')

    # read mpms
    mpms = ["R1map", "R2smap", "MTsat"]
    ids = load_json('delay_ids.json', os.getcwd())
    for mpm in mpms:
        filename = os.path.join(mpm_dir, mpm + '_diff_white_pial.npy')
        data_alldepths_diff = np.load(filename)[np.where(np.array(ids)==subj)[0][0]]
        filename = os.path.join(mpm_dir, mpm + '_slope_white_pial.npy')
        data_alldepths_slope = np.load(filename)[np.where(np.array(ids)==subj)[0][0]]

        mpm_parc = {}
        for label_name, label_idx in label_names.items():
            mpm_parc.update(
                {label_name: np.nanmean(data_alldepths_diff[:n_verts_hemi][np.where(mapimg_lh['labels'] == label_idx)[0]])})
            mpm_parc.update(
                {label_name[:-4]+'right': np.nanmean(data_alldepths_diff[n_verts_hemi:][np.where(mapimg_rh['labels'] == label_idx)[0]])})

        filename = os.path.join(base_dir,'derivatives','secondlevel','JBA31','anat', subj + '_'+mpm+'_parc_diff.joblib')
        dump(mpm_parc,filename)

        mpm_parc = {}
        for label_name, label_idx in label_names.items():
            mpm_parc.update(
                {label_name: np.nanmean(data_alldepths_slope[:n_verts_hemi][np.where(mapimg_lh['labels'] == label_idx)[0]])})
            mpm_parc.update(
                {label_name[:-4]+'right': np.nanmean(data_alldepths_slope[n_verts_hemi:][np.where(mapimg_rh['labels'] == label_idx)[0]])})

        filename = os.path.join(base_dir,'derivatives','secondlevel','JBA31','anat', subj + '_'+mpm+'_parc_slope.joblib')
        dump(mpm_parc,filename)


def create_jba_in_native(subj, base_dir,jba_dir):

    mri_dir = os.path.join(base_dir, 'derivatives', 'mprage', subj)
    os.environ['SUBJECTS_DIR'] = mri_dir
    os.system('echo $SUBJECTS_DIR')

    for hemi in ['lh','rh']:
        # Resample to native
        os.system(
            f"mri_surf2surf --srcsubject fsaverage --trgsubject freesurfer --hemi {hemi} --sval {jba_dir}{hemi}.JulichBrainAtlas_3.1.label.mgh --tval {mri_dir}/freesurfer/label/{hemi}.JBA_native.label.mgh"
        )


def labels_mgh_to_annot(subj, base_dir):
    from nibabel.freesurfer.io import write_annot
    mri_dir = os.path.join(base_dir, 'derivatives', 'mprage', subj)
    rng = np.random.default_rng(0)
    id2name = {int(label_idx): label_name for label_name, label_idx in label_names.items()}
    for hemi in ['lh','rh']:
        label_path = f"{mri_dir}/freesurfer/label/{hemi}.JBA_native.label.mgh"
        label = nibabel.load(label_path).get_fdata()[:,0,0]
        n_vertices = label.shape[0]
        label = np.rint(label).astype(np.int64)

        # Unique parcel IDs -> contiguous indices into the color table
        ids = np.unique(label)
        if 0 not in ids:  # make sure an "unknown" entry exists
            ids = np.insert(ids, 0, 0)
        idx = np.searchsorted(ids, label)  # per-vertex row index in ctab

        # Names and unique colors (R, G, B, T)
        names, ctab, used = [], [], set()
        for pid in ids:
            names.append(id2name.get(int(pid), f"parcel_{pid}"))
            rgb = tuple(rng.integers(30, 226, size=3).tolist())
            while rgb in used:
                rgb = tuple(rng.integers(30, 226, size=3).tolist())
            used.add(rgb)
            ctab.append([*rgb, 0])
        ctab = np.array(ctab, dtype=np.int64)

        out_path = f"{mri_dir}/freesurfer/label/{hemi}.JBA_native.annot"
        write_annot(out_path, idx, ctab, names, fill_ctab=True)
        print(f"{hemi}: {n_vertices} vertices, {len(ids)} entries -> {out_path}")


def surf_to_parc_mri_gm(subj, base_dir):
    mri_dir = os.path.join(base_dir, 'derivatives','mprage',subj, 'freesurfer')

    hemis = ['lh','rh']
    thick_parc = {}
    gm_parc = {}
    for hemi in hemis:
        # Load area + thickness
        area = nibabel.freesurfer.read_morph_data(f"{mri_dir}/surf/{hemi}.area")
        thickness = nibabel.freesurfer.read_morph_data(f"{mri_dir}/surf/{hemi}.thickness")
        # load native parcellation
        img = nibabel.load(f"{mri_dir}/label/{hemi}.JBA_native.label.mgh")
        labels = img.get_fdata()[:,0,0]
        labels_int = np.rint(labels).astype(np.int32)

        if hemi == 'lh':
            for label_name, label_idx in label_names.items():
                thick_label = thickness[np.where(labels_int==label_idx)[0]]
                area_label = area[np.where(labels_int == label_idx)[0]]
                thick_parc.update({label_name:np.mean(thick_label)})
                gm_parc.update({label_name:np.sum(thick_label*area_label)})
        else:
            for label_name, label_idx in label_names.items():
                thick_label = thickness[np.where(labels_int==label_idx)[0]]
                area_label = area[np.where(labels_int == label_idx)[0]]
                thick_parc.update({label_name[:-4]+'right':np.mean(thick_label)})
                gm_parc.update({label_name[:-4]+'right':np.sum(thick_label*area_label)})

    filename = os.path.join(base_dir, 'derivatives', 'secondlevel', 'JBA31', 'anat', subj + '_thick_parc.joblib')
    dump(thick_parc, filename)
    filename = os.path.join(base_dir, 'derivatives', 'secondlevel', 'JBA31', 'anat', subj + '_gm_parc.joblib')
    dump(gm_parc, filename)


def surf_to_parc_swm(subj, base_dir):
    ev_dir = os.path.join(base_dir, 'derivatives', 'mpm_ev_surf', subj, 'anat')

    # read mpms
    mpms = ["R1map", "R2smap", "MTsat"]
    for mpm in mpms:

        # read mpm
        hemi = 'lh'
        img = nibabel.load(os.path.join(ev_dir, f'{hemi}.{subj}_{mpm}_swm_sm_fsaverage_sm.mgh'))
        mask = nibabel.load(os.path.join(ev_dir, f'{hemi}.{subj}_B1map_layer5_sm_fsaverage_sm.mgh'))
        data_lh = np.array(img.get_fdata())[:, 0, 0]
        if mpm == 'R1map':
            mask_lh = np.array(mask.get_fdata())[:, 0, 0] > 60
            data_lh = np.array([data_lh[vert] if mask_lh[vert] else np.nan for vert in range(len(data_lh))])
        hemi = 'rh'
        img = nibabel.load(os.path.join(ev_dir, f'{hemi}.{subj}_{mpm}_swm_sm_fsaverage_sm.mgh'))
        mask = nibabel.load(os.path.join(ev_dir, f'{hemi}.{subj}_B1map_layer5_sm_fsaverage_sm.mgh'))
        data_rh = np.array(img.get_fdata())[:, 0, 0]
        if mpm == 'R1map':
            mask_rh = np.array(mask.get_fdata())[:, 0, 0] > 60
            data_rh = np.array([data_rh[vert] if mask_rh[vert] else np.nan for vert in range(len(data_rh))])

        data = np.hstack([data_lh, data_rh])

        mpm_parc = {}
        for label_name, label_idx in label_names.items():
            mpm_parc.update(
                {label_name: np.nanmean(data[:n_verts_hemi][np.where(mapimg_lh['labels'] == label_idx)[0]])})
            mpm_parc.update(
                {label_name[:-4]+'right': np.nanmean(data[n_verts_hemi:][np.where(mapimg_rh['labels'] == label_idx)[0]])})

        filename = os.path.join(base_dir,'derivatives','secondlevel','JBA31','anat', subj + '_'+mpm+'_parc_swm.joblib')
        dump(mpm_parc,filename)


def surf_to_parc_meg_erp(subj, base_dir, cond):
    megdata_dir = os.path.join(base_dir, 'derivatives', cond+'_source', subj, 'meg')

    # collaps meg data to parcels
    stc_erp_fs_avg = np.load(os.path.join(megdata_dir, subj + '_task-'+cond+'_avg_erp_fs.npy'))

    # parcellate
    stc_erp_fs_avg_parc = {}
    for label_name, label_idx in label_names.items():

        stc_erp_fs_avg_parc.update({label_name:np.nanmean(stc_erp_fs_avg[np.where(mapimg_lh['labels'][src[0]['vertno']]==label_idx)[0],:], axis=0)})
        stc_erp_fs_avg_parc.update({label_name[:-4]+'right':np.nanmean(stc_erp_fs_avg[np.where(mapimg_rh['labels'][src[1]['vertno']]==label_idx)[0]+n_vert_hemi_8k,:], axis=0)})

    dump(stc_erp_fs_avg_parc,
             os.path.join(megdata_dir, subj + '_task-' + cond + '_char_fs_parc.joblib'))

if __name__ == '__main__':
    subj = sys.argv[1]
    print(subj)
    # surf_to_parc_mri(subj, base_dir)
    # surf_to_parc_mri_der(subj, base_dir)

    # surf_to_parc_meg(subj, base_dir, cond='aud', subtr=True)
    # surf_to_parc_meg(subj, base_dir, cond='vis', subtr=True)

    # create_jba_in_native(subj, base_dir, jba_dir)
    labels_mgh_to_annot(subj, base_dir)
    # surf_to_parc_mri_gm(subj, base_dir)
    # surf_to_parc_mri_cc(subj, base_dir)
    #
    # surf_to_parc_swm(subj, base_dir)
    #
    # surf_to_parc_meg_erp(subj, base_dir, cond='aud')
    # surf_to_parc_meg_erp(subj, base_dir, cond='vis')