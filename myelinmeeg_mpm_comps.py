"""
Group-level analysis of cortical microstructural MRI markers sampled across
equivolumetric cortical layers.

Main processing steps
---------------------
1. Compute group-average maps across subjects and cortical depths.
2. Estimate medial-wall vertices from low-variance PCA components.
3. Generate mid-cortical and depth-averaged surface maps.
4. Perform Factor Analysis on depth profiles of R1, R2*, and MTsat.
5. Select and save biologically interpretable FA components.
6. Project FA components into individual subject space.
7. Smooth and downsample FA component maps.
8. Compute white–pial differences and depth-profile slopes.
9. Generate cortical surface visualizations.

Input data
----------
- Subject-level equivolumetric surfaces
- Quantitative MRI measures:
    * R1map
    * R2smap
    * MTsat
    * B1map
    * Parameter error maps
- fsaverage cortical surface templates.

Output
------
Results are written to:

    derivatives/secondlevel/avg_mpm/ses-01/anat/

including:
- Group-average cortical maps.
- Medial-wall masks.
- Factor Analysis models and component maps.
- Individual subject FA projections.
- White–pial difference maps.
- Cortical depth slope estimates.
"""

import os
import mne
import nibabel
import numpy as np
import pandas as pd
from joblib import dump
from matplotlib import pyplot as plt
from mne import spatial_tris_adjacency
from scipy.sparse import csgraph
from scipy.stats import pearsonr
from sklearn.decomposition import FactorAnalysis, PCA
from tools_general import load_pickle, save_pickle, load_json
from tools_plotting import plot_brain_views, plot_brain_views_with_parc, custom_colormap
from tools_signal import find_slope

DIRS = load_json('dirs_files.json',os.getcwd())
base_dir = DIRS["myelinmeeg_base_dir"]
base_dir_meg = os.path.join(DIRS["myelinmeeg_base_dir_meg"],'preproc/')
ids = pd.read_csv(os.path.join(base_dir, 'participants.tsv'), sep='\t')['participant_id'].to_numpy()
n_verts = 327684
n_verts_hemi = 163842


def compute_GA(ids, base_dir):
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'secondlevel', 'avg_mpm', 'ses-01', 'anat')
    derivatives_dir_fig = os.path.join(derivatives_dir, 'figures')

    if not os.path.exists(derivatives_dir):
        os.makedirs(derivatives_dir)
    if not os.path.exists(derivatives_dir_fig):
        os.makedirs(derivatives_dir_fig)

    mpms = ["R1map", "R2smap", "MTsat", "B1map","PD_param_error","MTsat_param_error","R1_param_error"]
    depths = [
        "layer0", "layer1", "layer2", "layer3", "layer4",
        "layer5", "layer6", "layer7", "layer8", "layer9", "layer10"
    ]

    for impm, mpm in enumerate(mpms):
        if mpm not in ["B1map","PD_param_error","MTsat_param_error","R1_param_error"]:
            data_alldepths = []
            for depth in depths:
                data_allsubj = []
                for i_subj, subj in enumerate(ids):
                    ev_dir = os.path.join(base_dir, 'derivatives', 'mp2rage_ev_surf', subj, 'ses-01', 'anat')
                    # read mpm
                    hemi = 'lh'
                    img = nibabel.load(os.path.join(ev_dir, f'{hemi}.{subj}_ses-01_{mpm}_{depth}_sm_fsaverage_sm.mgh'))
                    mask = nibabel.load(os.path.join(ev_dir, f'{hemi}.{subj}_ses-01_B1map_layer5_sm_fsaverage_sm.mgh'))
                    data_lh = np.array(img.get_fdata())[:, 0, 0]
                    if mpm == 'R1map':
                        mask_lh = np.array(mask.get_fdata())[:, 0, 0] > 60
                        data_lh = np.array([data_lh[vert] if mask_lh[vert] else np.nan for vert in range(len(data_lh))])
                    hemi = 'rh'
                    img = nibabel.load(os.path.join(ev_dir, f'{hemi}.{subj}_ses-01_{mpm}_{depth}_sm_fsaverage_sm.mgh'))
                    mask = nibabel.load(os.path.join(ev_dir, f'{hemi}.{subj}_ses-01_B1map_layer5_sm_fsaverage_sm.mgh'))
                    data_rh = np.array(img.get_fdata())[:, 0, 0]
                    if mpm == 'R1map':
                        mask_rh = np.array(mask.get_fdata())[:, 0, 0] > 60
                        data_rh = np.array([data_rh[vert] if mask_rh[vert] else np.nan for vert in range(len(data_rh))])

                    data = np.hstack([data_lh, data_rh])
                    data_allsubj.append(data)
                data_alldepths.append(np.nanmean(data_allsubj, axis=0))
            filename = os.path.join(derivatives_dir, mpm + '_ses-01_11depths_avg.npy')
            np.save(filename, np.array(data_alldepths))
            filename = os.path.join(derivatives_dir, mpm + '_ses-01_over_depths_avg.npy')
            np.save(filename, np.mean(data_alldepths, axis=0))
        data_allsubj = []
        for i_subj, subj in enumerate(ids):
            ev_dir = os.path.join(base_dir, 'derivatives', 'mp2rage_ev_surf', subj, 'ses-01', 'anat')
            # read mpm
            hemi = 'lh'
            img = nibabel.load(os.path.join(ev_dir, f'{hemi}.{subj}_ses-01_{mpm}_layer5_sm_fsaverage_sm.mgh'))
            data_lh = np.array(img.get_fdata())[:, 0, 0]
            hemi = 'rh'
            img = nibabel.load(os.path.join(ev_dir, f'{hemi}.{subj}_ses-01_{mpm}_layer5_sm_fsaverage_sm.mgh'))
            data_rh = np.array(img.get_fdata())[:, 0, 0]
            data = np.hstack([data_lh, data_rh])
            data_allsubj.append(data)
        filename = os.path.join(derivatives_dir, mpm + '_ses-01_middepth_avg.npy')
        np.save(filename, np.array(np.nanmean(data_allsubj, axis=0)))


def find_medial_wall(base_dir):
    import mne
    subjects_dir = DIRS["subjects_dir_fs"]
    subject = 'fsaverage'

    derivatives_dir = os.path.join(base_dir, 'derivatives', 'secondlevel', 'avg_mpm', 'ses-01', 'anat')

    X = np.load(os.path.join(derivatives_dir, 'MTsat_ses-01_11depths_avg.npy'))
    n_comp = 3
    pca = PCA(n_components=n_comp)
    X = np.array(X)
    pca.fit(X)
    vert_candidate = np.where(np.abs(pca.components_[0]) < np.percentile(np.abs(pca.components_[0]), 10))[0]
    lh_vert_candidate = vert_candidate[vert_candidate < n_verts_hemi]
    rh_vert_candidate = vert_candidate[vert_candidate >= n_verts_hemi] - n_verts_hemi

    src = mne.setup_source_space(subject, spacing='all', subjects_dir=subjects_dir, add_dist=False, n_jobs=10)
    adjacency_lh = spatial_tris_adjacency(src[0]['tris'])
    adjacency_rh = spatial_tris_adjacency(src[1]['tris'])

    # find clusters
    _, labels_lh = csgraph.connected_components(
        adjacency_lh.tocsr()[lh_vert_candidate][:, lh_vert_candidate])
    _, labels_rh = csgraph.connected_components(
        adjacency_rh.tocsr()[rh_vert_candidate][:, rh_vert_candidate])

    vert_candidate_pruned = np.concatenate(
        [lh_vert_candidate[labels_lh == np.argmax([np.sum(labels_lh == cl) for cl in np.unique(labels_lh)])],
         rh_vert_candidate[
             labels_rh == np.argmax([np.sum(labels_rh == cl) for cl in np.unique(labels_rh)])] + n_verts_hemi])

    # save
    filename = os.path.join(derivatives_dir, 'MTsat_ses-01_medial_wall_verts.npy')
    np.save(filename, vert_candidate_pruned)

    # downsample
    src = mne.setup_source_space(subject, spacing='oct6', subjects_dir=subjects_dir, add_dist=False, n_jobs=10)
    mask = np.hstack([src[0]['vertno'], src[1]['vertno'] + len(src[0]['inuse'])])
    vert_candidate_dsmp = [vert for vert in vert_candidate_pruned if vert in mask]
    vert_candidate_dsmp_8k = [np.where(mask == vert)[0][0] for vert in vert_candidate_dsmp]
    # save
    filename = os.path.join(derivatives_dir, 'MTsat_ses-01_medial_wall_verts_8k.npy')
    np.save(filename, vert_candidate_dsmp_8k)


def plot_medial_wall(base_dir):
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'secondlevel', 'avg_mpm', 'ses-01', 'anat')
    derivatives_dir_fig = os.path.join(derivatives_dir, 'figures')
    mpms = ["R1map", "R2smap", "MTsat"]
    depth = 5

    for impm, mpm in enumerate(mpms):
        mpm_data = np.load(os.path.join(derivatives_dir, mpm + '_ses-01_11depths_avg.npy'))[depth]

        medial_wall = np.load(os.path.join(derivatives_dir, 'MTsat_ses-01_medial_wall_verts.npy'))
        filename = os.path.join(derivatives_dir_fig, mpm + '_ses-01_medial_wall.png')
        plot_data = mpm_data.copy()
        if mpm == 'R1map':
            plot_data[np.isnan(plot_data)] = 10
        plot_data[medial_wall] = 10
        plot_brain_views(plot_data, filename=filename, cmap='jet', full=True)


def save_mid_surface(ids, base_dir):
    subjects_dir = DIRS["subjects_dir_fs"]
    subject = 'fsaverage'
    src = mne.setup_source_space(subject, spacing='oct6', subjects_dir=subjects_dir, add_dist=False, n_jobs=10)
    dnsm_mask = np.hstack([src[0]['vertno'], src[1]['vertno'] + len(src[0]['inuse'])])
    for subj in ids:
        ev_dir = os.path.join(base_dir, 'derivatives', 'mp2rage_ev_surf', subj, 'ses-01', 'anat')
        mpms = ["R1map", "R2smap", "MTsat"]
        depth = 'layer5'
        for mpm in mpms:
            # read mpm
            hemi = 'lh'
            img = nibabel.load(os.path.join(ev_dir, f'{hemi}.{subj}_ses-01_{mpm}_{depth}_sm_fsaverage_sm.mgh'))
            mask = nibabel.load(os.path.join(ev_dir, f'{hemi}.{subj}_ses-01_B1map_layer5_sm_fsaverage_sm.mgh'))
            data_lh = np.array(img.get_fdata())[:, 0, 0]
            if mpm == 'R1map':
                mask_lh = np.array(mask.get_fdata())[:, 0, 0] > 60
                data_lh = np.array([data_lh[vert] if mask_lh[vert] else np.nan for vert in range(len(data_lh))])
            hemi = 'rh'
            img = nibabel.load(os.path.join(ev_dir, f'{hemi}.{subj}_ses-01_{mpm}_{depth}_sm_fsaverage_sm.mgh'))
            mask = nibabel.load(os.path.join(ev_dir, f'{hemi}.{subj}_ses-01_B1map_layer5_sm_fsaverage_sm.mgh'))
            data_rh = np.array(img.get_fdata())[:, 0, 0]
            if mpm == 'R1map':
                mask_rh = np.array(mask.get_fdata())[:, 0, 0] > 60
                data_rh = np.array([data_rh[vert] if mask_rh[vert] else np.nan for vert in range(len(data_rh))])

            data = np.hstack([data_lh, data_rh])
            filename = os.path.join(ev_dir, subj +'_' +mpm + '_mid_surface.npy')
            np.save(filename, np.array(data))
            filename = os.path.join(ev_dir, subj +'_' +mpm + '_mid_surface_8k.npy')
            np.save(filename,np.array(data)[dnsm_mask])


def save_avg_surface(ids, base_dir):
    subjects_dir = DIRS["subjects_dir_fs"]
    subject = 'fsaverage'
    src = mne.setup_source_space(subject, spacing='oct6', subjects_dir=subjects_dir, add_dist=False, n_jobs=10)
    dnsm_mask = np.hstack([src[0]['vertno'], src[1]['vertno'] + len(src[0]['inuse'])])
    depths = [
        "layer0", "layer1", "layer2", "layer3", "layer4",
        "layer5", "layer6", "layer7", "layer8", "layer9", "layer10"
    ]
    mpms = ["R1map", "R2smap", "MTsat"]
    for subj in ids:
        ev_dir = os.path.join(base_dir, 'derivatives', 'mp2rage_ev_surf', subj, 'ses-01', 'anat')
        for mpm in mpms:
            data_alldepths = []
            for depth in depths:
                # read mpm
                hemi = 'lh'
                img = nibabel.load(os.path.join(ev_dir, f'{hemi}.{subj}_ses-01_{mpm}_{depth}_sm_fsaverage_sm.mgh'))
                mask = nibabel.load(os.path.join(ev_dir, f'{hemi}.{subj}_ses-01_B1map_layer5_sm_fsaverage_sm.mgh'))
                data_lh = np.array(img.get_fdata())[:, 0, 0]
                if mpm == 'R1map':
                    mask_lh = np.array(mask.get_fdata())[:, 0, 0] > 60
                    data_lh = np.array([data_lh[vert] if mask_lh[vert] else np.nan for vert in range(len(data_lh))])
                hemi = 'rh'
                img = nibabel.load(os.path.join(ev_dir, f'{hemi}.{subj}_ses-01_{mpm}_{depth}_sm_fsaverage_sm.mgh'))
                mask = nibabel.load(os.path.join(ev_dir, f'{hemi}.{subj}_ses-01_B1map_layer5_sm_fsaverage_sm.mgh'))
                data_rh = np.array(img.get_fdata())[:, 0, 0]
                if mpm == 'R1map':
                    mask_rh = np.array(mask.get_fdata())[:, 0, 0] > 60
                    data_rh = np.array([data_rh[vert] if mask_rh[vert] else np.nan for vert in range(len(data_rh))])

                data = np.hstack([data_lh, data_rh])
                data_alldepths.append(data)
            data_alldepths_avg = np.mean(data_alldepths, axis=0)
            filename = os.path.join(ev_dir, subj +'_' +mpm + '_avg_overdepth.npy')
            np.save(filename, np.array(data_alldepths_avg))
            filename = os.path.join(ev_dir, subj +'_' +mpm + '_avg_overdepth_8k.npy')
            np.save(filename,np.array(data_alldepths_avg)[dnsm_mask])


def plot_mpm_mid_surface(base_dir):
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'secondlevel', 'avg_mpm', 'ses-01', 'anat')
    mpms = ["R1map", "R2smap", "MTsat", "B1map","PD_param_error"]
    depth = 5

    # clims = {'R1map': [0.4, 0.52, 0.64], 'R2smap': [20, 29, 38], 'MTsat': [0.2, 0.33, 0.46], 'B1map':[60,100,140]}
    for impm, mpm in enumerate(mpms):
        if mpm == "B1map":
            mpm_data = np.load(os.path.join(derivatives_dir, mpm + '_ses-01_middepth_avg.npy'))
        elif mpm == "PD_param_error":
            mpm_data = np.mean([np.load(os.path.join(derivatives_dir, i + '_ses-01_middepth_avg.npy'))
                                for i in ["PD_param_error", "MTsat_param_error", "R1_param_error"]], axis=0)
            filename = os.path.join(os.getcwd(), 'plots', 'myelinmeeg_PD+R1+MTsat_param_error_ses-01_middepth.png')
        else:
            mpm_data = np.load(os.path.join(derivatives_dir, mpm + '_ses-01_11depths_avg.npy'))[depth]
            filename = os.path.join(os.getcwd(), 'plots', 'myelinmeeg_' + mpm + '_ses-01_middepth.png')

        medial_wall = np.load(os.path.join(derivatives_dir, 'MTsat_ses-01_medial_wall_verts.npy'))

        plot_data = mpm_data.copy()
        if mpm == 'R1map':
            plot_data[np.isnan(plot_data)] = np.nan
        plot_data[medial_wall] = np.nan
        plot_data_notnan = plot_data[~np.isnan(plot_data)]
        clim = dict(kind='value',
                    lims=[np.percentile(plot_data_notnan, 10), np.percentile(plot_data_notnan, 50),
                          np.percentile(plot_data_notnan, 90)])
        plot_brain_views_with_parc(plot_data, filename=filename,
                         cmap=custom_colormap(colors=['#146152', '#44803F', '#B4CF66', '#FFEC5C', '#FF5A33']),
                         full=True, clim=clim)


def plot_mpm_avg_surface(base_dir):
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'secondlevel', 'avg_mpm', 'ses-01', 'anat')
    mpms = ["R1map", "R2smap", "MTsat"]

    for impm, mpm in enumerate(mpms):
        mpm_data = np.load(os.path.join(derivatives_dir, mpm + '_ses-01_over_depths_avg.npy'))
        medial_wall = np.load(os.path.join(derivatives_dir, 'MTsat_ses-01_medial_wall_verts.npy'))
        filename = os.path.join(os.getcwd(), 'plots', 'myelinmeeg_'+mpm + '_ses-01_over_depths_avg.png')
        plot_data = mpm_data.copy()
        if mpm == 'R1map':
            plot_data[np.isnan(plot_data)] = np.nan
        plot_data[medial_wall] = np.nan
        plot_data_notnan = plot_data[~np.isnan(plot_data)]
        clim = dict(kind='value',
                    lims=[np.percentile(plot_data_notnan, 10), np.percentile(plot_data_notnan, 50),
                          np.percentile(plot_data_notnan, 90)])
        plot_brain_views_with_parc(plot_data, filename=filename,
                         cmap=custom_colormap(colors=['#146152', '#44803F', '#B4CF66', '#FFEC5C', '#FF5A33']),
                         full=True, clim=clim)


def plot_error_maps(base_dir):
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'secondlevel', 'avg_mpm', 'ses-01', 'anat')
    mpms = ["PD_param_error","MTsat_param_error","R1_param_error"]

    for impm, mpm in enumerate(mpms):
        mpm_data = np.load(os.path.join(derivatives_dir, mpm + '_ses-01_middepth_avg.npy'))
        medial_wall = np.load(os.path.join(derivatives_dir, 'MTsat_ses-01_medial_wall_verts.npy'))
        filename = os.path.join(os.getcwd(), 'plots', 'myelinmeeg_'+mpm + '_ses-01_middepth_avg.png')
        plot_data = mpm_data.copy()
        plot_data[medial_wall] = np.nan
        plot_data_notnan = plot_data[~np.isnan(plot_data)]
        clim = dict(kind='value',
                    lims=[np.percentile(plot_data_notnan, 10), np.percentile(plot_data_notnan, 50),
                          np.percentile(plot_data_notnan, 90)])
        plot_brain_views_with_parc(plot_data, filename=filename,
                         cmap=custom_colormap(colors=['#146152', '#44803F', '#B4CF66', '#FFEC5C', '#FF5A33']),
                         full=True, clim=clim)


def create_FA_comps(base_dir):
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'secondlevel', 'avg_mpm', 'ses-01', 'anat')
    derivatives_dir_fig = os.path.join(derivatives_dir, 'figures')

    mpms = ["R1map", "R2smap", "MTsat"]

    medial_wall = np.load(os.path.join(derivatives_dir, 'MTsat_ses-01_medial_wall_verts.npy'))

    for impm, mpm in enumerate(mpms):
        mpm_data = np.load(os.path.join(derivatives_dir, mpm + '_ses-01_11depths_avg.npy'))
        # make FA decomposition
        n_comp = 10
        fa = FactorAnalysis(n_components=n_comp, random_state=0, rotation='varimax')
        X = mpm_data.copy()
        X[:, medial_wall] = np.nan
        nan_mask = ~np.isnan(np.mean(X, axis=0))
        fa.fit(X[:, nan_mask].T)
        save_pickle(mpm + '_fa_fit.pkl', derivatives_dir, fa)
        # fa = load_pickle(mpm + '_fa_fit.pkl', derivatives_dir)
        fa_comps = fa.transform(X[:, nan_mask].T)
        fa_corr = np.array(
            [[pearsonr(fa_comps[:, j], mpm_data[i, nan_mask])[0] for i in range(mpm_data.shape[0])] for j in
             range(n_comp)])
        print(np.max(np.abs(fa_corr),axis=1))
        fa_comp_projection = []
        for icomp in range(n_comp):
            fa_comps_tmp = fa_comps.copy()*0
            fa_comps_tmp[:, icomp] = fa_comps[:,icomp]
            fa_proj_tmp = np.dot(fa_comps_tmp, fa.components_)+fa.mean_
            fa_comp_projection.append(np.mean(fa_proj_tmp, axis=1))
        fa_comp_projection = np.array(fa_comp_projection)

        # plot correlation
        cmap = custom_colormap(['#31688E', '#ffffff', '#35B779'])
        clim = max(np.abs(np.min(fa_corr)), np.max(fa_corr))
        fig1, ax1 = plt.subplots()
        pltcorr = ax1.imshow(fa_corr,cmap=cmap, vmin=-clim, vmax=clim)
        fig1.colorbar(pltcorr)
        ax1.set_xlabel('mpm layers')
        ax1.set_ylabel('fa components')
        ax1.set_title('Correlation between FA component and depth surface')
        plt.savefig(os.path.join(os.getcwd(),'plots', 'myelinmeeg_'+mpm + '_fa_correlation.png'))
        plt.savefig(os.path.join(os.getcwd(), 'plots', 'myelinmeeg_' + mpm + '_fa_correlation.svg'))
        plt.close()

        # plot correlation
        sel_comps = load_json('fa_selected.json', derivatives_dir)[mpm]
        fig1, ax1 = plt.subplots()
        ax1.set_prop_cycle('color', [plt.cm.viridis(i) for i in np.linspace(0, 1, 4)])
        ax1.plot(fa_corr[np.abs(sel_comps)].T*np.array([np.sign(comp) if comp!=0 else 1 for comp in sel_comps]), linewidth=3, label=np.abs(sel_comps))
        ax1.legend()
        ax1.set_xlabel('mpm layers')
        ax1.set_ylabel('correlation between FA component and mpm layer')
        plt.savefig(os.path.join(os.getcwd(), 'plots', 'myelinmeeg_'+mpm + '_fa_correlation_top.png'))
        plt.savefig(os.path.join(os.getcwd(), 'plots', 'myelinmeeg_' + mpm + '_fa_correlation_top.svg'))
        plt.close()

        # save component in full space
        FA_comp_full = mpm_data.copy()[:n_comp] * 0
        FA_comp_full[:, nan_mask] = fa_comps.T

        filename = os.path.join(derivatives_dir, mpm + '_ses-01_FA_components.npy')
        np.save(filename, FA_comp_full)

        # save projection in full space
        FA_comp_full = mpm_data.copy()[:n_comp] * 0
        FA_comp_full[:, nan_mask] = fa_comp_projection

        filename = os.path.join(derivatives_dir, mpm + '_ses-01_FA_components_projected.npy')
        np.save(filename, FA_comp_full)


def plot_FA_components(base_dir):
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'secondlevel', 'avg_mpm', 'ses-01', 'anat')
    derivatives_dir_fig = os.path.join(derivatives_dir, 'figures')
    medial_wall = np.load(os.path.join(derivatives_dir, 'MTsat_ses-01_medial_wall_verts.npy'))
    mpms = ["R1map", "R2smap", "MTsat"]

    fa_selected = load_json('fa_selected.json', derivatives_dir)

    for mpm in mpms:

        FA_comp_full = np.load(os.path.join(derivatives_dir, mpm + '_ses-01_FA_components_projected.npy'))
        for comp in fa_selected[mpm]:
            idx = np.abs(comp)
            filename = os.path.join(os.getcwd(),'plots', 'myelinmeeg_'+ mpm + '_ses-01_FA_comp_' + str(idx) + '_projected.png')
            X = FA_comp_full[idx]
            X[medial_wall] = np.nan
            X_notnan = X[~np.isnan(X)]
            clim = dict(kind='value',
                        lims=[np.percentile(X_notnan, 10), np.percentile(X_notnan, 50),
                              np.percentile(X_notnan, 90)])
            plot_brain_views_with_parc(X, filename=filename,
                                       cmap=custom_colormap(
                                           colors=['#146152', '#44803F', '#B4CF66', '#FFEC5C', '#FF5A33']),
                                       full=True, clim=clim)


def save_selected_FA_components(base_dir):
    import mne
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'secondlevel', 'avg_mpm', 'ses-01', 'anat')

    subjects_dir = DIRS["subjects_dir_fs"]
    subject = 'fsaverage'
    src = mne.setup_source_space(subject, spacing='oct6', subjects_dir=subjects_dir, add_dist=False, n_jobs=10)
    mask = np.hstack([src[0]['vertno'], src[1]['vertno'] + len(src[0]['inuse'])])

    mpms = ["R1map", "R2smap", "MTsat"]

    fa_selected = load_json('fa_selected.json', derivatives_dir)
    fa_selected_mapping = load_json('fa_selected_mapping.json', derivatives_dir)

    for mpm in mpms:
        FA_comp_full = np.load(os.path.join(derivatives_dir, mpm + '_ses-01_FA_components_projected.npy'))
        for icomp,comp in enumerate(fa_selected[mpm]):
            idx = np.abs(comp)
            filename = os.path.join(derivatives_dir, mpm + '_ses-01_FA_comp_' + fa_selected_mapping[mpm][icomp] + '.npy')
            X = FA_comp_full[idx]
            np.save(filename,X)
            filename = os.path.join(derivatives_dir, mpm + '_ses-01_FA_comp_' + fa_selected_mapping[mpm][icomp] + '_8k.npy')
            np.save(filename,X[mask])


def apply_FA_to_subj_individ(ids, base_dir):
    # in native space
    import mne
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'secondlevel', 'avg_mpm', 'ses-01', 'anat')

    mpms = ["R1map", "R2smap", "MTsat"]
    depths = [
        "layer0", "layer1", "layer2", "layer3", "layer4",
        "layer5", "layer6", "layer7", "layer8", "layer9", "layer10"
    ]
    fa_selected = load_json('fa_selected.json', derivatives_dir)
    n_comp = 10

    for mpm in mpms:
        fa = load_pickle(mpm + '_fa_fit.pkl', derivatives_dir)
        dump(fa,os.path.join(derivatives_dir,mpm + '_fa_fit.joblib'))
        for subj in ids:
            meg_forward_dir = os.path.join(base_dir_meg, subj, "ses-1", "anat")
            src = mne.read_source_spaces(os.path.join(meg_forward_dir, subj + '_ses-1-src.fif'))
            dnsm_mask = np.hstack([src[0]['vertno'], src[1]['vertno'] + len(src[0]['inuse'])])
            ev_dir = os.path.join(base_dir, 'derivatives', 'mp2rage_ev_surf', subj, 'ses-01', 'anat')
            data_alldepth = []
            for depth in depths:
                # read mpm
                hemi = 'lh'
                img = nibabel.load(os.path.join(ev_dir, f'{hemi}.{subj}_ses-01_{mpm}_{depth}_sm.mgh'))
                mask = nibabel.load(os.path.join(ev_dir, f'{hemi}.{subj}_ses-01_B1map_layer5_sm.mgh'))
                data_lh = np.array(img.get_fdata())[:, 0, 0]
                if mpm == 'R1map':
                    mask_lh = np.array(mask.get_fdata())[:, 0, 0] > 60
                    data_lh = np.array([data_lh[vert] if mask_lh[vert] else np.nan for vert in range(len(data_lh))])
                hemi = 'rh'
                img = nibabel.load(os.path.join(ev_dir, f'{hemi}.{subj}_ses-01_{mpm}_{depth}_sm.mgh'))
                mask = nibabel.load(os.path.join(ev_dir, f'{hemi}.{subj}_ses-01_B1map_layer5_sm.mgh'))
                data_rh = np.array(img.get_fdata())[:, 0, 0]
                if mpm == 'R1map':
                    mask_rh = np.array(mask.get_fdata())[:, 0, 0] > 60
                    data_rh = np.array([data_rh[vert] if mask_rh[vert] else np.nan for vert in range(len(data_rh))])

                data = np.hstack([data_lh, data_rh])
                data_alldepth.append(data)
            np.save(os.path.join(ev_dir, subj + '_ses-01_' + mpm + '_sm_all_depths.npy'),
                    np.array(data_alldepth))
            X = np.array(data_alldepth)
            nan_mask = ~np.isnan(np.mean(X, axis=0))
            fa_comps = fa.transform(X[:,nan_mask].T)
            fa_comp_projection = []
            for icomp in range(n_comp):
                fa_comps_tmp = fa_comps.copy() * 0
                fa_comps_tmp[:, icomp] = fa_comps[:, icomp]
                fa_proj_tmp = np.dot(fa_comps_tmp, fa.components_) + fa.mean_
                fa_comp_projection.append(np.mean(fa_proj_tmp, axis=1))
            fa_comp_projection = np.array(fa_comp_projection)
            FA_comp_full = X.copy()[:n_comp] * np.nan
            FA_comp_full[:, nan_mask] = fa_comp_projection
            fa_comps_sel = []
            for comp in fa_selected[mpm]:
                idx = np.abs(comp)
                fa_comps_sel.append(FA_comp_full[idx])
            filename = os.path.join(derivatives_dir, mpm + '_' + subj + '_fa_components_native_selected.npy')
            np.save(filename, np.array(fa_comps_sel))
            filename = os.path.join(derivatives_dir, mpm + '_' + subj + '_fa_components_native_selected_8k.npy')
            np.save(filename,np.array(fa_comps_sel)[:,dnsm_mask])


def apply_FA_to_subj(ids, base_dir):
    # in fsaverage space
    import mne
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'secondlevel', 'avg_mpm', 'ses-01', 'anat')
    subjects_dir = DIRS["subjects_dir_fs"]
    subject = 'fsaverage'
    src = mne.setup_source_space(subject, spacing='oct6', subjects_dir=subjects_dir, add_dist=False, n_jobs=10)
    dnsm_mask = np.hstack([src[0]['vertno'], src[1]['vertno'] + len(src[0]['inuse'])])

    mpms = ["R1map", "R2smap", "MTsat"]
    depths = [
        "layer0", "layer1", "layer2", "layer3", "layer4",
        "layer5", "layer6", "layer7", "layer8", "layer9", "layer10"
    ]
    fa_selected = load_json('fa_selected.json', derivatives_dir)
    n_comp = 10

    for mpm in mpms:
        fa = load_pickle(mpm + '_fa_fit.pkl', derivatives_dir)
        for subj in ids:
            ev_dir = os.path.join(base_dir, 'derivatives', 'mp2rage_ev_surf', subj, 'ses-01', 'anat')
            data_alldepth = []
            for depth in depths:
                # read mpm
                hemi = 'lh'
                img = nibabel.load(os.path.join(ev_dir, f'{hemi}.{subj}_ses-01_{mpm}_{depth}_sm_fsaverage_sm.mgh'))
                mask = nibabel.load(os.path.join(ev_dir, f'{hemi}.{subj}_ses-01_B1map_layer5_sm_fsaverage_sm.mgh'))
                data_lh = np.array(img.get_fdata())[:, 0, 0]
                if mpm == 'R1map':
                    mask_lh = np.array(mask.get_fdata())[:, 0, 0] > 60
                    data_lh = np.array([data_lh[vert] if mask_lh[vert] else np.nan for vert in range(len(data_lh))])
                hemi = 'rh'
                img = nibabel.load(os.path.join(ev_dir, f'{hemi}.{subj}_ses-01_{mpm}_{depth}_sm_fsaverage_sm.mgh'))
                mask = nibabel.load(os.path.join(ev_dir, f'{hemi}.{subj}_ses-01_B1map_layer5_sm_fsaverage_sm.mgh'))
                data_rh = np.array(img.get_fdata())[:, 0, 0]
                if mpm == 'R1map':
                    mask_rh = np.array(mask.get_fdata())[:, 0, 0] > 60
                    data_rh = np.array([data_rh[vert] if mask_rh[vert] else np.nan for vert in range(len(data_rh))])

                data = np.hstack([data_lh, data_rh])
                data_alldepth.append(data)
            np.save(os.path.join(ev_dir, subj + '_ses-01_' + mpm + '_sm_fsaverage_all_depths.npy'),
                    np.array(data_alldepth))
            X = np.array(data_alldepth)
            nan_mask = ~np.isnan(np.mean(X, axis=0))
            fa_comps = fa.transform(X[:,nan_mask].T)
            fa_comp_projection = []
            for icomp in range(n_comp):
                fa_comps_tmp = fa_comps.copy() * 0
                fa_comps_tmp[:, icomp] = fa_comps[:, icomp]
                fa_proj_tmp = np.dot(fa_comps_tmp, fa.components_) + fa.mean_
                fa_comp_projection.append(np.mean(fa_proj_tmp, axis=1))
            fa_comp_projection = np.array(fa_comp_projection)
            FA_comp_full = X.copy()[:n_comp] * np.nan
            FA_comp_full[:, nan_mask] = fa_comp_projection
            fa_comps_sel = []
            for comp in fa_selected[mpm]:
                idx = np.abs(comp)
                fa_comps_sel.append(FA_comp_full[idx])
            filename = os.path.join(derivatives_dir, mpm + '_' + subj + '_fa_components_selected.npy')
            np.save(filename, np.array(fa_comps_sel))
            filename = os.path.join(derivatives_dir, mpm + '_' + subj + '_fa_components_selected_8k.npy')
            np.save(filename,np.array(fa_comps_sel)[:,dnsm_mask])


def smooth_selected_components(base_dir, clean=True):

    # !! use FREESURFER env for this function
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'secondlevel', 'avg_mpm', 'ses-01', 'anat')
    subjects_dir = DIRS["subjects_dir_fs"]
    subject = 'fsaverage'
    src = mne.setup_source_space(subject, spacing='oct6', subjects_dir=subjects_dir, add_dist=False, n_jobs=10)
    dnsm_mask = np.hstack([src[0]['vertno'], src[1]['vertno'] + len(src[0]['inuse'])])

    mpms = ["R1map", "R2smap", "MTsat"]

    for mpm in mpms:
        for files in os.listdir(derivatives_dir):
            if files.startswith(mpm+"_sub") and files.endswith("ts_selected.npy"):
                file_path = os.path.join(derivatives_dir, files)
                filename, extension = os.path.splitext(files)
                fa_comps = np.load(file_path)
                fa_comps_smooth = []
                for icomp, comp in enumerate(fa_comps):
                    comp_lh = comp[:n_verts_hemi].astype(np.float32)
                    comp_rh = comp[n_verts_hemi:].astype(np.float32)
                    comp_lh_reshaped = comp_lh[:, np.newaxis, np.newaxis]
                    comp_rh_reshaped = comp_rh[:, np.newaxis, np.newaxis]
                    img_lh = nibabel.MGHImage(comp_lh_reshaped, affine=np.eye(4))
                    img_rh = nibabel.MGHImage(comp_rh_reshaped, affine=np.eye(4))
                    nibabel.save(img_lh, os.path.join(derivatives_dir,'lh.'+filename+str(icomp)+'.mgh'))
                    nibabel.save(img_rh, os.path.join(derivatives_dir,'rh.'+filename+str(icomp)+'.mgh'))

                    os.system(
                        f"mri_surf2surf --hemi lh --s fsaverage --sval {os.path.join(derivatives_dir, 'lh.'+filename+str(icomp)+'.mgh')} --tval {os.path.join(derivatives_dir, 'lh.'+filename+str(icomp)+'_sm.mgh')} --nsmooth 3"
                    )
                    os.system(
                        f"mri_surf2surf --hemi rh --s fsaverage --sval {os.path.join(derivatives_dir, 'rh.'+filename+str(icomp)+'.mgh')} --tval {os.path.join(derivatives_dir, 'rh.'+filename+str(icomp)+'_sm.mgh')} --nsmooth 3"
                    )

                    img_lh = nibabel.load(os.path.join(derivatives_dir,'lh.'+filename+str(icomp)+'_sm.mgh'))
                    img_rh = nibabel.load(os.path.join(derivatives_dir,'rh.'+filename+str(icomp)+'_sm.mgh'))
                    data_lh = np.squeeze(img_lh.get_fdata())
                    data_rh = np.squeeze(img_rh.get_fdata())
                    comp_smooth = np.concatenate([data_lh, data_rh])
                    if clean:
                        os.remove(os.path.join(derivatives_dir,'lh.'+filename+str(icomp)+'_sm.mgh'))
                        os.remove(os.path.join(derivatives_dir,'rh.'+filename+str(icomp)+'_sm.mgh'))
                    fa_comps_smooth.append(comp_smooth)
                fa_comps_smooth = np.array(fa_comps_smooth)
                new_filename = os.path.join(derivatives_dir, filename+'_sm.npy')
                np.save(new_filename, np.array(fa_comps_smooth))
                new_filename = os.path.join(derivatives_dir, filename+'_sm_8k.npy')
                np.save(new_filename, np.array(fa_comps_smooth)[:,dnsm_mask])


def plot_individual_FA_components(base_dir):
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'secondlevel', 'avg_mpm', 'ses-01', 'anat')
    derivatives_dir_fig = os.path.join(derivatives_dir, 'figures')

    mpms = ["R1map", "R2smap", "MTsat"]

    for mpm in mpms:
        for files in os.listdir(derivatives_dir):
            if files.startswith(mpm+"_sub") and files.endswith("_selected_sm_8k.npy"):
                file_path = os.path.join(derivatives_dir, files)
                filename, extension = os.path.splitext(files)
                fa_comps = np.load(file_path)
                for icomp, comp in enumerate(fa_comps):
                    comp[np.isnan(comp)] = 0
                    plot_brain_views(comp, clim=dict(kind='value',
                                                  lims=[np.percentile(comp, 15), np.percentile(comp, 50), np.percentile(comp, 85)]),
                                     filename=os.path.join(derivatives_dir_fig, filename + '_'+str(icomp)+'.png'), cmap='jet', full=False,
                                     title=filename)


def compute_diff_slope(ids, base_dir):
    derivatives_dir = os.path.join(base_dir, 'derivatives', 'secondlevel', 'avg_mpm', 'ses-01', 'anat')
    derivatives_dir_fig = os.path.join(derivatives_dir, 'figures')

    if not os.path.exists(derivatives_dir):
        os.makedirs(derivatives_dir)
    if not os.path.exists(derivatives_dir_fig):
        os.makedirs(derivatives_dir_fig)

    mpms = ["R1map", "R2smap", "MTsat", "B1map","PD_param_error","MTsat_param_error","R1_param_error"]
    depths = [
        "layer0", "layer1", "layer2", "layer3", "layer4",
        "layer5", "layer6", "layer7", "layer8", "layer9", "layer10"
    ]

    subjects_dir = DIRS["subjects_dir_fs"]
    subject = 'fsaverage'
    src = mne.setup_source_space(subject, spacing='oct6', subjects_dir=subjects_dir, add_dist=False, n_jobs=10)
    dnsm_mask = np.hstack([src[0]['vertno'], src[1]['vertno'] + len(src[0]['inuse'])])

    for impm, mpm in enumerate(mpms):
        if mpm not in ["B1map","PD_param_error","MTsat_param_error","R1_param_error"]:
            data_alldepths = []
            for depth in depths:
                data_allsubj = []
                for i_subj, subj in enumerate(ids):
                    ev_dir = os.path.join(base_dir, 'derivatives', 'mp2rage_ev_surf', subj, 'ses-01', 'anat')
                    # read mpm
                    hemi = 'lh'
                    img = nibabel.load(os.path.join(ev_dir, f'{hemi}.{subj}_ses-01_{mpm}_{depth}_sm_fsaverage_sm.mgh'))
                    mask = nibabel.load(os.path.join(ev_dir, f'{hemi}.{subj}_ses-01_B1map_layer5_sm_fsaverage_sm.mgh'))
                    data_lh = np.array(img.get_fdata())[:, 0, 0]
                    if mpm == 'R1map':
                        mask_lh = np.array(mask.get_fdata())[:, 0, 0] > 60
                        data_lh = np.array([data_lh[vert] if mask_lh[vert] else np.nan for vert in range(len(data_lh))])
                    hemi = 'rh'
                    img = nibabel.load(os.path.join(ev_dir, f'{hemi}.{subj}_ses-01_{mpm}_{depth}_sm_fsaverage_sm.mgh'))
                    mask = nibabel.load(os.path.join(ev_dir, f'{hemi}.{subj}_ses-01_B1map_layer5_sm_fsaverage_sm.mgh'))
                    data_rh = np.array(img.get_fdata())[:, 0, 0]
                    if mpm == 'R1map':
                        mask_rh = np.array(mask.get_fdata())[:, 0, 0] > 60
                        data_rh = np.array([data_rh[vert] if mask_rh[vert] else np.nan for vert in range(len(data_rh))])

                    data = np.hstack([data_lh, data_rh])
                    data_allsubj.append(data)
                data_alldepths.append(np.array(data_allsubj))
            data_alldepths = np.array(data_alldepths)
            data_alldepths_diff = data_alldepths[-1]-data_alldepths[0]
            data_alldepths_slope = np.array([[find_slope(data_alldepths[:,i_subj,v]) for v in range(n_verts)] for i_subj in range(len(ids))])

            filename = os.path.join(derivatives_dir, mpm + '_ses-01_diff_white_pial.npy')
            np.save(filename, np.array(data_alldepths_diff))
            filename = os.path.join(derivatives_dir, mpm + '_ses-01_slope_white_pial.npy')
            np.save(filename, np.array(data_alldepths_slope))

            filename = os.path.join(derivatives_dir, mpm + '_ses-01_diff_white_pial_8k.npy')
            np.save(filename, np.array(data_alldepths_diff)[:, dnsm_mask])
            filename = os.path.join(derivatives_dir, mpm + '_ses-01_slope_white_pial_8k.npy')
            np.save(filename, np.array(data_alldepths_slope)[:,dnsm_mask])


if __name__ == '__main__':
    compute_GA(ids, base_dir)
    find_medial_wall(base_dir)
    plot_medial_wall(base_dir)
    plot_mpm_mid_surface(base_dir)
    save_mid_surface(ids, base_dir)
    save_avg_surface(ids, base_dir)
    create_FA_comps(base_dir)
    # -------------------------
    # select components
    # ------------------------
    plot_FA_components(base_dir)
    save_selected_FA_components(base_dir)
    apply_FA_to_subj(ids, base_dir)
    smooth_selected_components(base_dir)
    plot_individual_FA_components(base_dir)
    compute_diff_slope(ids, base_dir)
