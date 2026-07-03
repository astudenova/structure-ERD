import nibabel
import nilearn
import siibra
import numpy as np


def map_point_to_mpm(point, maps):
    point_uncertain = siibra.Point(point, space='mni152', sigma_mm=1.)
    with siibra.QUIET:  # suppress progress output
        assignments = maps.assign(point_uncertain)
        # drop gap-map
        assignments = drop_gapmap(assignments)
        # drop subcortical
        assignments = drop_subcortical(assignments)
        if assignments.empty:
            print('no assignments')
            return ['', np.nan]
        else:
            return [assignments['region'][np.argmax(assignments['input containedness'])].name,
                    assignments['input containedness'][
                        np.argmax(assignments['input containedness'])]]


def drop_gapmap(assignments, f=None):
    idx_drop = [i for i, region in enumerate(assignments['region']) if 'GapMap' in region.name]
    if len(idx_drop)>0:
        assignments = assignments.drop(idx_drop, axis=0).reset_index(drop=True)
    if f is not None:
        f.append('drop gap-maps ' + str(len(idx_drop)))
    return assignments


def drop_subcortical(assignments, f=None):
    idx_drop = np.hstack(
        [[i for i, region in enumerate(assignments['region']) if 'cerebral nuclei' in region.ancestors],
         [i for i, region in enumerate(assignments['region']) if 'diencephalon' in region.ancestors],
         [i for i, region in enumerate(assignments['region']) if 'mesencephalon' in region.ancestors],
         [i for i, region in enumerate(assignments['region']) if 'metencephalon' in region.ancestors]])
    if len(idx_drop) > 0:
        assignments = assignments.drop(idx_drop, axis=0).reset_index(drop=True)
    if f is not None:
        f.append('drop subcortical ' + str(len(idx_drop)))
    return assignments

def drop_hipp_and_ofc(assignments, f=None):
    idx_drop = np.hstack(
        [[i for i, region in enumerate(assignments['region']) if 'olfactory cortex' in region.ancestors],
         [i for i, region in enumerate(assignments['region']) if 'hippocampal formation' in region.ancestors]])
    if len(idx_drop) > 0:
        assignments = assignments.drop(idx_drop, axis=0).reset_index(drop=True)
    if f is not None:
        f.append('drop hippocampus and ofc ' + str(len(idx_drop)))
    return assignments


def overlap_activation_to_map(roi, labels_lh_data, labels_rh_data, labels):
    lh_roi = [labels[str(int(iroi))] for iroi in np.unique(labels_lh_data[roi[0], roi[1], roi[2]])[1:]]
    lh_roi_cont = [len(np.where(labels_lh_data[roi[0], roi[1], roi[2]] == iroi)[0]) / \
                   len(labels_lh_data[roi[0], roi[1], roi[2]]) for iroi in
                   np.unique(labels_lh_data[roi[0], roi[1], roi[2]])[1:]]
    rh_roi = [labels[str(int(iroi))] for iroi in np.unique(labels_rh_data[roi[0], roi[1], roi[2]])[1:]]
    rh_roi_cont = [len(np.where(labels_rh_data[roi[0], roi[1], roi[2]] == iroi)[0]) / \
                   len(labels_rh_data[roi[0], roi[1], roi[2]]) for iroi in
                   np.unique(labels_rh_data[roi[0], roi[1], roi[2]])[1:]]
    all_roi = {'left': {iroi: lh_roi_cont[i] for i, iroi in enumerate(lh_roi)},
               'right': {iroi: rh_roi_cont[i] for i, iroi in enumerate(rh_roi)}}
    return all_roi


def map_region_to_mpm(img, labels_lh_res, labels_rh_res, labels_lh_data, labels_rh_data, labels):
    # resample to match labels
    img_res = nilearn.image.resample_img(nibabel.squeeze_image(img),
                                         target_affine=labels_lh_res.affine,
                                         target_shape=labels_lh_res.shape)
    img_data = img_res.get_fdata()
    # find voxels that are non-zero
    roi = np.where(img_data > 0)
    # find correspondence with voxels in each hemi
    all_roi = overlap_activation_to_map(roi, labels_lh_data, labels_rh_data, labels)
    # drop subcortical and gapmaps
    for hemi, rois in all_roi.items():
        upd_rois = {}
        for roi_name, roi_cont in rois.items():
            if 'Area' in roi_name or 'Basal Forebrain' in roi_name or 'Hippocampus' in roi_name:
                upd_rois.update({roi_name: roi_cont})
        all_roi.update({hemi: upd_rois})
    # find maximum containdness
    if len(list(all_roi['left'].values())) > 0 and len(list(all_roi['right'].values())) > 0:
        sel_hemi = 'left' if np.max(list(all_roi['left'].values())) > np.max(
            list(all_roi['right'].values())) else 'right'
        hemi_roi = sorted(all_roi[sel_hemi].items(), key=lambda x: x[1], reverse=True)
        return [list(hemi_roi[0])[0] + ' ' + sel_hemi, list(hemi_roi[0])[1]]
    elif len(list(all_roi['left'].values())) > 0 and len(list(all_roi['right'].values())) == 0:
        hemi_roi = sorted(all_roi['left'].items(), key=lambda x: x[1], reverse=True)
        return [list(hemi_roi[0])[0] + ' ' + 'left', list(hemi_roi[0])[1]]
    elif len(list(all_roi['left'].values())) == 0 and len(list(all_roi['right'].values())) > 0:
        hemi_roi = sorted(all_roi['right'].items(), key=lambda x: x[1], reverse=True)
        return [list(hemi_roi[0])[0] + ' ' + 'right', list(hemi_roi[0])[1]]
    else:
        print('no assignments')
        return ['', np.nan]
