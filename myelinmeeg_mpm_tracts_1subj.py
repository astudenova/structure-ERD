"""
Native-space registration of white matter atlases and extraction of regional
quantitative MRI metrics.

For each atlas (JHU and XTRACT from fsl), regional quantitative MRI metrics are extracted from
the subject's skull-stripped maps:
    - R1map
    - R2smap
    - MTsat

Outputs:
    derivatives/JHU/<subj>/anat/
        R1_skullstripped.nii.gz
        registered_reference.nii.gz
        registered_atlas_native.nii.gz
        R1map_regional_values.csv
        R2smap_regional_values.csv
        MTsat_regional_values.csv

    derivatives/XTRACT/<subj>/anat/
        registered_atlas_native.nii.gz
        R1map_regional_values.csv
        R2smap_regional_values.csv
        MTsat_regional_values.csv

Dependencies:
    - JHU and XTRACT atlas files
    - FSL-compatible atlas label XML files
"""

import os
import sys
import ants
import pandas as pd
import numpy as np
from tools_general import load_json

DIRS = load_json('dirs_files.json',os.getcwd())
base_dir = DIRS['myelinmeeg_base_dir']
atlas_dir = DIRS['atlas_dir'] # fsl 6.0.7.13
mpms = ['R1map','R2smap','MTsat']

def parse_atlas_xml(xml_path):
    import xml.etree.ElementTree as ET
    tree = ET.parse(xml_path)
    root = tree.getroot()
    label_dict = {}
    for label in root.findall(".//data/label"):
        index = int(label.attrib["index"])
        name = label.text.strip()
        label_dict[index] = name
    return label_dict


def one_subj(subj, base_dir,atlas_dir):
    reference_path = os.path.join(atlas_dir, 'JHU', 'JHU-ICBM-FA-1mm.nii.gz')
    target_path = os.path.join(base_dir,'derivatives','mpm',subj,'ses-01','anat',subj+'_ses-01_R1map.nii')
    mask_path = os.path.join(base_dir,'derivatives','mpm_fs_1mm',subj,'ses-01','anat','skull','skullstrip_mask.nii')
    output_dir = os.path.join(base_dir,'derivatives','JHU',subj,'ses-01','anat')
    os.makedirs(output_dir, exist_ok=True)
    reference_img = ants.image_read(reference_path)

    target_img = ants.image_read(target_path)
    mask_img = ants.image_read(mask_path)

    # Apply mask
    target_brain = ants.mask_image(target_img,mask_img)
    ants.image_write(target_brain,os.path.join(output_dir, "R1_skullstripped.nii.gz"))
    moving_mask = ants.threshold_image(reference_img, 0, 1e10, 1, 0)

    reg = ants.registration(
        fixed=target_brain,
        moving=reference_img,
        mask=mask_img,
        moving_mask=moving_mask,
        type_of_transform='SyN',
        grad_step=0.15,
        reg_iterations=(50, 90, 50),
        aff_iterations=(10000, 10000, 10000, 10),
        aff_shrink_factors=(6, 4, 2, 1),
        aff_smoothing_sigmas=(3, 2, 1, 0),
        syn_metric='cc',
        syn_sampling=4,
        aff_metric="mattes",
        use_legacy_histogram_matching=False,
        singleprecision=True,
        verbose=True
    )

    # Registered reference MRI
    registered_reference = reg["warpedmovout"]

    ants.image_write(
        registered_reference,
        os.path.join(output_dir, "registered_reference.nii.gz")
    )

    for atlas in ['JHU','XTRACT']:
        output_dir = os.path.join(base_dir,'derivatives',atlas,subj,'ses-01','anat')
        os.makedirs(output_dir, exist_ok=True)
        if atlas == 'JHU':
            atlas_path = os.path.join(atlas_dir, 'JHU', 'JHU-ICBM-labels-1mm.nii.gz')
            labels_names_file = os.path.join(atlas_dir, 'JHU-labels.xml')
        else:
            atlas_path = os.path.join(atlas_dir, 'XTRACT', 'xtract-tract-atlases-maxprob5-1mm.nii.gz')
            labels_names_file = os.path.join(atlas_dir, 'XTRACT.xml')
        atlas_img = ants.image_read(atlas_path)
        registered_atlas = ants.apply_transforms(
            fixed=target_brain,
            moving=atlas_img,
            transformlist=reg["fwdtransforms"],
            interpolator="genericLabel"
        )
        ants.image_write(registered_atlas, os.path.join(output_dir, "registered_atlas_native.nii.gz"))

        for mpm in mpms:
            target_path = os.path.join(base_dir, 'derivatives', 'mpm', subj,'ses-01', 'anat', subj + '_ses-01_'+mpm+'.nii')
            target_img = ants.image_read(target_path)
            target_brain = ants.mask_image(target_img, mask_img)
            target_array = target_brain.numpy()
            atlas_array = registered_atlas.numpy()
            mask_array = mask_img.numpy()

            # Get unique atlas labels
            labels_names = parse_atlas_xml(labels_names_file)
            labels = np.unique(atlas_array)
            if atlas=='JHU':
                labels = labels[labels > 0]
                labels = labels[1:]
            if atlas == 'XTRACT':
                labels = labels[labels > 0]
                labels = labels[:-1]

            results = []
            for label in labels:
                region_mask = ((atlas_array == label) & (mask_array > 0))
                values = target_array[region_mask]
                results.append({
                    "Label_name": labels_names[int(label)],
                    "Label": int(label),
                    "Voxel_Count": len(values),
                    "Mean": np.mean(values),
                })
            df = pd.DataFrame(results)

            # Save CSV
            csv_output = os.path.join(output_dir,mpm+"_regional_values.csv")
            df.to_csv(csv_output, index=False)

if __name__ == "__main__":
    iid = sys.argv[1]
    print(iid)
    subj = 'sub-0' + iid[2:-1]
    one_subj(subj, base_dir, atlas_dir)