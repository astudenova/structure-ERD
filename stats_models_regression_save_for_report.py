import json
import os
import pandas as pd

# ------------------------------------
# JBA
# ------------------------------------

variables = ['r1_supra', 'r1_gran', 'r1_infra',
             'r2s_supra', 'r2s_gran', 'r2s_infra',
             'mt_supra', 'mt_gran', 'mt_infra',
             'gm_vol','cthick','r1_slope','r2s_slope','mt_slope', 'r1_swm', 'r2s_swm','mt_swm', 'r1_cc', 'r2s_cc','mt_cc',
'tract_corr_v1','tract_corr_v2',
  'r1_supra_res_wm_v1', 'r1_gran_res_wm_v1', 'r1_infra_res_wm_v1','r1_supra_res_wm_v2', 'r1_gran_res_wm_v2', 'r1_infra_res_wm_v2',
             'r1_supra_res','r1_gran_res','r1_infra_res','r1_supra_res_cc','r1_gran_res_cc','r1_infra_res_cc',
             'tha_massp','tha_myelinR1','tha_myelinR2s','tha_myelinMT','lgn_massp','mgn_massp']
results = []
for variable in variables:
    filename = os.path.join(os.getcwd(),'stats','erd_'+variable+'.json')

    with open(filename, "r") as f:
        data = json.load(f)

    row = next((x for x in data if x["term"] == variable+"_adj"), None)

    if row is not None:
        beta = row["beta"]
        t_value = row["t_value"]
        p_value = row["p_value"]

        se = abs(beta / t_value)

        ci_low = beta - 1.96 * se
        ci_high = beta + 1.96 * se

        results.append({
            "file": variable,
            "beta": f"{beta:.3f}",
            "ci": f"[{ci_low:.3f}, {ci_high:.3f}]",
            "p-value": p_value
        })

df = pd.DataFrame(results)

df.to_csv(os.path.join(os.getcwd(),'stats','parc_JBA31_ERD_model_summary.csv'), encoding='utf-8', index=False)


results = []
for variable in variables:
    filename = os.path.join(os.getcwd(),'stats','post_'+variable+'.json')

    with open(filename, "r") as f:
        data = json.load(f)

    row = next((x for x in data if x["term"] == variable+"_adj"), None)

    if row is not None:
        beta = row["beta"]
        t_value = row["t_value"]
        p_value = row["p_value"]

        se = abs(beta / t_value)

        ci_low = beta - 1.96 * se
        ci_high = beta + 1.96 * se

        results.append({
            "file": variable,
            "beta": f"{beta:.3f}",
            "ci": f"[{ci_low:.3f}, {ci_high:.3f}]",
            "p-value": p_value
        })

df = pd.DataFrame(results)

df.to_csv(os.path.join(os.getcwd(),'stats','parc_JBA31_post_model_summary.csv'), encoding='utf-8', index=False)



variables = ['r1_supra', 'r1_gran', 'r1_infra',
             'r2s_supra', 'r2s_gran', 'r2s_infra',
             'mt_supra', 'mt_gran', 'mt_infra',
             'tract_corr_v1','tract_corr_v2']
results = []
for variable in variables:
    filename = os.path.join(os.getcwd(),'stats','JBA_lat_'+variable+'.json')

    with open(filename, "r") as f:
        data = json.load(f)

    row = next((x for x in data if x["term"] == variable+"_adj"), None)

    if row is not None:
        beta = row["beta"]
        t_value = row["t_value"]
        p_value = row["p_value"]

        se = abs(beta / t_value)

        ci_low = beta - 1.96 * se
        ci_high = beta + 1.96 * se

        results.append({
            "file": variable,
            "beta": f"{beta:.3f}",
            "ci": f"[{ci_low:.3f}, {ci_high:.3f}]",
            "p-value": p_value
        })

df = pd.DataFrame(results)

df.to_csv(os.path.join(os.getcwd(),'stats','parc_JBA31_lat_model_summary.csv'), encoding='utf-8', index=False)


variables = ['r1_supra', 'r1_gran', 'r1_infra',
             'r2s_supra', 'r2s_gran', 'r2s_infra',
             'mt_supra', 'mt_gran', 'mt_infra']
regions = ['A1_both','V1_both','M1_left','S1_right']
results = []
for region in regions:
    for variable in variables:
        filename = os.path.join(os.getcwd(),'stats','erd_'+variable+'_'+region+'.json')

        with open(filename, "r") as f:
            data = json.load(f)

        row = next((x for x in data if x["term"] == variable+"_adj"), None)

        if row is not None:
            beta = row["beta"]
            t_value = row["t_value"]
            p_value = row["p_value"]

            se = abs(beta / t_value)

            ci_low = beta - 1.96 * se
            ci_high = beta + 1.96 * se

            results.append({
                "file": variable,
                "reg": region,
                "beta": f"{beta:.3f}",
                "ci": f"[{ci_low:.3f}, {ci_high:.3f}]",
                "p-value": p_value
            })

df = pd.DataFrame(results)

df.to_csv(os.path.join(os.getcwd(),'stats','parc_JBA31_ERD_posthoc_summary.csv'), encoding='utf-8', index=False)



# ------------------------------
# NATIVE
# ------------------------------

variables = ['r1_supra', 'r1_gran', 'r1_infra',
             'r2s_supra', 'r2s_gran', 'r2s_infra',
             'mt_supra', 'mt_gran', 'mt_infra',
             'gm_vol','cthick',
             'tha_massp','tha_myelinR1','tha_myelinR2s','tha_myelinMT','lgn_massp','mgn_massp']

results = []
for variable in variables:
    filename = os.path.join(os.getcwd(),'stats','erd_'+variable+'_native.json')

    with open(filename, "r") as f:
        data = json.load(f)

    row = next((x for x in data if x["term"] == variable+"_adj"), None)

    if row is not None:
        beta = row["beta"]
        t_value = row["t_value"]
        p_value = row["p_value"]

        se = abs(beta / t_value)

        ci_low = beta - 1.96 * se
        ci_high = beta + 1.96 * se

        results.append({
            "file": variable,
            "beta": f"{beta:.3f}",
            "ci": f"[{ci_low:.3f}, {ci_high:.3f}]",
            "p-value": p_value
        })

df = pd.DataFrame(results)

df.to_csv(os.path.join(os.getcwd(),'stats','parc_native_ERD_model_summary.csv'), encoding='utf-8', index=False)


results = []
for variable in variables:
    filename = os.path.join(os.getcwd(),'stats','post_'+variable+'_native.json')

    with open(filename, "r") as f:
        data = json.load(f)

    row = next((x for x in data if x["term"] == variable+"_adj"), None)

    if row is not None:
        beta = row["beta"]
        t_value = row["t_value"]
        p_value = row["p_value"]

        se = abs(beta / t_value)

        ci_low = beta - 1.96 * se
        ci_high = beta + 1.96 * se

        results.append({
            "file": variable,
            "beta": f"{beta:.3f}",
            "ci": f"[{ci_low:.3f}, {ci_high:.3f}]",
            "p-value": p_value
        })

df = pd.DataFrame(results)

df.to_csv(os.path.join(os.getcwd(),'stats','parc_native_post_model_summary.csv'), encoding='utf-8', index=False)


variables = ['r1_supra', 'r1_gran', 'r1_infra',
             'r2s_supra', 'r2s_gran', 'r2s_infra',
             'mt_supra', 'mt_gran', 'mt_infra']
results = []
for variable in variables:
    filename = os.path.join(os.getcwd(),'stats','native_lat_'+variable+'.json')

    with open(filename, "r") as f:
        data = json.load(f)

    row = next((x for x in data if x["term"] == variable+"_adj"), None)

    if row is not None:
        beta = row["beta"]
        t_value = row["t_value"]
        p_value = row["p_value"]

        se = abs(beta / t_value)

        ci_low = beta - 1.96 * se
        ci_high = beta + 1.96 * se

        results.append({
            "file": variable,
            "beta": f"{beta:.3f}",
            "ci": f"[{ci_low:.3f}, {ci_high:.3f}]",
            "p-value": p_value
        })

df = pd.DataFrame(results)

df.to_csv(os.path.join(os.getcwd(),'stats','parc_native_lat_model_summary.csv'), encoding='utf-8', index=False)


variables = ['r1_supra', 'r1_gran', 'r1_infra',
             'r2s_supra', 'r2s_gran', 'r2s_infra',
             'mt_supra', 'mt_gran', 'mt_infra']
regions = ['A1','V1','M1_left','S1_right']
results = []
for region in regions:
    for variable in variables:
        filename = os.path.join(os.getcwd(),'stats','erd_'+variable+'_'+region+'_native.json')

        with open(filename, "r") as f:
            data = json.load(f)

        row = next((x for x in data if x["term"] == variable+"_adj"), None)

        if row is not None:
            beta = row["beta"]
            t_value = row["t_value"]
            p_value = row["p_value"]

            se = abs(beta / t_value)

            ci_low = beta - 1.96 * se
            ci_high = beta + 1.96 * se

            results.append({
                "file": variable,
                "reg": region,
                "beta": f"{beta:.3f}",
                "ci": f"[{ci_low:.3f}, {ci_high:.3f}]",
                "p-value": p_value
            })

df = pd.DataFrame(results)

df.to_csv(os.path.join(os.getcwd(),'stats','parc_native_ERD_posthoc_summary.csv'), encoding='utf-8', index=False)