import os
import pandas as pd
from tools_general import load_json


# ------------------------------------
# Preprocessing
# ------------------------------------
DIRS = load_json('dirs_files.json',os.getcwd())
base_dir = DIRS['delay_base_dir']
ids = load_json('delay_ids.json',os.getcwd())

os.system(f"python delay_preproc_mri.py")
os.system(f"python delay_preproc_meg.py")


base_dir = DIRS["myelinmeeg_base_dir"]
ids = pd.read_csv(os.path.join(base_dir, 'participants.tsv'), sep='\t')['participant_id'].to_numpy()

os.system("python myelinmeeg_preproc_mri.py")
os.system("python myelinmeeg_preproc_meg.py")

# ------------------------------------
# Saving
# ------------------------------------

os.system("python save_to_file_JBA.py")
os.system("python save_to_file_JBA_latency.py")