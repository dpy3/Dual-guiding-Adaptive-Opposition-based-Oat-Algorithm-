
import shutil
import glob
import os

src_pattern = r"e:\postgraduate\first year\DAOA\Engineering applications and UAV\figures_strict\*.png"
dst_dir = r"e:\postgraduate\first year\DAOA\manuscript_results_pack\02_figures_core"

if not os.path.exists(dst_dir):
    os.makedirs(dst_dir)

files = glob.glob(src_pattern)
print(f"Found {len(files)} files to copy.")
for f in files:
    try:
        shutil.copy(f, dst_dir)
        print(f"Copied {os.path.basename(f)}")
    except Exception as e:
        print(f"Error copying {f}: {e}")
