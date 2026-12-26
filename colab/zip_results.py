"""Zip a results folder: python zip_results.py <folder> <zip>. Copes with paths over 260 characters."""
import os
import sys
import zipfile

folder, target = os.path.abspath(sys.argv[1]), sys.argv[2]
root = "\\\\?\\" + folder if os.name == "nt" else folder
n = 0
with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as zf:
    for base, _, files in os.walk(root):
        for name in files:
            full = os.path.join(base, name)
            zf.write(full, os.path.relpath(full, root).replace(os.sep, "/"))
            n += 1
print(f"{n} files in {target}")
