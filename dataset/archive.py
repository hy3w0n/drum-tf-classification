import os
import sys

URL = "https://zenodo.org/records/4958592"
HOWTO = (f"Download 29kSamplesDrumsDataset.zip from {URL} and unpack it into the folder given as --zenodo-root "
         "(see README.md).")


def stop(what):
    sys.exit(f"{what}\n{HOWTO}")


def require_files(root, sources):
    missing = [s for s in sources if not os.path.isfile(os.path.join(root, s))]
    if missing:
        stop(f"{len(missing)} of {len(sources)} source files not found under {root}, e.g. {missing[0]}")
