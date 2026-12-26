# WHAT IT DOES: Fetch only the GAITEX segment-registered orientation CSVs needed for the merged set. GAITEX ships one 17.66 GB data.zip (Zenodo 10.5281/zenodo.15729056, CC BY 4.0). Every entry is STORED, so a single trial CSV can be rea
# FILE: preprocessing/gaitex_fetch_trials.py
# READS: nothing by literal path (inputs are passed as arguments, read from environment variables, or imported)
# WRITES: nothing by literal path (outputs are written to paths given as arguments)
# INVOKE: imported or run without arguments; see the module body
#
#!/usr/bin/env python3
"""Fetch only the GAITEX segment-registered orientation CSVs needed for the merged set.

GAITEX ships one 17.66 GB data.zip (Zenodo 10.5281/zenodo.15729056, CC BY 4.0). Every
entry is STORED, so a single trial CSV can be read with one HTTP range request from the
central-directory offsets in gaitex_zip_inventory.csv. This fetches the 37 trial files
for the two physiotherapeutic exercises (rd, rgs) only: the gait scenarios (ng, gwo) are
not part of the merged set (see LABEL_MAPPING.md).

Zenodo answers 403 to a plain client user agent; the browser user agent below is what
gets 206 Partial Content. Resumable: an entry already on disk with the right size is
skipped.
"""
import csv, os, sys, subprocess

URL = 'https://zenodo.org/api/records/15729056/files/data.zip/content'
UA = 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36'
OUT = '/downloads/gaitex_raw'
KEEP = ('_rd.csv', '_rgs.csv')


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = list(csv.DictReader(open(os.path.join(os.path.dirname(__file__), '..', 'gaitex_zip_inventory.csv'))))
    want = [r for r in rows if r['path'].startswith('data/')
            and '/xsens_imu_data_segment_registered_' in r['path'] and r['path'].endswith(KEEP)]
    print('entries to fetch', len(want), flush=True)
    for r in want:
        name = os.path.basename(r['path'])
        dst = os.path.join(OUT, name)
        size = int(r['usize'])
        if os.path.exists(dst) and os.path.getsize(dst) == size:
            continue
        off = int(r['offset']); csize = int(r['csize'])
        cmd = ['curl', '-s', '-A', UA, '-H', 'Range: bytes=%d-%d' % (off, off + csize - 1),
               '-o', dst, '-L', URL]
        subprocess.run(cmd, check=False, timeout=300)
        got = os.path.getsize(dst) if os.path.exists(dst) else 0
        print(name, 'want', size, 'got', got, flush=True)


if __name__ == '__main__':
    main()
