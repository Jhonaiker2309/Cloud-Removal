"""
Preprocess SEN12MS-CR-TS .tif files to .npy (float16) + cloud masks (uint8).
Eliminates rasterio, tifffile, s2cloudless, and process_MS from the training loop.

Usage:
    python data/preprocess_to_npy.py \
        --root ./images/SEN12MSCRTS \
        --output ./images/SEN12MSCRTS_npy \
        --workers 4 \
        --export_coverage ./util/precomputed
"""

import os
import sys
import argparse
import numpy as np
from tqdm import tqdm
from natsort import natsorted
from multiprocessing import Pool
from functools import partial

# add parent directory to path for imports
dirname = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(dirname))

from data.dataLoader import read_img, process_MS, get_cloud_map


# ROI and split definitions (mirrored from dataLoader.py)
ROI = {
    'ROIs1158': ['106'],
    'ROIs1868': ['17', '36', '56', '73', '85', '100', '114', '119', '121', '126', '127', '139', '142', '143'],
    'ROIs1970': ['20', '21', '35', '40', '57', '65', '71', '82', '83', '91', '112', '116', '119', '128', '132', '133', '135', '139', '142', '144', '149'],
    'ROIs2017': ['8', '22', '25', '32', '49', '61', '63', '69', '75', '103', '108', '115', '116', '117', '130', '140', '146'],
}

SPLITS = {}
all_ROI = [os.path.join(key, val) for key, vals in ROI.items() for val in vals]
SPLITS['test'] = [os.path.join('ROIs1868', '119'), os.path.join('ROIs1970', '139'), os.path.join('ROIs2017', '108'), os.path.join('ROIs2017', '63'), os.path.join('ROIs1158', '106'), os.path.join('ROIs1868', '73'), os.path.join('ROIs2017', '32'),
                  os.path.join('ROIs1868', '100'), os.path.join('ROIs1970', '132'), os.path.join('ROIs2017', '103'), os.path.join('ROIs1868', '142'), os.path.join('ROIs1970', '20'), os.path.join('ROIs2017', '140')]
SPLITS['val']  = [os.path.join('ROIs2017', '22'), os.path.join('ROIs1970', '65'), os.path.join('ROIs2017', '117'), os.path.join('ROIs1868', '127'), os.path.join('ROIs1868', '17')]
SPLITS['train'] = [roi for roi in all_ROI if roi not in SPLITS['val'] and roi not in SPLITS['test']]
SPLITS['all'] = SPLITS['train'] + SPLITS['test'] + SPLITS['val']

TIME_POINTS = range(30)

# set by main(), read by workers
_root_dir = None
_output_dir = None


def process_single_tif(tif_path, cloud_detector):
    """Process a single .tif file: read, compute cloud mask, apply process_MS, save as .npy."""

    rel_path = os.path.relpath(tif_path, _root_dir)
    npy_rel = os.path.splitext(rel_path)[0] + '.npy'
    npy_path = os.path.join(_output_dir, npy_rel)
    mask_path = os.path.join(_output_dir, npy_rel.replace('/S2/', '/masks/'))

    # Skip if already processed (resumability)
    if os.path.isfile(npy_path) and os.path.isfile(mask_path):
        # Load existing mask to return coverage
        mask = np.load(mask_path)
        return float(np.mean(mask))

    # 1. Read raw image
    img = read_img(tif_path)

    # 2. Cloud mask BEFORE process_MS (same logic as get_cloud_map)
    mask = get_cloud_map(img, 's2cloudless_mask', cloud_detector)

    # 3. process_MS with method 'default'
    processed = process_MS(img, 'default')

    # 4. Save
    os.makedirs(os.path.dirname(npy_path), exist_ok=True)
    os.makedirs(os.path.dirname(mask_path), exist_ok=True)
    np.save(npy_path, processed.astype(np.float16))
    np.save(mask_path, mask.astype(np.uint8))

    return float(np.mean(mask))


def worker_init():
    """Initialize per-worker cloud detector (S2PixelCloudDetector is not picklable)."""
    global _cloud_detector
    from s2cloudless import S2PixelCloudDetector
    _cloud_detector = S2PixelCloudDetector(threshold=0.4, all_bands=True, average_over=4, dilation_size=2)


def worker_process(tif_path):
    """Worker function that uses the per-process cloud detector."""
    global _cloud_detector
    return process_single_tif(tif_path, _cloud_detector)


def collect_tif_paths(root_dir):
    """Collect all S2 .tif file paths, organized by patch for coverage export."""
    # Returns: list of (roi_key, roi_num, patch_idx, list_of_30_tif_paths)
    patches = []
    for roi_dir, rois in ROI.items():
        for roi in rois:
            roi_path = os.path.join(root_dir, roi_dir, roi)
            if not os.path.isdir(roi_path):
                continue

            # Collect paths per timepoint
            path_s2_t = []
            for tdx in TIME_POINTS:
                s2_dir = os.path.join(roi_path, 'S2', str(tdx))
                if not os.path.isdir(s2_dir):
                    path_s2_t.append([])
                    continue
                files = natsorted([
                    os.path.join(s2_dir, f)
                    for f in os.listdir(s2_dir)
                    if os.path.isfile(os.path.join(s2_dir, f)) and '.tif' in f
                ])
                path_s2_t.append(files)

            if not path_s2_t or not path_s2_t[0]:
                continue

            n_patches = len(path_s2_t[0])
            for pdx in range(n_patches):
                tif_paths_30 = [path_s2_t[tdx][pdx] for tdx in TIME_POINTS]
                patches.append((roi_dir, roi, pdx, tif_paths_30))

    return patches


def get_split_for_roi(roi_dir, roi):
    """Determine which split a ROI belongs to."""
    roi_key = os.path.join(roi_dir, roi)
    for split_name in ['train', 'val', 'test']:
        if roi_key in SPLITS[split_name]:
            return split_name
    return None


def export_coverage(patches, coverage_map, export_dir, input_t=3):
    """Export coverage .npy files compatible with import_data_path in the dataloader."""

    os.makedirs(export_dir, exist_ok=True)

    # Group patches by split and region
    split_data = {'train': {}, 'val': {}, 'test': {}}
    global_pdx = {'train': 0, 'val': 0, 'test': 0}

    for roi_dir, roi, pdx, tif_paths_30 in patches:
        split = get_split_for_roi(roi_dir, roi)
        if split is None:
            continue

        # Get coverage values for all 30 timepoints
        coverages = []
        for tif_path in tif_paths_30:
            cov = coverage_map.get(tif_path, 0.0)
            coverages.append(cov)

        idx = global_pdx[split]
        split_data[split][idx] = {'coverage': coverages}
        global_pdx[split] += 1

    # Save per-split coverage files
    for split_name, data in split_data.items():
        if not data:
            continue
        out_path = os.path.join(export_dir, f'generic_{input_t}_{split_name}_all_s2cloudless_mask.npy')
        np.save(out_path, data)
        print(f'Saved coverage for {split_name} split ({len(data)} patches) to {out_path}')


def main():
    global _root_dir, _output_dir

    parser = argparse.ArgumentParser(description='Preprocess SEN12MS-CR-TS .tif to .npy')
    parser.add_argument('--root', required=True, type=str, help='Path to SEN12MSCRTS root directory (raw .tif)')
    parser.add_argument('--output', default=None, type=str, help='Output directory for .npy files (default: <root>_npy)')
    parser.add_argument('--workers', default=4, type=int, help='Number of multiprocessing workers')
    parser.add_argument('--export_coverage', default=None, type=str, help='Path to export precomputed coverage .npy files')
    parser.add_argument('--input_t', default=3, type=int, help='Number of input time points (for coverage filename)')
    args = parser.parse_args()

    _root_dir = os.path.abspath(args.root)
    _output_dir = os.path.abspath(args.output) if args.output else _root_dir.rstrip('/') + '_npy'

    print(f'Input:  {_root_dir}')
    print(f'Output: {_output_dir}')

    print(f'Collecting .tif paths from {_root_dir} ...')
    patches = collect_tif_paths(_root_dir)
    print(f'Found {len(patches)} patches')

    # Flatten all tif paths for processing
    all_tif_paths = []
    for _, _, _, tif_paths_30 in patches:
        all_tif_paths.extend(tif_paths_30)

    total = len(all_tif_paths)
    print(f'Total .tif files to process: {total}')

    # Count already processed (check in output dir)
    def is_done(tif_path):
        rel = os.path.relpath(tif_path, _root_dir)
        npy_rel = os.path.splitext(rel)[0] + '.npy'
        return (os.path.isfile(os.path.join(_output_dir, npy_rel))
                and os.path.isfile(os.path.join(_output_dir, npy_rel.replace('/S2/', '/masks/'))))
    already_done = sum(1 for p in all_tif_paths if is_done(p))
    if already_done > 0:
        print(f'Resuming: {already_done}/{total} files already processed')

    # Process with multiprocessing pool
    coverage_map = {}
    if args.workers > 1:
        with Pool(processes=args.workers, initializer=worker_init) as pool:
            for tif_path, cov in zip(all_tif_paths,
                                      tqdm(pool.imap(worker_process, all_tif_paths), total=total, desc='Processing')):
                coverage_map[tif_path] = cov
    else:
        # Single-process mode (useful for debugging)
        worker_init()
        for tif_path in tqdm(all_tif_paths, desc='Processing'):
            cov = worker_process(tif_path)
            coverage_map[tif_path] = cov

    print(f'\nProcessing complete. {total} files processed.')

    # Export coverage if requested
    if args.export_coverage:
        print(f'\nExporting coverage to {args.export_coverage} ...')
        export_coverage(patches, coverage_map, args.export_coverage, input_t=args.input_t)

    print(f'Done. Preprocessed data saved to {_output_dir}')


if __name__ == '__main__':
    main()
