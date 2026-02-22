import os
import glob
from natsort import natsorted

# Simulation of the configuration
root_dir = "images/SEN12MSCRTS"
region = "america"
split = "train" # Let's test with train split
# Definition from dataLoader.py
ROI = {
    'ROIs1158': ['106'],
    'ROIs1868': ['17', '36', '56', '73', '85', '100', '114', '119', '121', '126', '127', '139', '142', '143'],
    'ROIs1970': ['20', '21', '35', '40', '57', '65', '71', '82', '83', '91', '112', '116', '119', '128', '132', '133', '135', '139', '142', '144', '149'],
    'ROIs2017': ['8', '22', '25', '32', '49', '61', '63', '69', '75', '103', '108', '115', '116', '117', '130', '140', '146']
}

splits = {}
# Logic for 'america' from dataLoader.py
splits['test'] = [os.path.join('ROIs1158', '106'), os.path.join('ROIs1970', '132')]
splits['val']  = [os.path.join('ROIs1970', '65')]
splits['train']= [os.path.join('ROIs1868', '36'), os.path.join('ROIs1868', '85'),
                        os.path.join('ROIs1970', '82'), os.path.join('ROIs1970', '142'),
                        os.path.join('ROIs2017', '49'), os.path.join('ROIs2017', '116')]

print(f"Checking region: {region}, split: {split}")
print(f"Root dir: {root_dir}")
print(f"Splits for {split}: {splits[split]}")

found_rois = 0
modalities = ["S1", "S2"]
time_points = range(30)

for roi_dir, rois in ROI.items():
    for roi in rois:
        roi_rel_path = os.path.join(roi_dir, roi)
        roi_path = os.path.join(root_dir, roi_dir, roi)
        
        in_split = roi_rel_path in splits[split]
        is_dir = os.path.isdir(roi_path)
        
        if in_split:
            print(f"Checking ROI in split: {roi_rel_path} -> Path: {roi_path}, Exists: {is_dir}")
            
            if not is_dir:
                print(f"  [WARNING] ROI directory not found: {roi_path}")
                continue
            
            found_rois += 1
            
            # Check time points for S2
            for tdx in time_points:
                path_s2_complete = os.path.join(roi_path, modalities[1], str(tdx))
                if os.path.isdir(path_s2_complete):
                    files = os.listdir(path_s2_complete)
                    tif_files = [f for f in files if ".tif" in f]
                    print(f"  Timepoint {tdx}: Found {len(tif_files)} .tif files in {path_s2_complete}")
                    if len(tif_files) > 0:
                        print(f"    Sample file: {tif_files[0]}")
                        break # Only show one timepoint per ROI to avoid spam
                else:
                    #print(f"  Timepoint {tdx}: Directory not found {path_s2_complete}")
                    pass
        else:
            # print(f"Skipping ROI not in split: {roi_rel_path}")
            pass

print(f"Total ROIs found and processed for split '{split}': {found_rois}")
