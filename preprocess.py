import os
import glob
import nibabel as nib
import numpy as np
import json
import argparse
from tqdm import tqdm
from nilearn.image import resample_img
from scipy.interpolate import interp1d
from concurrent.futures import ProcessPoolExecutor, as_completed

def process_single_subject(bold_path, output_root, space, task, window_size, target_res, args):
    """Worker function to process BOLD runs with spatial and temporal resampling."""
    try:
        # 1. BIDS Identification
        parts = bold_path.split(os.sep)
        sub_id = [p for p in parts if p.startswith("sub-")][0]
        ses_id = [p for p in parts if p.startswith("ses-")]
        ses_id = ses_id[0] if ses_id else "ses-01"

        # 2. Load and Initial Spatial Resample
        img = nib.load(bold_path)
        original_tr = float(img.header.get_zooms()[-1])
        target_tr = 2.0  # Standardized TR for the Spectral Pivot
        
        affine = img.affine
        current_vox_size = np.sqrt(np.sum(affine[:3, :3]**2, axis=0))
        new_affine = affine.copy()
        for i in range(3):
            new_affine[:3, i] = new_affine[:3, i] * (target_res[i] / current_vox_size[i])

        # Spatial Resampling via Nilearn
        img_resampled = resample_img(
            img, 
            target_affine=new_affine, 
            interpolation='continuous', 
            copy_header=True,
            force_resample=True
        )
        
        # Get data for temporal interpolation
        # Shape: [X, Y, Z, T]
        data_spatial = img_resampled.get_fdata(dtype=np.float32)
        total_time_seconds = data_spatial.shape[-1] * original_tr
        
        # Define New Time Grid
        native_times = np.arange(data_spatial.shape[-1]) * original_tr
        # We ensure we stay within the actual recorded duration to avoid extrapolation noise
        new_vols = int(total_time_seconds // target_tr)
        new_times = np.arange(new_vols) * target_tr
        new_times = new_times[new_times <= native_times[-1]]

        # 3. Temporal Resampling (Linear Interpolation across the last axis)
        # This fixes the "Static Brain" by ensuring frames represent unique timepoints
        f_interp = interp1d(native_times, data_spatial, axis=-1, kind='linear', fill_value="extrapolate")
        data = f_interp(new_times).astype(np.float32)
        
        total_frames = data.shape[-1]

        # 4. Normalization
        if args.normalize:
            # Voxel-wise Z-score across time to preserve temporal variance
            mean = np.mean(data, axis=-1, keepdims=True)
            std = np.std(data, axis=-1, keepdims=True)
            data = (data - mean) / (std + 1e-8)
        elif args.percentile:
            p_low, p_high = np.quantile(data, 0.005), np.quantile(data, 0.995)
            data = np.clip((data - p_low) / (p_high - p_low + 1e-8), 0.0, 1.0)

        # 5. Folder Setup and Chunking
        sub_output_dir = os.path.join(output_root, sub_id, ses_id, "func")
        os.makedirs(sub_output_dir, exist_ok=True)

        manifest = []
        chunk_idx = 0
        # window_size=16 now consistently means 32 seconds of data
        for start in range(0, total_frames - window_size + 1, window_size):
            chunk_data = data[..., start : start + window_size]
            
            # Save chunk with standardized header
            chunk_nii = nib.Nifti1Image(chunk_data, affine=new_affine)
            chunk_nii.header.set_zooms((*target_res, target_tr))
            
            chunk_filename = f"{sub_id}_{ses_id}_chunk-{chunk_idx}.nii.gz"
            nib.save(chunk_nii, os.path.join(sub_output_dir, chunk_filename))
            
            manifest.append({
                "file": os.path.join(sub_id, ses_id, "func", chunk_filename),
                "tr": target_tr, 
                "start_tr": start,
                "original_tr": original_tr,
                "window_size": window_size
            })
            chunk_idx += 1

        # Save metadata for this subject
        with open(os.path.join(sub_output_dir, "metadata.json"), "w") as f:
            json.dump(manifest, f, indent=4)
            
        return sub_id, True
    except Exception as e:
        import traceback
        return bold_path, False, str(traceback.format_exc())

def preprocess_fmri_parallel(input_root, output_root, space, task, window, target_res, workers, args):
    target_pattern = f"space-{space}_desc-preproc_bold.nii.gz"
    bold_files = glob.glob(os.path.join(input_root, "**", f"*{target_pattern}"), recursive=True)
    
    if not bold_files:
        print(f"Error: No files matching {target_pattern} found in {input_root}.")
        return

    print(f"-> Starting Preprocessing: {len(bold_files)} runs")
    print(f"-> Target: {target_res}mm resolution, 2.0s TR, {window} frame windows")
    
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(process_single_subject, f, output_root, space, task, window, target_res, args) 
            for f in bold_files
        ]
        
        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing Subjects"):
            result = future.result()
            if not result[1]:
                print(f"\n[!] Error processing {result[0]}:\n{result[2]}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parallel Spatio-Temporal Slicer")
    parser.add_argument("--input", required=True, help="Path to BIDS derivatives (fMRIPrep)")
    parser.add_argument("--output", required=True, help="Output directory for chunks")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--normalize", action="store_true")
    parser.add_argument("--percentile", action="store_true")
    
    # Defaults
    parser.set_defaults(percentile=True)
    args = parser.parse_args()
    
    # Launch
    preprocess_fmri_parallel(
        input_root=args.input, 
        output_root=args.output, 
        space="T1w", 
        task="rest", 
        window=args.window, 
        target_res=(2.0, 2.0, 2.0), 
        workers=args.workers, 
        args=args
    )