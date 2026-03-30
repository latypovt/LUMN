import os
import glob
import random
import json


class fMRIManifestDataset:
    def __init__(self, npy_root, split_ratio=0.8, seed=42):
        self.npy_root = npy_root
        
        # 1. Discover all subject directories in your preprocessed folder
        all_subjects = sorted([f.path for f in os.scandir(self.npy_root) 
                             if f.is_dir() and f.name.startswith("sub-")])
        
        random.seed(seed)
        random.shuffle(all_subjects)
        
        split_idx = int(len(all_subjects) * split_ratio)
        self.train_subjects = all_subjects[:split_idx]
        self.val_subjects = all_subjects[split_idx:]

    def get_dataset(self, dataset_type='train'):
        subjects = self.train_subjects if dataset_type == 'train' else self.val_subjects
        data_dicts = []
        
        for sub_dir in subjects:
            # 2. Automatically find all metadata.json files (handles nested sessions)
            manifest_paths = glob.glob(os.path.join(sub_dir, "**", "metadata.json"), recursive=True)
            
            for manifest_path in manifest_paths:
                with open(manifest_path, 'r') as f:
                    meta = json.load(f)
                    
                # 3. Resolve the full path to each chunk relative to the manifest location
                manifest_dir = os.path.dirname(manifest_path)
                for entry in meta:
                    data_dicts.append({
                        "image": os.path.join(self.npy_root, entry["file"]),
                        "tr": entry.get("tr"),
                        "start_tr": entry.get("start_tr"),
                        "subject": os.path.basename(sub_dir),
                        "path": sub_dir
                    })
                        
        return data_dicts