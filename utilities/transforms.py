from monai.transforms import InvertibleTransform, MapTransform
import numpy as np
import torch
from scipy.interpolate import interp1d
from monai.data import MetaTensor
import torch.nn.functional as F
from monai.utils import TraceKeys




class SpatiotemporalMaskd(MapTransform):
    def __init__(self, keys, ratio=0.5, patch_size=8):
        super().__init__(keys)
        self.ratio = ratio
        self.patch_size = patch_size

    def __call__(self, data):
        d = dict(data)
        for key in self.key_iterator(d):
            # Input: [16, 96, 96, 96] (Time, H, W, D)
            img = d[key]
            T, H, W, D = img.shape
            
            # Create a 3D spatial mask [96, 96, 96]
            mask = torch.ones((H, W, D), device=img.device)
            num_patches = int((H * W * D) / (self.patch_size**3) * self.ratio)
            
            for _ in range(num_patches):
                # Randomly zero out spatial chunks
                x, y, z = torch.randint(0, H-self.patch_size, (3,))
                mask[x:x+self.patch_size, y:y+self.patch_size, z:z+self.patch_size] = 0
            
            # Apply same spatial mask across all 16 timepoints [cite: 156]
            # This forces the model to reconstruct missing anatomy using 
            # the temporal "flicker" from other regions[cite: 705, 709].
            d[key] = img * mask.unsqueeze(0)
            d[f"{key}_mask"] = mask 
        return d

class DebugShaped(MapTransform):
    def __call__(self, data):
        for key in self.keys:
            print(f"DEBUG: Key={key}, Shape={data[key].shape}")
        return data

class TemporalNormalizeIntensityd(MapTransform):
    """
    Normalizes a 4D chunk [T, C, H, W, D] using statistics 
    calculated across the entire temporal window to prevent aliasing.
    """
    def __call__(self, data):
        d = dict(data)
        for key in self.keys:
            img = d[key] # Expected shape: [T, C, H, W, D]
            
            # Calculate stats across the whole 4D block, not per frame
            mean = img.mean()
            std = img.std()
            
            # Apply identical scaling to every TR in the sequence
            d[key] = (img - mean) / (std + 1e-8)
            
        return d
    

class StandardizeTemporalWindowd(MapTransform):
    def __init__(self, keys, target_vols=16, target_tr=1.0):
        super().__init__(keys)
        self.target_vols = target_vols
        self.target_tr = target_tr

    def __call__(self, data):
        d = data 
        native_tr = float(d.get("tr", 1.0))
        start_idx = int(d.get("start_tr", 0))

        for key in self.keys:
            img = d[key] # Expected [T, H, W, D]
            total_vols = img.shape[0]

            # 1. Calculate the required window in native time
            # e.g., to get 16s from 2s TR data, we need 8 frames
            frames_needed = max(2, int(round((self.target_vols * self.target_tr) / native_tr)))
            
            # 2. Slice safely
            end_idx = min(start_idx + frames_needed, total_vols)
            # If we are at the very end, shift the window back so we have at least 2 frames
            if (end_idx - start_idx) < 2:
                start_idx = max(0, total_vols - frames_needed)
                end_idx = total_vols
            
            chunk = img[start_idx:end_idx] # [T_chunk, H, W, D]

            # 3. Use 1D interpolation on the TIME axis
            # Move T to the last dim for F.interpolate: [Channels, Time]
            # We treat all spatial voxels as 'Channels'
            spatial_shape = chunk.shape[1:]
            # Reshape to [1, Voxels, T_chunk]
            flat_chunk = chunk.reshape(chunk.shape[0], -1).permute(1, 0).unsqueeze(0)
            
            # Interpolate only the Time dimension to 16
            resampled_flat = F.interpolate(
                flat_chunk,
                size=self.target_vols,
                mode='linear',
                align_corners=True
            )
            
            # 4. Reshape back to [16, H, W, D]
            new_tensor = resampled_flat.squeeze(0).permute(1, 0).reshape(self.target_vols, *spatial_shape)

            if isinstance(img, MetaTensor):
                d[key] = MetaTensor(new_tensor, meta=img.meta)
            else:
                d[key] = new_tensor
                
        return d



class TemporalFFTd(MapTransform, InvertibleTransform):
    def __init__(self, keys, n_frames=16):
        super().__init__(keys)
        self.n_frames = n_frames

    def __call__(self, data):
        d = dict(data)
        for key in self.keys:
            # 1. Cast to Float32 for FFT stability
            tensor = d[key].to(torch.float32) 
            
            # 2. Determine if we are looking at [C, H, W, D] or [B, C, H, W, D]
            # In MONAI transforms, it's usually [C, H, W, D] where C is Time (16)
            # We assume the Time/Spectral dimension is always the FIRST dimension (index 0)
            
            fft_data = torch.fft.rfft(tensor, dim=0, norm = "forward")  # Result shape: [9, H, W, D] (complex)
            
            # fft_data shape: [9, H, W, D] (complex)
            # 3. Concatenate Real and Imaginary along the SAME dimension
            # Result shape: [18, H, W, D]
            d[key] = torch.cat([fft_data.real, fft_data.imag], dim=0)
            
        return d

    def inverse(self, data):
        d = dict(data)
        for key in self.keys:
            # 1. Ensure Float32
            tensor = d[key].to(torch.float32)
            
            # 2. Handle 4D (single item) vs 5D (batch)
            # Logic: The spectral bins are ALWAYS the 'Channel' dimension.
            # If 4D: [18, H, W, D] -> Channel is dim 0
            # If 5D: [B, 18, H, W, D] -> Channel is dim 1
            is_batch = (tensor.ndim == 5)
            c_dim = 1 if is_batch else 0
            
            # 3. Split Spectral Bins (18 -> 9 + 9)
            num_channels = tensor.shape[c_dim]
            F = num_channels // 2
            
            # Use narrow to slice dynamically based on dim
            real_part = tensor.narrow(c_dim, 0, F)
            imag_part = tensor.narrow(c_dim, F, F)
            
            # 4. Reconstruct Complex Tensor
            complex_fft = torch.complex(real_part, imag_part)
            
            # 5. Inverse FFT back to Time (16 frames)
            # Target the same channel dimension
            recon_time = torch.fft.irfft(complex_fft, n=self.n_frames, dim=c_dim, norm = "forward")
            
            # Result: [B, 16, H, W, D] or [16, H, W, D]
            d[key] = recon_time
            
        return d
    
class RandSelect3DFrame(MapTransform):
    """
    3D Inference Mode:
    Extracts one random frame from the 4D BOLD sequence.
    Input and Target will both be [1, H, W, D].
    """
    def __call__(self, data):
        d = dict(data)
        for key in self.keys:
            # Assuming image is [T, H, W, D]
            t_dim = d[key].shape[0]
            random_idx = np.random.randint(0, t_dim)
            
            # Select the frame and keep it as [1, H, W, D]
            # This replaces the 4D tensor with a 3D one
            d[key] = d[key][random_idx:random_idx+1]
        return d



class TemporalDemeand(InvertibleTransform, MapTransform):
    def __init__(self, keys, allow_missing_keys=False):
        MapTransform.__init__(self, keys, allow_missing_keys)
        InvertibleTransform.__init__(self)

    def __call__(self, data):
        d = dict(data)
        for key in self.key_iterator(d):
            # 1. Use .clone() to ensure we don't reference a changing tensor
            tensor = d[key].clone() 
            
            # 2. Calculate the mean (Anatomy)
            t_mean = torch.mean(tensor, dim=0, keepdim=True)
            
            # 3. Store the mean in a unique key for THIS specific data point
            # This ensures 'inverse' can find it even after other transforms
            d[f"{key}_temporal_mean"] = t_mean
            
            # 4. Perform the demeaning
            d[key] = tensor - t_mean
            
        return d

    def inverse(self, data):
        d = dict(data)
        for key in self.key_iterator(d):
            mean_key = f"{key}_temporal_mean"
            
            if mean_key in d:
                # 5. Restore the original anatomy
                # If d[key] is [16, 96, 96, 96] and mean is [1, 96, 96, 96],
                # broadcasting will handle the addition correctly.
                d[key] = d[key] + d[mean_key]
                
                # Optional: Remove the mean key after use to keep dict clean
                # del d[mean_key] 
            else:
                # If this hits, your transform chain is dropping keys
                print(f"CRITICAL: {mean_key} not found during inverse!")
                
        return d



class TemporalZScored(MapTransform, InvertibleTransform):
    """
    Voxel-wise Temporal Z-score Standardization.
    Forces every voxel to have mean=0 and std=1 across the 16 frames.
    """
    def __init__(self, keys, eps=1e-8):
        super().__init__(keys)
        self.keys = keys
        self.eps = eps

    def __call__(self, data):
        d = dict(data)
        for key in self.keys:
            # Input: [16, 96, 96, 96] (T, H, W, D)
            img = d[key]
            
            # Calculate stats along the Time dimension (dim=0)
            mean = torch.mean(img, dim=0, keepdim=True)
            std = torch.std(img, dim=0, keepdim=True) + self.eps
            
            # Forward Transform: (x - mu) / sigma
            d[key] = (img - mean) / std
            
            # Store metadata for Inversion
            # These must stay in the dict to be accessible during inference/eval
            d[f"{key}_temporal_mean"] = mean
            d[f"{key}_temporal_std"] = std
            
        return d

    def inverse(self, data):
        """
        Inverse Transform: (z * sigma) + mu
        Used to revert the model's 'hallucinations' back to raw intensity.
        """
        d = dict(data)
        for key in self.keys:
            mean_key = f"{key}_temporal_mean"
            std_key = f"{key}_temporal_std"
            
            if mean_key in d and std_key in d:
                # Revert: [16, 96, 96, 96]
                d[key] = (d[key] * d[std_key]) + d[mean_key]
            else:
                print(f"Warning: Stats for {key} not found. Inverse failed.")
        return d