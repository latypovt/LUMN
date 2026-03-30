import os
import json
import torch
import torch.nn as nn
from monai.networks.nets import DiffusionModelUNet, AutoencoderKL, PatchDiscriminator
from torch.nn.utils import spectral_norm
from utilities import RecurrentKLAE, PureDynamicKLAE

class DiffusionUNet:
    def __init__(self, model_dir):
        # Mandatory alignment for modality transfer
        self.params = self.load_params(model_dir, {
            "spatial_dims": 3,          # Must be 3D for BraTS volumes
            "in_channels": 96,         # 64 (Target) + 64 (Source Prior)
            "out_channels": 48,         # Predicting noise for the 64-channel target
            "channels": (128, 256, 512), # Increased capacity for modality transfer
            "num_head_channels": 64,
            "num_res_blocks": 2,
            "attention_levels": (False, False, True), # Attention at lower resolutions
            "norm_num_groups": 32,      # Standard for larger channel counts
            "dropout_cattn": 0.1,
        })
        self.model = DiffusionModelUNet(**self.params)
        self.criterion = nn.L1Loss()    # L2 is standard for noise prediction
        self.model_dir = model_dir
        os.makedirs(model_dir, exist_ok=True)

    def load_params(self, model_dir, default_params):
        params_path = os.path.join(model_dir, 'params.json')
        if os.path.exists(params_path):
            with open(params_path, 'r') as f:
                return json.load(f)
        return default_params

    def get_model_and_criterion(self):
        with open(os.path.join(self.model_dir, 'params.json'), 'w') as f:
            json.dump(self.params, f)
        return self.model, self.criterion


class AutoencoderKLModel:
    def __init__(self, model_dir):
        self.params = self.load_params(model_dir, {
            "spatial_dims": 3,
            "in_channels": 16,
            "out_channels": 16,
            "channels": (64, 128, 256), # Deeper architecture for BraTS
            "latent_channels": 128,          # Your new 64-channel standard
            "attention_levels": (False, False, True),
            "num_res_blocks": (3,3,3),
            "norm_num_groups": 32,
            "use_checkpoint": True,
            "use_flash_attention": True,    # Essential for H100 speed
        })
        self.model = AutoencoderKL(**self.params)
        self.criterion = nn.MSELoss()    # MSE loss for reconstruction 
        self.model_dir = model_dir
        os.makedirs(model_dir, exist_ok=True)

    def load_params(self, model_dir, default_params):
        params_path = os.path.join(model_dir, 'params.json')
        if os.path.exists(params_path):
            with open(params_path, 'r') as f:
                return json.load(f)
        return default_params

    def get_model_and_criterion(self):
        with open(os.path.join(self.model_dir, 'params.json'), 'w') as f:
            json.dump(self.params, f)
        return self.model, self.criterion



class RecurrentKLAEModel:
    def __init__(self, model_dir):
        # Default architecture params only. Loss weights are handled in training.
        self.params = self.load_params(model_dir, {
            "in_channels": 2,
            "out_channels": 2,
            "channels": (64, 128, 256, 512),
            "latent_channels": 192,
            "num_res_blocks": 3,
            "temporal_sequence_length": 16,
            "use_checkpoint": True,
            "rnn_type": "LSTM", # Default to GRU for stability; can be switched to LSTM if needed
        })
        
        # Initialize the model with architecture-only kwargs
        self.model = RecurrentKLAE(**self.params)
        
        # Criterion is returned as an object; weights are passed during the training step
        self.criterion = nn.MSELoss() 
        
        self.model_dir = model_dir
        os.makedirs(model_dir, exist_ok=True)

    def load_params(self, model_dir, default_params):
        params_path = os.path.join(model_dir, 'params.json')
        if os.path.exists(params_path):
            with open(params_path, 'r') as f:
                return json.load(f)
        return default_params

    def get_model_and_criterion(self):
        # Save the specific architecture params used for this run
        with open(os.path.join(self.model_dir, 'params.json'), 'w') as f:
            json.dump(self.params, f, indent=4)
        return self.model, self.criterion



class StabilizedPatchDiscriminator(PatchDiscriminator):
    def __init__(self, *args, **kwargs):
        # Default to 3 layers to force local texture focus
        if 'num_layers_d' not in kwargs:
            kwargs['num_layers_d'] = 3
        
        super().__init__(*args, **kwargs)
        
        # Iterates through ALL sub-modules created by MONAI
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                # We wrap the layer directly using its internal reference
                spectral_norm(m)


class PureDynamicKLAEModel:
    def __init__(self, model_dir):
        # Default architecture params only. Loss weights are handled in training.
        self.params = self.load_params(model_dir, {
            "in_channels": 1,
            "out_channels": 1,
            "channels": (64, 128, 256),
            "latent_channels": 192,
            "num_res_blocks": 2,
            "temporal_sequence_length": 16,
            "use_checkpoint": True,
            "rnn_type": "LSTM", # Default to GRU for stability; can be switched to LSTM if needed
        })

        self.model = PureDynamicKLAE(**self.params)
        
        # Criterion is returned as an object; weights are passed during the training step
        self.criterion = nn.MSELoss() 
        
        self.model_dir = model_dir
        os.makedirs(model_dir, exist_ok=True)

    def load_params(self, model_dir, default_params):
        params_path = os.path.join(model_dir, 'params.json')
        if os.path.exists(params_path):
            with open(params_path, 'r') as f:
                return json.load(f)
        return default_params

    def get_model_and_criterion(self):
        # Save the specific architecture params used for this run
        with open(os.path.join(self.model_dir, 'params.json'), 'w') as f:
            json.dump(self.params, f, indent=4)
        return self.model, self.criterion
