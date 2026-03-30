import torch
import numpy as np
from tqdm import tqdm

class LatentStats:
    def __init__(self, device):
        self.device = device

    @torch.no_grad()
    def compute_scale_factor(self, model, dataloader, key):
        """Calculates 1/std for the latent space of a specific modality."""
        model.eval()
        latents_list = []
        
        print(f"-> Computing scaling factor for {key}...")
        for batch in tqdm(dataloader, desc="Stat Collection", leave=False):
            images = batch[key].to(self.device)
            # Encode and extract mu (mean) for stable statistics
            z_mu, _ = model.encode(images)
            latents_list.append(z_mu.cpu().numpy().flatten())
            
            if len(latents_list) > 4: # Cap at 50 batches for speed
                break

        all_latents = np.concatenate(latents_list)
        std = np.std(all_latents)
        scale_factor = 1.0 / (std + 1e-8)
        
        print(f"   [RESULT] Std: {std:.5f} | Scale Factor: {scale_factor:.5f}")
        return float(scale_factor)