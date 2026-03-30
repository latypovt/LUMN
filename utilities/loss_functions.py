import torch
import torch.nn as nn
import torch.nn.functional as F

class AELoss:
    def __init__(self, recon_loss_fn=nn.MSELoss(), adv_loss_fn=None, perceptual_fn=None):
        self.recon_loss_fn = recon_loss_fn
        self.adv_loss_fn = adv_loss_fn
        self.perceptual_fn = perceptual_fn

    def kl_loss(self, mu, sigma): 
        # sigma is exp(0.5 * log_var) from the RecurrentKLVAE architecture
        klloss = -0.5 * torch.mean(1 + torch.log(sigma**2 + 1e-7) - mu.pow(2) - sigma.pow(2))
        return klloss
    
    def concordance_correlation_loss(self, recon, target, mask=None):
        """
        Computes the Variance-Weighted Lin's Concordance Correlation Coefficient (CCC) Loss.
        Forces the optimizer to heavily penalize phase/amplitude errors in highly active 
        gray matter, while ignoring the static background.
        
        Assumes input shapes: [Batch, Time, Channels, Height, Width, Depth]
        """
        # Extract dimensions
        b, t, c, h, w, d = recon.shape
        
        # 1. Flatten all spatial/batch/channel dimensions, but keep Time isolated
        r = recon.permute(0, 2, 3, 4, 5, 1).reshape(-1, t)
        t_gt = target.permute(0, 2, 3, 4, 5, 1).reshape(-1, t)

        # Apply spatial brain mask if provided
        if mask is not None:
            m = mask.view(-1)
            r = r[m > 0.5]
            t_gt = t_gt[m > 0.5]

        # 2. Compute per-voxel statistics across the Time dimension (dim=1)
        r_mean = r.mean(dim=1, keepdim=True)
        t_mean = t_gt.mean(dim=1, keepdim=True)

        # Use unbiased=False to strictly compute population variance for the exact sequence
        r_var = r.var(dim=1, unbiased=False, keepdim=True)
        t_var = t_gt.var(dim=1, unbiased=False, keepdim=True)

        # Covariance
        r_diff = r - r_mean
        t_diff = t_gt - t_mean
        covar = (r_diff * t_diff).mean(dim=1, keepdim=True)

        # 3. Calculate Raw CCC per voxel
        numerator = 2 * covar
        denominator = r_var + t_var + (r_mean - t_mean)**2 + 1e-8
        
        ccc = numerator / denominator  # Shape: [Voxels, 1]
        
        # Invert CCC to create a loss (Perfect agreement 1.0 -> Loss 0.0)
        raw_loss = 1 - ccc 

        # 4. Build the Continuous Variance-Weight Map
        t_std = torch.sqrt(t_var + 1e-8)
        
        # Normalize the map so the maximum target standard gets a weight of exactly 1.0
        weight_map = t_std / (t_std.max() + 1e-8)

        # 5. Multiply the raw voxel losses by the physiological weight map
        weighted_loss = raw_loss * weight_map

        # 6. Return the true weighted average
        return weighted_loss.sum() / (weight_map.sum() + 1e-8)

    def pearson_correlation_loss(self, recon, target, mask=None):
        # x, y: [B, T, C, H, W, D] -> [Voxels, T]
        b, t, c, h, w, d = recon.shape
        r = recon.permute(0, 2, 3, 4, 5, 1).reshape(-1, t)
        t_gt = target.permute(0, 2, 3, 4, 5, 1).reshape(-1, t)

        if mask is not None:
            m = mask.view(-1) 
            r = r[m > 0.5]
            t_gt = t_gt[m > 0.5]

        # Centering for Pearson
        r_diff = r - r.mean(dim=1, keepdim=True)
        t_diff = t_gt - t_gt.mean(dim=1, keepdim=True)

        num = (r_diff * t_diff).sum(dim=1)
        den = torch.sqrt((r_diff**2).sum(dim=1) * (t_diff**2).sum(dim=1) + 1e-8)
        return 1 - (num / den).mean()

    def recon_loss_standard(self, recon, target, brain_mask=None):
        """Strict global L1 for the Anatomy Channel"""
        if brain_mask is not None:
            if len(brain_mask.shape) < len(recon.shape):
                brain_mask = brain_mask.unsqueeze(1)
            return F.l1_loss(recon * brain_mask, target * brain_mask, reduction='sum') / (brain_mask.sum() + 1e-8)
        return F.l1_loss(recon, target)

    def recon_loss_inverse_weighted(self, recon, target, brain_mask=None):
        """Targeted L1 for the BOLD Channel. 
        Clamps background to 0.0, but allows gray matter to spike."""
        t_var = torch.var(target, dim=1, unbiased=False, keepdim=True)
        t_std = torch.sqrt(t_var + 1e-8)
        
        weight_map = t_std / (t_std.max() + 1e-8)
        inverse_weight_map = 1.0 - weight_map

        raw_l1 = torch.abs(recon - target)

        if brain_mask is not None:
            if len(brain_mask.shape) < len(recon.shape):
                brain_mask = brain_mask.unsqueeze(1)
            penalized_l1 = raw_l1 * brain_mask * inverse_weight_map
            effective_voxels = (brain_mask * inverse_weight_map).sum() + 1e-8
            return penalized_l1.sum() / effective_voxels
            
        penalized_l1 = raw_l1 * inverse_weight_map
        return penalized_l1.sum() / (inverse_weight_map.sum() * recon.shape[1] + 1e-8)
    
    def perceptual_loss(self, recon, target):
        if self.perceptual_fn:
            b, t, c, h, w, d = recon.shape
            # Stochastic Sampling of 3 frames to avoid OOM
            indices = torch.randperm(t)[:3].to(recon.device)
            recon_samples = torch.index_select(recon, 1, indices).reshape(-1, c, h, w, d)
            target_samples = torch.index_select(target, 1, indices).reshape(-1, c, h, w, d)
            
            # RGB Expansion
            recon_rgb = recon_samples.repeat(1, 3, 1, 1, 1)
            target_rgb = target_samples.repeat(1, 3, 1, 1, 1)
            return self.perceptual_fn(recon_rgb, target_rgb)
        return torch.tensor(0.0, device=recon.device)

    # --- Adversarial Components ---
    def adversarial_generator_loss(self, pred_fake):
        if self.adv_loss_fn:
            # Objective: Fool the discriminator
            return self.adv_loss_fn(pred_fake, target_is_real=True, for_discriminator=False)
        return torch.tensor(0.0, device=pred_fake.device)

    def adversarial_discriminator_loss(self, pred_real, pred_fake):
        if self.adv_loss_fn:
            # Objective: Distinguish real fMRI from generated residuals
            loss_real = self.adv_loss_fn(pred_real, target_is_real=True, for_discriminator=True)
            loss_fake = self.adv_loss_fn(pred_fake, target_is_real=False, for_discriminator=True)
            return 0.5 * (loss_real + loss_fake)
        return torch.tensor(0.0, device=pred_real.device)

    def temporal_variance_loss(self, recon, target, mask=None):
        """
        Calculates L1 Variance Loss, but strictly muzzles the penalty in highly active 
        physiological regions, forcing the network to only suppress background noise.
        """
        # 1. Calculate variance along the time dimension (dim=1)
        recon_var = torch.var(recon, dim=1, unbiased=False)
        target_var = torch.var(target, dim=1, unbiased=False)
        
        # 2. Convert to standard deviation to match the L1 scale
        recon_std = torch.sqrt(recon_var + 1e-8)
        target_std = torch.sqrt(target_var + 1e-8)

        # 3. Build the Inverse Weight Map (The Muzzle)
        weight_map = target_std / (target_std.max() + 1e-8)
        inverse_weight_map = 1.0 - weight_map

        # 4. Calculate the raw, unreduced L1 difference per voxel
        raw_std_diff = torch.abs(recon_std - target_std)
        
        # 5. Apply the Inverse Weight Map
        penalized_diff = raw_std_diff * inverse_weight_map

        # 6. Apply the user's explicit spatial brain mask (if provided)
        if mask is not None:
            # Collapse the time dimension of the mask if it exists
            if len(mask.shape) == len(recon.shape):
                if mask.shape[1] > 1:
                    mask_static = mask[:, 0, ...] # Take first frame
                else:
                    mask_static = mask.squeeze(1)
            else:
                mask_static = mask # Fallback if already 5D
                
            masked_penalized_diff = penalized_diff * mask_static
            return masked_penalized_diff.sum() / (mask_static.sum() + 1e-8)
        
        return penalized_diff.mean()