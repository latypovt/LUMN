import torch
import torch.nn as nn
from .blocks import ResBlock3d, DownsampleBlock3d, UpsampleBlock3d
from .bottleneck import RecurrentBottleneck
from torch.utils.checkpoint import checkpoint

class RecurrentKLAE(nn.Module):
    def __init__(
        self,
        in_channels=1,
        out_channels=1,
        channels=(32, 64, 128, 256),
        latent_channels=128,
        num_res_blocks=2,
        num_recurrent_layers=1, # New tunable param
        rnn_type="GRU",         # Options: "GRU", "LSTM"
        temporal_sequence_length=16,
        use_checkpoint=True,
        **kwargs
    ):
        super().__init__()
        self.T = temporal_sequence_length
        self.use_checkpoint = use_checkpoint

        # --- Mirrored Encoder ---
        self.encoder = nn.ModuleList()
        curr_c = in_channels
        for c in channels:
            self.encoder.append(DownsampleBlock3d(curr_c, c, use_checkpoint))
            for _ in range(num_res_blocks):
                self.encoder.append(ResBlock3d(c, c, use_checkpoint))
            curr_c = c
        self.enc_proj = nn.Conv3d(channels[-1], latent_channels, 1)

        # --- Tunable Recurrent Bottleneck ---
        self.recurrent_bottleneck = RecurrentBottleneck(
            latent_channels, 
            num_layers=num_recurrent_layers, 
            rnn_type=rnn_type, 
            use_checkpoint=use_checkpoint
        )

        # --- VAE Heads ---
        self.quant_conv_mu = nn.Conv3d(latent_channels, latent_channels, 1)
        self.quant_conv_log_sigma = nn.Conv3d(latent_channels, latent_channels, 1)
        self.post_quant_conv = nn.Conv3d(latent_channels, latent_channels, 1)

        # --- Mirrored Decoder ---
        self.decoder = nn.ModuleList()
        curr_c = latent_channels
        for c in reversed(channels):
            self.decoder.append(nn.Conv3d(curr_c, c, 1))
            for _ in range(num_res_blocks):
                self.decoder.append(ResBlock3d(c, c, use_checkpoint))
            self.decoder.append(UpsampleBlock3d(c, c, use_checkpoint))
            curr_c = c
        
        # --- The Bifurcated Exit Ramps ---
        # Route 0: Static Anatomy Head (Keeps GroupNorm via ResBlock3d to stabilize geometry)
        self.static_head = nn.Sequential(
            ResBlock3d(channels[0], channels[0], use_checkpoint),
            nn.Conv3d(channels[0], 1, kernel_size=3, padding=1)
        )
        
        # Route 1: Dynamic BOLD Head (UN-NORMALIZED to allow absolute amplitude)
        # Bypasses GroupNorm entirely to protect the temporal variance
        self.dynamic_head = nn.Conv3d(channels[0], 1, kernel_size=3, padding=1)

    def encode(self, x):
        b, t, c, h, w, d = x.shape
        feat = x.view(b * t, c, h, w, d)
        for layer in self.encoder:
            feat = layer(feat)
        z_spatial = self.enc_proj(feat)
        
        _, cz, hz, wz, dz = z_spatial.shape
        z_seq = self.recurrent_bottleneck(z_spatial.view(b, t, cz, hz, wz, dz))
        
        z_flat = z_seq.view(b * t, cz, hz, wz, dz)
        mu = self.quant_conv_mu(z_flat)
        log_var = torch.clamp(self.quant_conv_log_sigma(z_flat), -30, 20)
        return mu, torch.exp(0.5 * log_var)

    def decode(self, z):
        z = self.post_quant_conv(z)
        for layer in self.decoder:
            z = layer(z)
            
        # --- The Recombination (Memory Optimized) ---
        if self.use_checkpoint and z.requires_grad:
            recon_static = checkpoint(self.static_head, z, use_reentrant=False)
            recon_dynamic = checkpoint(self.dynamic_head, z, use_reentrant=False)
        else:
            recon_static = self.static_head(z)
            recon_dynamic = self.dynamic_head(z) 
        
        recon = torch.cat([recon_dynamic, recon_static], dim=1)
        return recon.view(-1, self.T, recon.shape[1], recon.shape[2], recon.shape[3], recon.shape[4])

    def forward(self, x):
        mu, sigma = self.encode(x)
        z = mu + torch.randn_like(sigma) * sigma
        return self.decode(z), mu, sigma
    


import torch
import torch.nn as nn
from monai.networks.nets import AutoencoderKL
from torch.utils.checkpoint import checkpoint

# Ensure these point to your existing custom blocks
from .bottleneck import RecurrentBottleneck
from .blocks import ResBlock3d

class DualStreamSpatiotemporalKLAE(nn.Module):
    def __init__(
        self,
        in_channels=2,           # Kept for parameter dict compatibility
        out_channels=2,          # Kept for parameter dict compatibility
        channels=(64, 128, 256, 512), # VRAM-safe base channels
        latent_channels=192,
        num_res_blocks=2,
        num_recurrent_layers=1,
        rnn_type="LSTM",
        temporal_sequence_length=16,
        use_checkpoint=True,
        **kwargs
    ):
        super().__init__()
        self.T = temporal_sequence_length
        self.use_checkpoint = use_checkpoint

        # ----------------------------------------------------------------------
        # 1. THE STATIC ANCHOR (Encodes Anatomy ONLY)
        # ----------------------------------------------------------------------
        # Processes strictly 1 frame per batch element. 
        self.static_ae = AutoencoderKL(
            spatial_dims=3,
            in_channels=1,           
            out_channels=1,          # Decoder unused, parameter ignored
            channels=channels,
            latent_channels=latent_channels,
            num_res_blocks=num_res_blocks,
            attention_levels = (False, False, True), # Add attention only at the deepest level to capture global anatomy
            use_checkpoint=use_checkpoint,
        )

        # ----------------------------------------------------------------------
        # 2. THE DYNAMIC ENGINE (Encodes & Decodes Folded Time)
        # ----------------------------------------------------------------------
        # Processes the full 16-frame BOLD sequence.
        self.dynamic_ae = AutoencoderKL(
            spatial_dims=3,
            in_channels=1,           
            out_channels=channels[0], # CRITICAL: Outputs deep features, NOT 1 channel
            channels=channels,
            latent_channels=latent_channels,
            num_res_blocks=num_res_blocks,
            attention_levels = (False, False, True), # Add attention only at the deepest level to capture global dynamics
            use_checkpoint=use_checkpoint,
        )

        # ----------------------------------------------------------------------
        # 3. THE RECURRENT BOTTLENECK
        # ----------------------------------------------------------------------
        # Models the temporal hemodynamics in the latent space
        self.recurrent_bottleneck = RecurrentBottleneck(
            latent_channels, 
            num_layers=num_recurrent_layers, 
            rnn_type=rnn_type, 
            use_checkpoint=use_checkpoint
        )

        # ----------------------------------------------------------------------
        # 4. THE BIFURCATED EXIT RAMPS (Protects BOLD Amplitude)
        # ----------------------------------------------------------------------
        # Route 0: Static Anatomy Head (Normalized via GroupNorm in ResBlock3d)
        self.static_head = nn.Sequential(
            ResBlock3d(channels[0], channels[0], use_checkpoint),
            nn.Conv3d(channels[0], 1, kernel_size=3, padding=1)
        )
        
        # Route 1: Dynamic BOLD Head (Un-Normalized, pure projection)
        self.dynamic_head = nn.Conv3d(channels[0], 1, kernel_size=3, padding=1)


    def forward(self, x_combined):
        """
        Expected Input Shape: [B, T=16, C=2, H, W, D]
        Expected Channel Mapping:
          Channel 0: Mean Anatomy (Static)
          Channel 1: Demeaned BOLD (Dynamic)
        """
        b, t, c, h, w, d = x_combined.shape

        # --- STEP 1: SPLIT INPUTS ---
        # Anatomy is Index 0. We slice only the first frame (T=0) to avoid redundant encoding.
        x_anat = x_combined[:, 0, 0:1, ...] # Shape: [B, 1, H, W, D]
        
        # BOLD is Index 1. We keep the full sequence.
        x_bold = x_combined[:, :, 1:2, ...] # Shape: [B, 16, 1, H, W, D]

        # --- STEP 2: ENCODE STATIC ANATOMY ---
        z_anat_mu, z_anat_sigma = self.static_ae.encode(x_anat)
        z_anat = z_anat_mu + torch.randn_like(z_anat_sigma) * z_anat_sigma

        # --- STEP 3: ENCODE DYNAMIC BOLD ---
        # Fold time into batch dimension for independent 3D spatial encoding
        x_bold_folded = x_bold.reshape(b * t, 1, h, w, d)
        z_bold_mu, z_bold_sigma = self.dynamic_ae.encode(x_bold_folded)
        z_bold_folded = z_bold_mu + torch.randn_like(z_bold_sigma) * z_bold_sigma

        # --- STEP 4: RECURRENT BOTTLENECK ---
        # Unfold back to sequence for LSTM
        _, latent_c, h_lat, w_lat, d_lat = z_bold_folded.shape
        z_bold_seq = z_bold_folded.view(b, t, latent_c, h_lat, w_lat, d_lat)
        z_bold_rnn = self.recurrent_bottleneck(z_bold_seq)

        # --- STEP 5: LATENT FUSION ---
        # Broadcast the 1-frame static anatomy across the 16-frame dynamic sequence
        z_anat_expanded = z_anat.unsqueeze(1)
        z_fused_seq = z_bold_rnn + z_anat_expanded

        # --- STEP 6: DECODE & BIFURCATE ---
        # Fold again for the shared spatial decoder
        z_fused_folded = z_fused_seq.view(b * t, latent_c, h_lat, w_lat, d_lat)
        
        # Output is a deep feature map, not the final image
        decoded_features = self.dynamic_ae.decode(z_fused_folded)

        # Route features through the separate exits
        recon_static = self.static_head(decoded_features)
        recon_dynamic = self.dynamic_head(decoded_features)

        # --- STEP 7: RECOMBINE ---
        # Concatenate strictly matching the trainer's input expectation:
        # Index 0: Anatomy | Index 1: BOLD
        recon_folded = torch.cat([recon_static, recon_dynamic], dim=1)
        
        # Unfold to final 4D sequence
        recon_final = recon_folded.view(b, t, 2, h, w, d)

        # --- COMBINE KL DISTRIBUTIONS ---
        # Merge the distributions for the regularizer loss
        mu_total = z_anat_mu.unsqueeze(1) + z_bold_mu.view(b, t, latent_c, h_lat, w_lat, d_lat)
        sigma_total = z_anat_sigma.unsqueeze(1) + z_bold_sigma.view(b, t, latent_c, h_lat, w_lat, d_lat)

        return recon_final, mu_total, sigma_total
    


class PureDynamicKLAE(nn.Module):
    def __init__(
        self,
        in_channels=1,           # STRICTLY 1 Channel (Demeaned BOLD)
        out_channels=1,          # STRICTLY 1 Channel
        channels=(64, 128, 256), 
        latent_channels=192,
        num_res_blocks=2,
        num_recurrent_layers=1,
        rnn_type="LSTM",
        temporal_sequence_length=16,
        use_checkpoint=True,
        **kwargs
    ):
        super().__init__()
        self.T = temporal_sequence_length

        # 1. The Dynamic Engine (Encodes & Decodes Folded Time)
        self.ae = AutoencoderKL(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=channels[0], # Outputs deep features to bypass MONAI's normalization
            channels=channels,
            latent_channels=latent_channels,
            num_res_blocks=num_res_blocks,
            attention_levels = (False, False, True), # Add attention only at the deepest level to capture global dynamics
            use_checkpoint=use_checkpoint,
        )

        # 2. The Recurrent Bottleneck
        self.recurrent_bottleneck = RecurrentBottleneck(
            latent_channels, 
            num_layers=num_recurrent_layers, 
            rnn_type=rnn_type, 
            use_checkpoint=use_checkpoint
        )

        # 3. The Un-Normalized Exit Ramp (Protects Amplitude)
        self.dynamic_head = nn.Conv3d(channels[0], out_channels, kernel_size=3, padding=1)

    def forward(self, x):
        # x shape: [B, T=16, C=1, H, W, D]
        b, t, c, h, w, d = x.shape

        # Fold time for independent spatial encoding
        x_folded = x.reshape(b * t, c, h, w, d)
        
        z_mu, z_sigma = self.ae.encode(x_folded)
        z_folded = z_mu + torch.randn_like(z_sigma) * z_sigma

        # Unfold for LSTM
        _, latent_c, h_lat, w_lat, d_lat = z_folded.shape
        z_seq = z_folded.view(b, t, latent_c, h_lat, w_lat, d_lat)
        
        z_rnn = self.recurrent_bottleneck(z_seq)

        # Fold for Decoder
        z_rnn_folded = z_rnn.view(b * t, latent_c, h_lat, w_lat, d_lat)
        
        decoded_features = self.ae.decode(z_rnn_folded)
        
        # Project through un-normalized head
        recon_folded = self.dynamic_head(decoded_features)
        
        # Unfold to final output
        recon_final = recon_folded.view(b, t, self.out_channels, h, w, d)

        mu_total = z_mu.view(b, t, latent_c, h_lat, w_lat, d_lat)
        sigma_total = z_sigma.view(b, t, latent_c, h_lat, w_lat, d_lat)

        return recon_final, mu_total, sigma_total