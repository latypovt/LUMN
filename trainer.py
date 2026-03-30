import os
import glob
import torch
import torch.nn as nn
from tqdm import tqdm
from monai.transforms.io.array import SaveImage
from torch.amp import autocast, GradScaler
from utilities import AELoss
from monai.inferers import DiffusionInferer
import nibabel as nib

class KLTrainer:
    def __init__(self, model, train_dataloader, val_dataloader, criterion, optimizer, device, checkpoint_dir, patience=10,
                    latent_model=None, discriminator=None, adv_criterion=None, 
                  perc_criterion=None, transforms=None):

        self.model = model
        self.discriminator = discriminator
        self.adv_criterion = adv_criterion
        self.perc_criterion = perc_criterion
        self.transforms = transforms
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.criterion = criterion
        self.optimizer = optimizer # Tuple: (Opt_G, Opt_D)
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        self.best_val_loss = float('inf')
        self.patience = patience
        self.epochs_no_improve = 0
        self.start_epoch = 0

        self.loss_fn = AELoss(criterion, adv_criterion, perc_criterion)
        self.scaler = GradScaler()
        self.use_amp = True
        
        # BraTS Optimized Weighting - High-Pressure Regime
        self.head_start_epochs = 5
        self.kl_warmup_epochs = 0    
        self.beta_recon = 5    
        self.beta_kl    = 1e-3    
        self.beta_perc  = 0.2    
        self.beta_adv   = 0.05   
        self.beta_corr  = 0.5
        self.beta_temp  = 3


    def train_epoch(self, num_epoch):
        self.model.train()
        is_adversarial_phase = num_epoch >= self.head_start_epochs
            
        if self.discriminator and is_adversarial_phase:
            self.discriminator.train()
        else:
            if self.discriminator: self.discriminator.eval()

        running_total_loss = 0.0
        running_g_loss = 0.0
        running_d_loss = 0.0
        running_metrics = {}

        progress_bar = tqdm(enumerate(self.train_dataloader), desc="Training", total=len(self.train_dataloader), ascii=" ▖▘▝▗▚▞█", colour="#74b3a2", leave=False)

        for step, data in progress_bar:
            

            inputs = data["image"].to(self.device)
            brain_mask = data["mask"].to(self.device)
            mean_img = data["image_temporal_mean"].to(self.device)

            inputs = inputs.unsqueeze(2)           # [B, 16, 1, 96, 96, 96]
            brain_mask = brain_mask.unsqueeze(2)   # [B, 16, 1, 96, 96, 96] (or [B, 1, 1,...])

            # 2. Broadcast and Fuse the 2-Channel Input
            mean_expanded = mean_img.unsqueeze(1).expand(-1, inputs.shape[1], -1, -1, -1, -1)
            combined_inputs = torch.cat([mean_expanded, inputs], dim=2) # [B, 16, 2, 96, 96, 96]

            # 5. EXPAND THE MASK FOR RECONSTRUCTION
            # Explicitly duplicate the mask across the channel dimension (dim 2)
            # so the denominator in AELoss counts voxels for both BOLD and Anatomy.
            brain_mask_2ch = brain_mask.expand(-1, -1, 2, -1, -1, -1)
            loss_adv_g = torch.tensor(0.0, device=self.device)
            loss_adv_d = torch.tensor(0.0, device=self.device)

            # --- GENERATOR STEP ---
            with autocast(device_type='cuda', dtype=torch.bfloat16, enabled=self.use_amp):
                recon_out, z_mu, z_sigma = self.model(inputs)
                # 2. SLICE THE CHANNELS
                # We use 0:1 and 1:2 to preserve the channel dimension -> [B, 16, 1, H, W, D]
                recon_bold  = recon_out#[:, :, 1:2, ...] 
                target_bold = inputs#combined_inputs[:, :, 1:2, ...]

                recon_anat  = recon_out[:, :, 0:1, ...]
                target_anat = combined_inputs[:, :, 0:1, ...]


                '''loss_recon_anat = self.loss_fn.recon_loss_standard(
                    recon_anat, target_anat
                )'''

                # 2. BOLD: Inverse-Weighted L1 to lock the baseline WITHOUT crushing the spike
                loss_recon_bold = self.loss_fn.recon_loss_inverse_weighted(
                    recon_bold, target_bold
                )

                # Combine them for the final backprop
                loss_recon =  loss_recon_bold #+ loss_recon_anat
                        # 2. Perceptual loss (The "Look" Loss)
                loss_perc = 0#self.loss_fn.perceptual_loss(recon_anat, target_anat)

                # 3. KL Loss
                loss_kl = self.loss_fn.kl_loss(z_mu.float(), z_sigma.float())

                # 4. Correlation Loss (Encourages each latent dimension to capture unique variance)
                loss_corr = self.loss_fn.concordance_correlation_loss(recon_bold, target_bold, mask=brain_mask)
                # 5. Temporal variance loss (only monitors)
                loss_temporal_var = self.loss_fn.temporal_variance_loss(recon_bold, target_bold)

            if is_adversarial_phase:
                                # trainer.py, line 148
                # 2. Reshape for the Discriminator (Time becomes the Channel)
                # Squeeze out the singleton dimension (index 2)
                fake_for_d = recon_bold.squeeze(2) # Shape: [B, 16, 96, 96, 96]
                real_for_d = target_bold.squeeze(2)

                
                
                with autocast(device_type='cuda', dtype=torch.bfloat16, enabled=self.use_amp):
                    # 3. Pass to the Discriminator
                # The Discriminator must be initialized with in_channels=16
                    logits_fake = self.discriminator(fake_for_d)[-1]
                loss_adv_g = self.loss_fn.adversarial_generator_loss(logits_fake.float())
            else:
                loss_adv_g = torch.tensor(0.0, device=self.device)

            total_g_loss = (self.beta_recon * loss_recon + 
                            self.beta_kl * loss_kl + 
                            self.beta_perc * loss_perc + 
                            self.beta_corr * loss_corr + 
                            self.beta_temp * loss_temporal_var +
                            (self.beta_adv * loss_adv_g if is_adversarial_phase else 0))
            
            self.scaler.scale(total_g_loss).backward()
            self.scaler.step(self.optimizer[0])
            self.scaler.update()
            self.optimizer[0].zero_grad(set_to_none=True)

            # --- DISCRIMINATOR STEP ---
            if is_adversarial_phase:
                # 1. MUST enable grad for inputs to allow d_logits/d_inputs calculation for R1
                real_for_d.requires_grad_(True) 
                with autocast(device_type='cuda', dtype=torch.bfloat16, enabled=self.use_amp):
                    logits_real = self.discriminator(real_for_d)[-1]
                    logits_fake = self.discriminator(fake_for_d.detach())[-1]  # Detach to prevent gradients flowing to G

                loss_adv_d = self.loss_fn.adversarial_discriminator_loss(logits_real.float(), logits_fake.float())
                # 2. R1 GRADIENT PENALTY (Calculated in float32 for stability)
                # This is applied to real logits only. r1_gamma=10 is standard for MRI.
                r1_gamma = 0.1
                
                # We use sum().backward() or autograd.grad. Sum is simpler here.
                # Note: create_graph=True is required for the gradient of the gradient
                grad_real = torch.autograd.grad(
                    outputs=logits_real.sum(), 
                    inputs=real_for_d,
                    create_graph=True, 
                    retain_graph=True, 
                    only_inputs=True
                )[0]
                
                # Calculate squared L2 norm
                r1_loss = grad_real.pow(2).reshape(grad_real.shape[0], -1).sum(1).mean()
                r1_penalty = (r1_gamma / 2) * r1_loss

                # 3. Combine and Backward
                # We use self.scaler.scale for the main loss and the penalty
                self.scaler.scale(loss_adv_d + r1_penalty).backward()
                self.scaler.step(self.optimizer[1])
                self.scaler.update()
                self.optimizer[1].zero_grad(set_to_none=True)

            # Metrics Logging
            loss_dict = {
                "recon": loss_recon.item(),
                "kl": loss_kl.item(),
                "perc": loss_perc.item(),
                "adv_g": loss_adv_g.item(),
                "adv_d": loss_adv_d.item(),
                "corr": loss_corr.item(),
                "temp_var": loss_temporal_var.item(),
                "total": total_g_loss.item()
            }

            running_total_loss += loss_dict["total"]
            running_g_loss += loss_dict["adv_g"]
            running_d_loss += loss_dict["adv_d"]

            for k, v in loss_dict.items():
                running_metrics[k] = running_metrics.get(k, 0) + v

            progress_bar.set_postfix({
                "total": running_total_loss / (step + 1),
                "kl": loss_dict["kl"],
                "corr": loss_dict["corr"],
            })

        progress_bar.close()
        n_batches = len(self.train_dataloader)
        avg_loss_dict = {k: v / n_batches for k, v in running_metrics.items()}
        return running_total_loss / n_batches, avg_loss_dict

    def validate_epoch(self, num_epoch, save_recon=3):
        self.model.eval()
        is_adversarial_phase = num_epoch >= self.head_start_epochs
        
        if self.discriminator: 
            self.discriminator.eval()
        
        running_total = 0.0
        running_metrics = {}
        validation_pbar = tqdm(enumerate(self.val_dataloader), desc="Validation", total=len(self.val_dataloader), leave=False)

        with torch.no_grad():
            for step, data in validation_pbar:
                inputs = data["image"].to(self.device)
                brain_mask = data.get("mask", None).to(self.device) if "mask" in data else None
                inputs = inputs.unsqueeze(2)
                brain_mask = brain_mask.unsqueeze(2)

                mean_img = data["image_temporal_mean"].to(self.device)
                mean_expanded = mean_img.unsqueeze(1).expand(-1, inputs.shape[1], -1, -1, -1, -1)
                combined_inputs = torch.cat([mean_expanded, inputs], dim=2)
                brain_mask_2ch = brain_mask.expand(-1, -1, 2, -1, -1, -1) if brain_mask is not None else None

                loss_adv_g = torch.tensor(0.0, device=self.device)
                loss_adv_d = torch.tensor(0.0, device=self.device)

                with autocast(device_type='cuda', enabled=self.use_amp, dtype=torch.bfloat16):
                    recon_out, z_mu, z_sigma = self.model(inputs)

                    if step < save_recon:
                        sub_id = data['subject'][0]
                        out_dir = os.path.join(self.checkpoint_dir, "visuals", sub_id)
                        os.makedirs(out_dir, exist_ok=True)

                        # 1. Slice the 2 channels directly from the batch item [0]
                        # recon_out[0] has shape [16, 2, 96, 96, 96]
                        # We slice along the channel dimension (index 1) to get [16, 96, 96, 96]
                        recon_bold = recon_out[0].cpu.detach()#[0, :, 1, ...].detach().cpu() 
                        #recon_anat = recon_out[0, :, 0, ...].detach().cpu() 

                        # 2. Slice the ground truth from combined_inputs
                        target_bold = inputs[0].cpu().detach()#combined_inputs[0, :, 1, ...].detach().cpu()
                        #target_anat = combined_inputs[0, :, 0, ...].detach().cpu()

                        # 3. Direct Tensor Addition (Re-entangling the manifold)
                        # This adds the 16 frames of predicted BOLD to the 16 frames of predicted Anatomy.
                        recon_to_save = recon_bold + mean_img[0] #recon_anat
                        target_to_save  = target_bold + mean_img[0]#target_anat

                        # Save Reconstruction
                        saver_recon = SaveImage(
                            output_dir=out_dir, 
                            output_ext=".nii.gz", 
                            resample=False, # CRITICAL: Stop MONAI from crushing Z-axis
                            print_log=False,
                            separate_folder=False,
                            channel_dim=0, # Maps the 16 timepoints to the 4th NIfTI dimension
                            output_postfix="synth" 
                        )
                        saver_recon(recon_to_save)

                        # Save Real (Ground Truth)
                        saver_real = SaveImage(
                            output_dir=out_dir, 
                            output_ext=".nii.gz", 
                            resample=False, 
                            print_log=False,
                            separate_folder=False,
                            channel_dim=0, 
                            output_postfix="real" 
                        )
                        saver_real(target_to_save)

                with autocast(device_type='cuda', enabled=self.use_amp, dtype=torch.bfloat16):
                    #recon_anat  = recon_out[:, :, 0:1, ...]
                    #target_anat = combined_inputs[:, :, 0:1, ...]
                    recon_bold  = recon_out#recon_out[:, :, 1:2, ...]
                    target_bold = inputs# combined_inputs[:, :, 1:2, ...]
                    '''loss_recon_anat = self.loss_fn.recon_loss_standard(
                        recon_anat, target_anat, brain_mask
                    )'''
                    # 2. BOLD: Inverse-Weighted L1 to lock the baseline WITHOUT crushing the spike
                    loss_recon_bold = self.loss_fn.recon_loss_inverse_weighted(
                        recon_bold, target_bold, brain_mask
                    )
                    # Combine them for the final backprop
                    loss_recon = loss_recon_bold# + loss_recon_anat

                    loss_perc = 0#self.loss_fn.perceptual_loss(recon_anat, target_anat)
                    loss_corr = self.loss_fn.concordance_correlation_loss(recon_bold, target_bold, mask=brain_mask)
                    loss_temp_var = self.loss_fn.temporal_variance_loss(recon_bold, target_bold)

                loss_kl = self.loss_fn.kl_loss(z_mu.float(), z_sigma.float())   
                if self.discriminator and is_adversarial_phase:
                    fake_for_d = recon_bold.squeeze(2) # Shape: [B, 16, 96, 96, 96]
                    real_for_d = target_bold.squeeze(2)
                    with autocast(device_type='cuda', enabled=self.use_amp, dtype=torch.bfloat16):
                        logits_fake = self.discriminator(fake_for_d)[-1]
                    loss_adv_g = self.loss_fn.adversarial_generator_loss(logits_fake.float())
                else:
                    loss_adv_g = torch.tensor(0.0, device=self.device)

                loss = (self.beta_recon * loss_recon + 
                        self.beta_kl * loss_kl + 
                        self.beta_perc * loss_perc + 
                        self.beta_corr * loss_corr + 
                        self.beta_temp * loss_temp_var +
                        (self.beta_adv * loss_adv_g if is_adversarial_phase else 0))
                if self.discriminator and is_adversarial_phase:
                    with autocast(device_type='cuda', enabled=self.use_amp, dtype=torch.bfloat16):
                        logits_real = self.discriminator(real_for_d)[-1]
                loss_adv_d = (self.loss_fn.adversarial_discriminator_loss(logits_real.float(), logits_fake.float()) if self.discriminator and is_adversarial_phase else torch.tensor(0.0, device=self.device))

                loss_dict = {
                    "recon": loss_recon.item(),
                    "kl": loss_kl.item(),
                    "perc": loss_perc.item(),
                    "adv_g": loss_adv_g.item(),
                    "adv_d": loss_adv_d.item(),
                    "corr": loss_corr.item(),
                    "temp_var": loss_temp_var.item(),
                    "total": loss.item(),
                }

                for k, v in loss_dict.items():
                    running_metrics[k] = running_metrics.get(k, 0) + v

                running_total += loss.item()
                validation_pbar.set_postfix({"val_loss": running_total / (step + 1)})

        validation_pbar.close()
        avg_loss_dict = {k: v / len(self.val_dataloader) for k, v in running_metrics.items()}
        return running_total / len(self.val_dataloader), avg_loss_dict

    def save_checkpoint(self, epoch, val_loss):
        checkpoint_path = os.path.join(self.checkpoint_dir, f"checkpoint_epoch_{epoch}.pth")
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'discriminator_state_dict': self.discriminator.state_dict() if self.discriminator else None,
            'optimizer_gen_state_dict': self.optimizer[0].state_dict(),
            'optimizer_disc_state_dict': self.optimizer[1].state_dict(),
            'val_loss': val_loss,
        }, checkpoint_path)

        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            self.epochs_no_improve = 0
            best_path = os.path.join(self.checkpoint_dir, "best_checkpoint.pth")
            torch.save(self.model.state_dict(), best_path)
        else:
            self.epochs_no_improve += 1

        checkpoints = sorted(glob.glob(os.path.join(self.checkpoint_dir, "checkpoint_epoch_*.pth")))
        if len(checkpoints) > 5:
            os.remove(checkpoints[0])

    def load_checkpoint(self):
        checkpoints = sorted(glob.glob(os.path.join(self.checkpoint_dir, "checkpoint_epoch_*.pth")))
        if not checkpoints: return
        checkpoint = torch.load(checkpoints[-1])
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer[0].load_state_dict(checkpoint['optimizer_gen_state_dict'])
        self.optimizer[1].load_state_dict(checkpoint['optimizer_disc_state_dict'])
        if self.discriminator and checkpoint['discriminator_state_dict']:
            self.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        self.start_epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['val_loss']
        print(f"-> Resumed KLAE from epoch {self.start_epoch}")

    def early_stop(self):
        return self.epochs_no_improve >= self.patience


class LDMTrainer:
    def __init__(self, model, train_dataloader, val_dataloader, optimizer,
                 scheduler, device, checkpoint_dir, source_ae, target_ae,
                 scale_factor_source=1.0, scale_factor_target=1.0, patience=10):

        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        
        # Modality Transfer Experts (Frozen)
        self.source_ae = source_ae.to(device).eval()
        self.target_ae = target_ae.to(device).eval()
        self.scale_source = scale_factor_source
        self.scale_target = scale_factor_target
        
        # Diffusion Components
        self.inferer = DiffusionInferer(scheduler)
        self.criterion = nn.MSELoss() # Standard for noise prediction
        
        os.makedirs(checkpoint_dir, exist_ok=True)
        self.best_val_loss = float('inf')
        self.patience = patience
        self.epochs_no_improve = 0
        self.start_epoch = 0
        self.scaler = GradScaler()
        self.use_amp = True
        self.save_images=4

    def train_epoch(self, num_epoch):
        self.model.train()
        running_loss = 0.0
        
        progress_bar = tqdm(enumerate(self.train_dataloader), desc=f"LDM Train Ep {num_epoch}", 
                            total=len(self.train_dataloader), ascii="○◔◑◕●", colour="#ff9f43", leave=False)

        for step, data in progress_bar:
            self.optimizer.zero_grad(set_to_none=True)
            
            # 1. Extract and Scale Latents
            with torch.no_grad():
                inputs_t1c = data["image"].to(self.device)
                inputs_t1w = data["source_image"].to(self.device)

                z_target_mu, z_target_sigma = self.target_ae.encode(inputs_t1c)
                z_source_mu, z_source_sigma = self.source_ae.encode(inputs_t1w)
                z_target = self.target_ae.sampling(z_target_mu, z_target_sigma)
                z_source = self.source_ae.sampling(z_source_mu, z_source_sigma)

                z_target = z_target * self.scale_target
                z_source = z_source * self.scale_source

            # 2. Forward Diffusion: Add Noise
            noise = torch.randn_like(z_target).to(self.device)
            timesteps = torch.randint(0, self.scheduler.num_train_timesteps, 
                                      (z_target.shape[0],), device=self.device).long()
            
            noisy_target = self.scheduler.add_noise(original_samples=z_target, noise=noise, timesteps=timesteps)

            # 3. Conditioning: Concatenate Source Prior
            # Input becomes [Batch, 128, H, W, D]
            b, c, h, w, d = z_source.shape
            context = z_source.view(b, c, -1).transpose(1, 2)

            #combined_input = torch.cat([noisy_target, z_source], dim=1)

            # 4. Predict Noise and Optimize
            with autocast(device_type='cuda', enabled=self.use_amp, dtype=torch.bfloat16):
                noise_pred = self.model(
                    x=noisy_target,         # Only the 64 noisy channels
                    timesteps=timesteps, 
                    context=context         # The 64 anchor channels as attention context
                )
                loss = self.criterion(noise_pred, noise)

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            running_loss += loss.item()
            progress_bar.set_postfix({"mse": running_loss / (step + 1)})
        progress_bar.close()

        return running_loss / len(self.train_dataloader), {"total": running_loss / len(self.train_dataloader)}

    @torch.no_grad()

    def validate_epoch(self, num_epoch):
        self.model.eval()
        running_loss = 0.0
        
        # We only need the first batch for visual synthesis
        val_iterator = iter(self.val_dataloader)
        first_batch = next(val_iterator)
        
        # 1. Run the Reverse Diffusion Test on the first batch
        # This is the time-consuming part, so we only do it once
        self.sample_and_save(first_batch, num_epoch, save_indices=self.save_images)

        # 2. (Optional) Run through the rest of the loader for MSE Loss only
        # If you want a global MSE curve, keep this. If not, just return after batch 1.
        val_bar = tqdm(enumerate(self.val_dataloader), desc=f"LDM Val Ep {num_epoch}", 
                       total=len(self.val_dataloader)-1, ascii="○◔◑◕●", colour="#ff6b6b", leave=False)
        for ind, batch in val_bar:
            inputs_t1c = batch["image"].to(self.device)
            inputs_t1w = batch["source_image"].to(self.device)
            
            z_target_mu, z_target_sigma = self.target_ae.encode(inputs_t1c)
            z_source_mu, z_source_sigma = self.source_ae.encode(inputs_t1w)
            z_target = self.target_ae.sampling(z_target_mu, z_target_sigma)
            z_source = self.source_ae.sampling(z_source_mu, z_source_sigma)

            z_target = z_target * self.scale_target
            z_source = z_source * self.scale_source

            noise = torch.randn_like(z_target).to(self.device)
            timesteps = torch.randint(0, self.scheduler.num_train_timesteps, (z_target.shape[0],), device=self.device).long()
            noisy_target = self.scheduler.add_noise(z_target, noise, timesteps)
            
            #combined_input = torch.cat([noisy_target, z_source], dim=1)
            b, c, h, w, d = z_source.shape
            context = z_source.view(b, c, -1).transpose(1, 2)
            noise_pred = self.model(
                x=noisy_target,         # Only the 64 noisy channels
                timesteps=timesteps, 
                context=context         # The 64 anchor channels as attention context
            )
            loss = self.criterion(noise_pred, noise)
            running_loss += loss.item()
            val_bar.set_postfix({"mse": running_loss / (ind + 1)})
        val_bar.close()

        avg_loss = running_loss / len(self.val_dataloader)
        return avg_loss, {"total": avg_loss}

    @torch.no_grad()


    def sample_and_save(self, batch, epoch, save_indices=None):
        """Samples the first batch via manual reverse diffusion and overwrites subject folders."""
        self.model.eval()
        idx = slice(0, save_indices) if isinstance(save_indices, int) else (save_indices or slice(None))
        inputs_t1c = batch["image"][idx].to(self.device)
        inputs_t1w = batch["source_image"][idx].to(self.device)
        paths = batch["path"][idx]
        
        # 1. Prepare the "Supervision" (T1w anchor)
        # Using the sampling method defined in your MONAI code
        z_source_mu, z_source_sigma = self.source_ae.encode(inputs_t1w)
        z_source = self.source_ae.sampling(z_source_mu, z_source_sigma)
        z_source = z_source * self.scale_source
        
        # 2. Initialize pure noise (The starting canvas)
        current_latent = torch.randn_like(z_source).to(self.device)
        
        # 3. Set the noise schedule (Use 50-100 for validation, 1000 for final results)
        self.scheduler.set_timesteps(num_inference_steps=1000)
        denoising_bar = tqdm(self.scheduler.timesteps, desc=f"Epoch {epoch} Sampling", ascii="○◔◑◕●", colour="#2a3a8b", leave=False)
        # 4. MANUAL DENOISING LOOP (The Supervision Step)
        for t in denoising_bar:
            # Concatenate the noisy T1c with the static T1w anchor
            # Shape: [B, 48+48=96, D, H, W]
            #model_input = torch.cat([current_latent, z_source], dim=1)
            b, c, h, w, d = z_source.shape
            context = z_source.view(b, c, -1).transpose(1, 2)
            
            # Predict noise for current timestep
            # Ensure t is a tensor of shape [B]
            t_tensor = torch.full((current_latent.shape[0],), t, device=self.device, dtype=torch.long)
            noise_pred = self.model(
                x=current_latent,         # Only the 64 noisy channels
                timesteps=t_tensor, 
                context=context         # The 64 anchor channels as attention context
            )
            step_output = self.scheduler.step(noise_pred, t, current_latent)
            
            # If it's a tuple, the first element is always the 'prev_sample'
            if isinstance(step_output, (tuple, list)):
                current_latent = step_output[0]
            else:
                current_latent = step_output.prev_sample
        denoising_bar.close()
        # 5. Decode final latent to pixel space
        recon_imgs = self.target_ae.decode(current_latent / self.scale_target)
        
        # 6. Individual Subject Loop (Overwriting Strategy)
        for i in range(recon_imgs.shape[0]):
            #subj_id = os.path.basename(paths[i])
            save_dir = os.path.join(self.checkpoint_dir, "latest_samples")
            os.makedirs(save_dir, exist_ok=True)
            
            # Overwrites 'synthetic.nii.gz' every epoch
            saver = SaveImage(output_dir=save_dir, output_ext=".nii.gz", 
                              output_postfix="synthetic", print_log=False)
            saver(recon_imgs[i].float().cpu())
            
            # Overwrites 'ground_truth.nii.gz' (Same file, keeps folder tidy)
            saver_gt = SaveImage(output_dir=save_dir, output_ext=".nii.gz", 
                                 output_postfix="ground_truth", print_log=False)
            saver_gt(inputs_t1c[i].float().cpu())

   
    def save_checkpoint(self, epoch, val_loss):
        checkpoint_path = os.path.join(self.checkpoint_dir, f"ldm_checkpoint_{epoch}.pth")
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': val_loss,
        }, checkpoint_path)

        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            self.epochs_no_improve = 0
            torch.save(self.model.state_dict(), os.path.join(self.checkpoint_dir, "best_ldm.pth"))
        else:
            self.epochs_no_improve += 1

        # Keep last 5 rotation
        checkpoints = sorted(glob.glob(os.path.join(self.checkpoint_dir, "ldm_checkpoint_*.pth")))
        if len(checkpoints) > 5:
            os.remove(checkpoints[0])

    def load_checkpoint(self):
        checkpoints = sorted(glob.glob(os.path.join(self.checkpoint_dir, "ldm_checkpoint_*.pth")))
        if not checkpoints: return
        checkpoint = torch.load(checkpoints[-1])
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_load_state_dict(checkpoint['optimizer_state_dict'])
        self.start_epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['val_loss']
        print(f"-> Resumed LDM from epoch {self.start_epoch}")
    def early_stop(self):
        return False
