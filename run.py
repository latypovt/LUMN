import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, ScaleIntensityd,
    ResizeWithPadOrCropd, ScaleIntensityRangePercentilesd, Lambda,LambdaD,CopyItemsd,ThresholdIntensityd
)
from monai.data import Dataset, CacheDataset, DistributedSampler
import glob
from trainer import KLTrainer, LDMTrainer
from utilities import Monitoring, fMRIManifestDataset, LatentStats, TemporalDemeand
from models import AutoencoderKLModel, DiffusionUNet, StabilizedPatchDiscriminator, RecurrentKLAEModel, PureDynamicKLAEModel
from monai.losses import PatchAdversarialLoss, PerceptualLoss
from tqdm.auto import tqdm
from monai.networks.schedulers import DDPMScheduler
import warnings
import os
import argparse



warnings.filterwarnings(
    "ignore",
    message=".*`torch.cuda.amp.autocast*",
    category=FutureWarning
)

def print_filename(data):
    # 'image' is the key in your dictionary-based transform
    print(f"Attempting to load: {data['image']}")
    return data

def print_filename_success(data):
    # 'image' is the key in your dictionary-based transform
    print(f"Successfully loaded: {data['subject']}")
    return data


def load_ae_for_ldm(model_dir, device, in_channels=16):
    """Utility to load a frozen multi-channel AE for LDM modality transfer."""
    ae_wrapper = AutoencoderKLModel(model_dir)
    # CONFIG: Match the fMRI window size (16)
    model, _ = ae_wrapper.get_model_and_criterion(in_channels=in_channels)
    checkpoint_path = os.path.join(model_dir, "best_checkpoint.pth")
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        print(f"-> Loaded frozen fMRI-AE from {checkpoint_path}")
    else:
        raise FileNotFoundError(f"Missing AE checkpoint in {model_dir}")
    
    model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model

def main(npy_root, batch_size, num_epochs, learning_rate, patience, model_type, resume_training, model_dir, source_dir, target_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_ldm = (model_type == "ldm")
    
    # 1. fMRI Dataset Initiation (Strategic Subject-Wise Splitting)
    dataset_factory = fMRIManifestDataset(npy_root, split_ratio=0.8)
    dataset_paths_train = dataset_factory.get_dataset(dataset_type='train')
    dataset_paths_val = dataset_factory.get_dataset(dataset_type='val')

    keys = ["image"]
    base_transforms = Compose([
        LoadImaged(keys=keys, reader="NibabelReader"),
        
        # Respect the 16-frame sequence by treating time as the leading dim
        EnsureChannelFirstd(keys=keys, channel_dim=-1), 
        
        # Native Space alignment: 96^3 is the sweet spot for Swin windows
        ResizeWithPadOrCropd(keys=keys, spatial_size=(96, 96, 96), mode="constant"),
        
        # Since you said data is preprocessed, we just ensure it's in [0, 1] range
        # This prevents gradient explosion in the MSE loss
        ScaleIntensityd(keys=keys),
        # Anatomical Mask logic (still useful for calculating loss only on brain voxels)
        CopyItemsd(keys=keys, names=["mask"]),
        LambdaD(keys=["mask"], func=lambda x: torch.mean(x, dim=0, keepdim=True)),
        ThresholdIntensityd(keys=["mask"], threshold=0.1, above=True, cval=0.0),
        
    ])

    scale_tranform = Compose([TemporalDemeand(keys=keys)])


    # Final Composition
    train_transforms = Compose([
        base_transforms,
        scale_tranform
    ])
    val_transforms = Compose([
        base_transforms,
        scale_tranform
    ])

    train_dataset = Dataset(data=dataset_paths_train, transform=train_transforms)
    val_dataset = Dataset(data=dataset_paths_val, transform=val_transforms)
    
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=1, pin_memory=True)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, num_workers=1, pin_memory=True)

    if model_type == "klae":
        #ae_wrapper = RecurrentKLAEModel(model_dir)
        ae_wrapper = PureDynamicKLAEModel(model_dir)
        model, criterion = ae_wrapper.get_model_and_criterion()
        model = model.to(device)

        discriminator = StabilizedPatchDiscriminator(
            spatial_dims=3, channels=64, num_layers_d=3, in_channels=16, 
            norm='INSTANCE'
        ).to(device)
        
        adv_criterion = PatchAdversarialLoss(criterion="bce")
        loss_perceptual = PerceptualLoss(spatial_dims=3, network_type="alex", is_fake_3d=True, fake_3d_ratio=0.1).to(device)

        # Optimizer Setup: AdamW with 0.01 weight decay on Discriminator (The Playmaker)
        optimizer_g = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
        optimizer_d = optim.AdamW(discriminator.parameters(), lr=learning_rate, weight_decay=0.01)

        trainer = KLTrainer(
            model=model, train_dataloader=train_dataloader, val_dataloader=val_dataloader,
            criterion=criterion, optimizer=(optimizer_g, optimizer_d), device=device,
            checkpoint_dir=model_dir, patience=patience, discriminator=discriminator,
            adv_criterion=adv_criterion, perc_criterion=loss_perceptual, transforms=scale_tranform
        )

    elif model_type == "ldm":
        source_ae = load_ae_for_ldm(source_dir, device, in_channels=16)
        target_ae = load_ae_for_ldm(target_dir, device, in_channels=16)
        
        stat_tool = LatentStats(device)
        scale_f_s = stat_tool.compute_scale_factor(source_ae, train_dataloader, 'image')
        scale_f_t = stat_tool.compute_scale_factor(target_ae, train_dataloader, 'image')
        
        diffusion_model = DiffusionUNet(model_dir)
        model, _ = diffusion_model.get_model_and_criterion()
        model = model.to(device)
        
        scheduler = DDPMScheduler(num_train_timesteps=1000)
        optimizer = optim.AdamW(model.parameters(), lr=learning_rate)

        trainer = LDMTrainer(
            model=model, train_dataloader=train_dataloader, val_dataloader=val_dataloader,
            optimizer=optimizer, scheduler=scheduler, device=device,
            checkpoint_dir=model_dir, source_ae=source_ae, target_ae=target_ae,
            scale_factor_source=scale_f_s, scale_factor_target=scale_f_t, patience=patience
        )

    # 3. Unified Training & Monitoring Loop
    monitoring = Monitoring(model_dir, model_type)
    if resume_training: 
        trainer.load_checkpoint()
        
    exp_progress = tqdm(range(trainer.start_epoch, num_epochs), desc="Training Progress", ascii=" ▖▘▝▗▚▞█", colour="green")
    for epoch in exp_progress:
        if epoch < trainer.start_epoch: continue
        
        train_loss, train_loss_dict = trainer.train_epoch(epoch)
        val_loss, val_loss_dict = trainer.validate_epoch(epoch)
        
        monitoring.log_loss(train_loss_dict, val_loss_dict)
        monitoring.plot_loss()

        if (epoch + 1) % 2 == 0:
            trainer.save_checkpoint(epoch + 1, val_loss)

        if trainer.early_stop(): 
            print("-> Early stopping triggered.")
            break

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Kaka-Style rs-fMRI Spatio-Temporal KLAE/LDM")
    parser.add_argument("--training_data", default='/hpf/projects/gibrahim/tlatypov/FunctionalManifolds/data', help="Path to preprocessed NPY chunks")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--model_type", choices=["klae", "ldm"], default="klae")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--model_dir", default="./fmri_klae_dir")
    parser.add_argument("--source_dir", help="Frozen fMRI-AE dir (Source for LDM)")
    parser.add_argument("--target_dir", help="Frozen fMRI-AE dir (Target for LDM)")
    
    args = parser.parse_args()
    main(args.training_data, args.batch_size, args.num_epochs, args.learning_rate, 
         args.patience, args.model_type, args.resume, args.model_dir, 
         args.source_dir, args.target_dir)