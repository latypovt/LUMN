import matplotlib.pyplot as plt
import json
import os
import seaborn as sns
import numpy as np
import os
import json
import matplotlib.pyplot as plt
import seaborn as sns
import torch


class Monitoring:
    def __init__(self, model_dir, model_type):
        self.log_dir = os.path.join(model_dir, "logs")
        os.makedirs(self.log_dir, exist_ok=True)
        self.model_type = model_type
        self.train_logs = {}  # dict of lists
        self.val_logs = {}

        log_path = os.path.join(self.log_dir, "loss_log.json")
        if os.path.exists(log_path):
            with open(log_path, "r") as f:
                log_data = json.load(f)
            self.train_logs = log_data.get("train_logs", {})
            self.val_logs = log_data.get("val_logs", {})

    def log_loss(self, train_loss_dict, val_loss_dict):
        for key, value in train_loss_dict.items():
            self.train_logs.setdefault(key, []).append(value)
        for key, value in val_loss_dict.items():
            self.val_logs.setdefault(key, []).append(value)
        self._save_log()

    def _save_log(self):
        log_data = {
            "train_logs": self.train_logs,
            "val_logs": self.val_logs
        }
        with open(os.path.join(self.log_dir, "loss_log.json"), "w") as f:
            json.dump(log_data, f, indent=2)

    def plot_loss(self):
        all_keys = list(self.train_logs.keys())
        n_keys = len(all_keys)
        n_cols = 2
        n_rows = (n_keys + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows))
        axes = axes.flatten()

        for i, key in enumerate(all_keys):
            ax = axes[i]
            train_vals = self.train_logs.get(key, [])
            val_vals = self.val_logs.get(key, None)

            if train_vals:
                sns.lineplot(x=range(len(train_vals)), y=train_vals, label=f"Train {key}", ax=ax)
            if val_vals:
                sns.lineplot(x=range(len(val_vals)), y=val_vals, label=f"Val {key}", ax=ax)

            ax.set_title(f"{key} Loss")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss")
            ax.legend()
            ax.grid(True)
            sns.despine(ax=ax, top=True, right=True)
    

        # Hide any unused subplots
        for j in range(i + 1, len(axes)):
            axes[j].axis('off')

        fig.suptitle("Training and Validation Losses", fontsize=16)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(os.path.join(self.log_dir, "loss_curves.png"))
        plt.close()




def plot_matrices(sc_matrix, fc_matrix, save_path=None):
    fig, axs = plt.subplots(1, 2, figsize=(17, 7))
    sns.heatmap(sc_matrix, cmap='coolwarm', ax=axs[0])
    sns.heatmap(fc_matrix, cmap='coolwarm', ax=axs[1])
    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.show()


def compute_active_units(z, threshold=0.01):
    """
    Measures if any part of the 3D latent map varies across the batch.
    z: (Batch, Channels, D, H, W)
    """
    # 1. Calculate variance of each voxel across the BATCH
    # Result shape: (Channels, D, H, W)
    voxel_wise_variance = torch.var(z, dim=0) 
    
    # 2. Find the MAXIMUM variance in each channel's map
    # If even one voxel is "alive," the channel is active.
    # Result shape: (Channels,)
    max_var_per_channel = voxel_wise_variance.view(z.shape[1], -1).max(dim=1).values
    
    active_units = (max_var_per_channel > threshold).sum().item()
    return active_units, z.shape[1], max_var_per_channel

def monitor_sparsity(z, active_thresh=0.05, dead_thresh=0.001):
    """
    z: (Batch, 64, D, H, W)
    """
    # 1. Calculate max voxel-wise variance per channel across batch
    voxel_vars = torch.var(z, dim=0) 
    max_pulse = voxel_vars.view(z.shape[1], -1).max(dim=1).values
    
    # 2. Categorize channels
    active = (max_pulse > active_thresh).sum().item()   # Anatomy Scaffold
    dead = (max_pulse < dead_thresh).sum().item()       # Pruned Slack
    zombies = 64 - (active + dead)                      # "Undecided" Units
    
    return active, dead, zombies, max_pulse
