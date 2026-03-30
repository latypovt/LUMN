import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

class ConvGRU3dCell(nn.Module):
    def __init__(self, channels, kernel_size=3):
        super().__init__()
        padding = kernel_size // 2
        self.gates = nn.Conv3d(channels * 2, channels * 2, kernel_size, padding=padding)
        self.candidate = nn.Conv3d(channels * 2, channels, kernel_size, padding=padding)

    def forward(self, xt, h):
        combined = torch.cat([xt, h], dim=1)
        gates = torch.sigmoid(self.gates(combined))
        r, z = gates.chunk(2, dim=1)
        n = torch.tanh(self.candidate(torch.cat([xt, r * h], dim=1)))
        return (1 - z) * n + z * h

class ConvLSTM3dCell(nn.Module):
    def __init__(self, channels, kernel_size=3):
        super().__init__()
        padding = kernel_size // 2
        self.gates = nn.Conv3d(channels * 2, channels * 4, kernel_size, padding=padding)

    def forward(self, xt, h, c):
        combined = torch.cat([xt, h], dim=1)
        i, f, g, o = self.gates(combined).chunk(4, dim=1)
        c_next = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h_next = torch.sigmoid(o) * torch.tanh(c_next)
        return h_next, c_next

class RecurrentBottleneck(nn.Module):
    def __init__(self, channels, num_layers=1, rnn_type="GRU", use_checkpoint=False):
        super().__init__()
        self.num_layers = num_layers
        self.rnn_type = rnn_type
        self.use_checkpoint = use_checkpoint
        
        if rnn_type == "GRU":
            self.cells = nn.ModuleList([ConvGRU3dCell(channels) for _ in range(num_layers)])
        elif rnn_type == "LSTM":
            self.cells = nn.ModuleList([ConvLSTM3dCell(channels) for _ in range(num_layers)])
        else:
            raise ValueError("rnn_type must be 'GRU' or 'LSTM'")

    def forward(self, x):
        b, t, c_in, h_s, w_s, d_s = x.shape
        h = [torch.zeros(b, c_in, h_s, w_s, d_s, device=x.device) for _ in range(self.num_layers)]
        # LSTM needs a second state
        c = [torch.zeros(b, c_in, h_s, w_s, d_s, device=x.device) for _ in range(self.num_layers)] if self.rnn_type == "LSTM" else None
        
        outputs = []
        for i in range(t):
            input_t = x[:, i, ...]
            for l in range(self.num_layers):
                if self.rnn_type == "GRU":
                    args = (self.cells[l], input_t, h[l])
                    h[l] = checkpoint(*args, use_reentrant=False) if self.use_checkpoint and input_t.requires_grad else self.cells[l](input_t, h[l])
                else:
                    args = (self.cells[l], input_t, h[l], c[l])
                    h[l], c[l] = checkpoint(*args, use_reentrant=False) if self.use_checkpoint and input_t.requires_grad else self.cells[l](input_t, h[l], c[l])
                input_t = h[l]
            outputs.append(h[-1].unsqueeze(1))
        return torch.cat(outputs, dim=1)