from __future__ import annotations
import os, random, math, time, copy
from pathlib import Path
from dataclasses import dataclass
from typing import Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset, random_split
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class Simple_classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(1024, 2048)
        self.fc2 = nn.Linear(2048, 1024)
        self.fc3 = nn.Linear(1024, 512)
        self.fc4 = nn.Linear(512, 18)

    def forward(self, inputs):
        tensor = F.gelu(self.fc1(inputs))
        tensor = F.gelu(self.fc2(tensor))
        tensor = F.gelu(self.fc3(tensor))
        tensor = torch.sigmoid(self.fc4(tensor))
        return tensor

class SimpleCNN(nn.Module):

    def __init__(self):
        super().__init__()


        self.conv_block = nn.Sequential(
            nn.Conv1d(1,   32, kernel_size=7, stride=1, padding=3),  # (B, 32, 1024)
            nn.BatchNorm1d(32),
            nn.GELU(),

            nn.Conv1d(32, 64, kernel_size=5, stride=1, padding=2),   # (B, 64, 1024)
            nn.BatchNorm1d(64),
            nn.GELU(),

            nn.MaxPool1d(kernel_size=2),                             # (B, 64, 512)

            nn.Conv1d(64, 128, kernel_size=3, stride=1, padding=1),  # (B, 128, 512)
            nn.BatchNorm1d(128),
            nn.GELU(),

            nn.MaxPool1d(kernel_size=2),                             # (B, 128, 256)

            nn.Conv1d(128, 256, kernel_size=3, stride=1, padding=1), # (B, 256, 256)
            nn.BatchNorm1d(256),
            nn.GELU(),

            nn.MaxPool1d(kernel_size=2)                              # (B, 256, 128)
        )


        self.classifier = nn.Sequential(
            nn.Flatten(),                       # (B, 256*128 = 32768)
            nn.Linear(256 * 128, 512),
            nn.GELU(),
            nn.Linear(512, 18)
        )

    def forward(self, x):

        if x.dim() == 2:            # (B, 1024) → (B, 1, 1024)
            x = x.unsqueeze(1)
        x = self.conv_block(x)
        x = self.classifier(x)
        return torch.sigmoid(x)

class dropoutmlp(nn.Module):
    def __init__(self, dropout_p: float = 0.5):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Linear(1024, 2048),
            nn.GELU(),
            nn.Dropout(dropout_p),

            nn.Linear(2048, 1024),
            nn.GELU(),
            nn.Dropout(dropout_p),

            nn.Linear(1024, 512),
            nn.GELU(),
            nn.Dropout(dropout_p),

            nn.Linear(512, 18)
        )

    def forward(self, x):
        x = self.layers(x)
        return torch.sigmoid(x)

class dropoutCNN(nn.Module):
    """
    输入 : (B, 1024) 或 (B, 1, 1024)
    输出 : (B, 18) — 已 Sigmoid
    """

    def __init__(self, drop_conv: float = 0.2, drop_fc: float = 0.5):
        super().__init__()

        # ----------- 卷积块（含 Dropout） -----------
        self.conv_block = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, stride=1, padding=3),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Dropout(drop_conv),

            nn.Conv1d(32, 64, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(drop_conv),

            nn.MaxPool1d(kernel_size=2),           # → (B, 64, 512)

            nn.Conv1d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(drop_conv),

            nn.MaxPool1d(kernel_size=2),           # → (B, 128, 256)

            nn.Conv1d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(drop_conv),

            nn.MaxPool1d(kernel_size=2)            # → (B, 256, 128)
        )

        # ----------- 全连接分类器（含 Dropout） ------
        self.classifier = nn.Sequential(
            nn.Flatten(),                          # → (B, 256*128)
            nn.Linear(256 * 128, 512),
            nn.GELU(),
            nn.Dropout(drop_fc),
            nn.Linear(512, 18)
        )

    def forward(self, x):
        if x.dim() == 2:          # (B, 1024) → (B, 1, 1024)
            x = x.unsqueeze(1)
        x = self.conv_block(x)
        x = self.classifier(x)
        return torch.sigmoid(x)
