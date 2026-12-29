import torch
import torch.nn as nn
from torchvision import models


class MesoInceptionBaseline(nn.Module):
    """Base Paper Baseline: Frame-level CNN inspired by MesoInception-4."""

    def __init__(self, num_classes=2):
        super(MesoInceptionBaseline, self).__init__()
        self.conv1 = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(8)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2)

        self.conv2 = nn.Conv2d(8, 16, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm2d(16)

        self.fc1 = nn.Linear(16 * 32 * 32, 64)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        # Input shape: (Batch, 3, 128, 128)
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        x = x.view(x.size(0), -1)
        x = self.dropout(self.relu(self.fc1(x)))
        return self.fc2(x)


class HybridSpatialTemporalDetector(nn.Module):
    """Outperforming Architecture: Pretrained ResNet Spatial Extractor

    + Bidirectional LSTM Temporal Aggregator for Multi-Frame Sequences.
    """

    def __init__(
        self,
        sequence_length=8,
        hidden_dim=256,
        lstm_layers=1,
        num_classes=2,
        pretrained=True,
    ):
        super(HybridSpatialTemporalDetector, self).__init__()
        self.seq_len = sequence_length

        # Spatial Feature Extractor (Backbone)
        base_resnet = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT if pretrained else None
        )
        self.feature_dim = base_resnet.fc.in_features
        self.spatial_extractor = nn.Sequential(*list(base_resnet.children())[:-1])

        # Temporal Sequence Modeling
        self.lstm = nn.LSTM(
            input_size=self.feature_dim,
            hidden_size=hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
        )

        # Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        # Input shape: (Batch, Seq_Len, Channels, Height, Width)
        b, s, c, h, w = x.shape
        x = x.view(b * s, c, h, w)

        spatial_features = self.spatial_extractor(x)
        spatial_features = spatial_features.view(b, s, -1)  # (Batch, Seq_Len, 512)

        lstm_out, _ = self.lstm(spatial_features)
        # Sequence pooling: use mean of sequence representation
        pooled = torch.mean(lstm_out, dim=1)
        logits = self.classifier(pooled)
        return logits