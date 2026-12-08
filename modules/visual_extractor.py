"""X-ray Encoder: anatomical Segmentor and the shared visual feature extractor."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models


class ResidualEncoder(nn.Module):
    def __init__(self, architecture, weights_file=None):
        super().__init__()
        constructor = getattr(models, architecture)
        # No pretrained weights are fetched during construction.
        network = constructor()
        if weights_file is not None:
            network.load_state_dict(torch.load(weights_file, map_location='cpu'), strict=True)
        self.stem = nn.Sequential(network.conv1, network.bn1, network.relu)
        self.pool = network.maxpool
        self.stages = nn.ModuleList([network.layer1, network.layer2, network.layer3, network.layer4])

    def forward(self, radiograph):
        features = [self.stem(radiograph)]
        hidden = self.pool(features[0])
        for stage in self.stages:
            hidden = stage(hidden)
            features.append(hidden)
        return features


class Segmentor(nn.Module):
    """ResNet encoder and a five-stage U-Net decoder; four independent mask logits."""
    def __init__(self, small=False):
        super().__init__()
        self.encoder = ResidualEncoder("resnet18" if small else "resnet50")
        channels = [64, 64, 128, 256, 512] if small else [64, 256, 512, 1024, 2048]
        previous = channels[-1]
        self.decoder = nn.ModuleList()
        for skip, out in zip(list(reversed(channels[:-1])) + [0], [256, 128, 64, 32, 16]):
            self.decoder.append(nn.Sequential(
                nn.Conv2d(previous + skip, out, 3, padding=1, bias=False),
                nn.BatchNorm2d(out), nn.ReLU(inplace=True),
                nn.Conv2d(out, out, 3, padding=1, bias=False),
                nn.BatchNorm2d(out), nn.ReLU(inplace=True),
            ))
            previous = out
        self.mask_head = nn.Conv2d(16, 4, 1)

    def forward(self, radiograph):
        features = self.encoder(radiograph)
        global_features = features[-1]
        hidden = global_features
        for block, skip in zip(self.decoder[:-1], reversed(features[:-1])):
            hidden = F.interpolate(hidden, size=skip.shape[-2:], mode="nearest")
            hidden = block(torch.cat((hidden, skip), dim=1))
        local_features = self.decoder[-1](F.interpolate(hidden, size=radiograph.shape[-2:], mode="nearest"))
        return self.mask_head(local_features), global_features, local_features


class VisualFeatureExtractor(nn.Module):
    def __init__(self, small=False, weights_file=None):
        super().__init__()
        self.encoder = ResidualEncoder("resnet18" if small else "resnet101", weights_file)

    def forward(self, image):
        patches = self.encoder(image)[-1]
        return patches.flatten(2).transpose(1, 2), patches.mean(dim=(2, 3))
