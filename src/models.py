"""Dua arsitektur yang dibandingkan: (1) Custom CNN dari nol, (2) MobileNetV2 transfer learning."""
import torch
import torch.nn as nn

from config import CLASSES, IMG_SIZE


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class CustomCNN(nn.Module):
    """Pendekatan A: CNN 4 blok konvolusi dilatih dari nol."""
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(_block(1, 32), _block(32, 64), _block(64, 128), _block(128, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Dropout(0.4), nn.Linear(256, num_classes))
        self.backbone_frozen = False

    def forward(self, x):
        return self.head(self.pool(self.features(x)).flatten(1))


class MobileNetV2Classifier(nn.Module):
    """Pendekatan B: backbone MobileNetV2 (ImageNet) sebagai ekstraktor fitur + head klasifikasi SENDIRI
    yang di-fine-tune. Input 1 kanal diulang menjadi 3 kanal."""
    def __init__(self, num_classes, pretrained=True):
        super().__init__()
        from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
        try:
            base = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None)
        except Exception as e:  # tanpa internet
            print(f"[WARN] bobot pretrained gagal diunduh ({e}); backbone dilatih dari awal.")
            base = mobilenet_v2(weights=None)
        self.features = base.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, num_classes))
        self.backbone_frozen = False

    def freeze_backbone(self, freeze=True):
        for p in self.features.parameters():
            p.requires_grad = not freeze
        self.backbone_frozen = freeze

    def forward(self, x):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        return self.head(self.pool(self.features(x)).flatten(1))


def build_model(name, num_classes, pretrained=True):
    if name == "custom":
        return CustomCNN(num_classes)
    if name == "mobilenet":
        return MobileNetV2Classifier(num_classes, pretrained)
    raise ValueError(name)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def save_checkpoint(path, model, name, **extra):
    torch.save({"name": name, "classes": CLASSES, "img_size": IMG_SIZE,
                "state_dict": model.state_dict(), **extra}, path)


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    model = build_model(ck["name"], len(ck["classes"]), pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    return model, ck
