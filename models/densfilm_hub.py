"""
Hugging Face Hub wrapper for DensitySwinSaliency (DensFiLM).

Subclasses the training model directly so state-dict keys are unchanged —
a `checkpoints/*/best.pth` produced by train.py loads without remapping.

    from models.densfilm_hub import DensFiLM
    model = DensFiLM.from_pretrained("aniskhan25/densfilm-crowdfix").eval()
"""

import torch
from huggingface_hub import PyTorchModelHubMixin

from models.density_swin_saliency import DensitySwinSaliency

# SP = sparse, DF = dense-flow, DC = dense-congested
DENSITY_LABELS = {0: "SP", 1: "DF", 2: "DC"}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DensFiLM(
    DensitySwinSaliency,
    PyTorchModelHubMixin,
    repo_url="https://github.com/aniskhan25/crowdfix-saliency",
    paper_url="https://arxiv.org/abs/2607.25465",
    license="mit",
    tags=["video-saliency", "crowd-analysis", "film", "video-swin", "crowdfix"],
):
    """DensFiLM: Swin3D-S + bottleneck FiLM conditioned on crowd density.

    Args:
        dropout: bottleneck Dropout2d probability (0.5 during training).
        pretrained_backbone: load Kinetics-400 Swin3D-S weights. Keep False
            when loading from the Hub — those weights are already in the
            checkpoint, and True would trigger a needless torchvision download.
        clip_len: temporal frames per clip the checkpoint was trained at.
        frame_size: (H, W) the checkpoint was trained at.
    """

    def __init__(
        self,
        dropout: float = 0.5,
        pretrained_backbone: bool = False,
        clip_len: int = 8,
        frame_size: tuple[int, int] = (224, 384),
    ):
        super().__init__(pretrained=pretrained_backbone, dropout=dropout)
        self.clip_len = clip_len
        self.frame_size = tuple(frame_size)

    def forward(
        self, x: torch.Tensor, density: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, 3, T, H, W) ImageNet-normalised clip.
            density: (B,) int64 in {0,1,2}. If None, the model's own density
                head supplies the label — the self-derived setting reported in
                the paper (ΔNSS ≤ 0.001 vs ground-truth labels).

        Returns:
            saliency: (B, 1, H, W) in [0, 1]
            logits:   (B, 3) raw density-class scores
        """
        if density is not None:
            return super().forward(x, density)

        # Mirror the parent forward, but derive the density label from the
        # model's own head so encoding happens only once.
        H, W = x.shape[-2], x.shape[-1]

        f = self.patch_embed(x)
        f = self.pos_drop(f)
        f = self.encoder(f)
        f = self.norm(f)
        f = f.permute(0, 4, 1, 2, 3).mean(dim=2)

        logits = self.density_head(f.mean(dim=(-2, -1)))

        f = self.bottleneck_drop(f)
        emb = self.density_emb(logits.argmax(dim=1))
        f = self.film(f, emb)

        f = self.dec5(self.dec4(self.dec3(self.dec2(self.dec1(f)))))

        out = self.head(f)
        if out.shape[-2:] != (H, W):
            out = torch.nn.functional.interpolate(
                out, size=(H, W), mode="bilinear", align_corners=False
            )
        return out, logits
