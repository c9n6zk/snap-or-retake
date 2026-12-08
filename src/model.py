"""The network: lab 4's SmallCNN, how the config builds it, and how a checkpoint gives it back.

The network returns a logit. Turning that into a usability prediction is the
job of src/loss.py, so that the loss and the prediction can never disagree.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

# lab 6: the statistics the ImageNet networks were trained with, per RGB channel
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# model.aux: the side outputs and their sizes (a standardised type size; two languages; five families)
AUX_OUTPUTS = {"size_pt": 1, "lang": 2, "family": 5}
# pooling "multi": the trunk positions whose outputs are pooled as well (after layer1-3 of a ResNet; after the
# stages 1-3 of a torchvision ConvNeXt, whose trunk interleaves stages and downsamplings; timm: stem, stages 0-2)
TAPS = {"resnet18": [4, 5, 6], "resnet34": [4, 5, 6], "resnet50": [4, 5, 6], "convnext": [1, 3, 5]}
AUX_CLASSES = {"lang": ["en", "hu"], "family": ["prose", "receipt", "sparse", "table", "twocol"]}


def conv_block(c_in: int, c_out: int, stride: int = 1, kernel: int = 3) -> nn.Sequential:
    """Convolution, BatchNorm, ReLU. No bias in the convolution: the norm would subtract it again."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel, stride=stride, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class SmallCNN(nn.Module):
    """Lab 4's network: a strided stem, conv-pool blocks, average and maximum pooling, one logit.

    The 7 x 7 stride-4 stem reads every pixel of the 768 px page and hands a
    192 px map to the blocks; that is what made 768 px affordable in lab 4.
    The pooling concatenates the mean over all positions ("how sharp is the
    page overall") with the maximum ("how strong is the strongest response
    anywhere"). The forward pass returns a logit; src/loss.py turns it into a
    prediction.

    The network standardises its own input with the mean and standard
    deviation of the training pixels, stored in the checkpoint, so that
    prediction cannot forget to do it.
    """

    def __init__(self, widths=(8, 16, 32, 64), stem_stride: int = 4, stem_kernel: int = 7,
                 dropout: float = 0.0, prior: float = 0.5):
        super().__init__()
        layers = [conv_block(1, widths[0], stride=stem_stride, kernel=stem_kernel)]
        for c_in, c_out in zip(widths[:-1], widths[1:], strict=True):
            layers += [conv_block(c_in, c_out), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * widths[-1], 1)
        self.register_buffer("in_mean", torch.tensor(0.5))
        self.register_buffer("in_std", torch.tensor(0.25))

        # He initialisation for the ReLU stack (lecture 4); the head starts
        # with tiny weights and its bias at logit(prior), so that step 0
        # predicts the training mean instead of 0.5.
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.constant_(self.head.bias, math.log(p / (1 - p)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features((x - self.in_mean) / self.in_std)
        f = torch.cat([f.mean((2, 3)), f.amax((2, 3))], dim=1)
        return self.head(self.drop(f)).squeeze(1)


def scale_stem(conv: nn.Conv2d, f: int) -> nn.Conv2d:
    """The network's first convolution for an input f times larger: kernel, stride and padding times f,
    each weight spread over an f x f block and divided by f².

    On an image f times larger it computes exactly what the original convolution computes on that
    image averaged over f x f blocks (an area downscale), so the network starts as the pretrained one
    at the lower resolution. Every layer after it sees maps of the same size as before (the page, the
    receptive fields, the compute), and only the first layer sees the finer pixels and can learn to use
    them: fine blur needs pixels, but a whole network at 1024 or 1536 px lost the sharp photographs
    (ConvNeXt-tiny 1024, ResNet-18 1536)."""
    new = nn.Conv2d(conv.in_channels, conv.out_channels, tuple(k * f for k in conv.kernel_size),
                    stride=tuple(s * f for s in conv.stride), padding=tuple(p * f for p in conv.padding),
                    bias=conv.bias is not None)
    with torch.no_grad():
        new.weight.copy_(conv.weight.repeat_interleave(f, 2).repeat_interleave(f, 3) / f ** 2)
        if conv.bias is not None:
            new.bias.copy_(conv.bias)
    return new


class TokenMap(nn.Module):
    """A timm vision transformer as a feature map: its patch tokens, prefix tokens dropped, laid back on the patch grid
    as (N, C, H/p, W/p), so that the head pools them as it pools a convolutional network's last stage. The input is
    padded to a multiple of the patch size (dynamic_img_pad). `norm_mean` and `norm_std` are its own pretraining's."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.patch = net.patch_embed.patch_size[0]
        self.norm_mean = tuple(net.pretrained_cfg.get("mean", IMAGENET_MEAN))
        self.norm_std = tuple(net.pretrained_cfg.get("std", IMAGENET_STD))

    def forward(self, x):
        t = self.net.forward_features(x)[:, self.net.num_prefix_tokens:]
        h, w = math.ceil(x.shape[-2] / self.patch), math.ceil(x.shape[-1] / self.patch)
        return t.transpose(1, 2).reshape(x.shape[0], -1, h, w)


def split_backbone(arch: str, pretrained: bool, stem_scale: int = 1,
                   drop_path: float | None = None) -> tuple[nn.Module, nn.Module, int]:
    """A torchvision ImageNet network cut in two: the trunk, the last stage(s), and the width of the output.

    ResNets (lab 6), and the EfficientNet and ConvNeXt families (extra E3). With `stem_scale` f > 1 the
    first convolution takes an input f times larger (`scale_stem`).

    `timm/<name>`: a ConvNeXt (v1 or v2) of the timm library with its own pretrained weights, e.g.
    timm/convnext_tiny.in12k_ft_in1k_384 (ImageNet-12k, then ImageNet-1k at 384 px) instead of
    torchvision's ImageNet-1k ones; cut the same way: the stem and stages 1-3, then stage 4, whose
    first layer is its downsampling. `drop_path` is its stochastic depth (0.1 when not given).

    `drop_path` given for a torchvision ConvNeXt sets its stochastic depth too; not given, torchvision's own
    default stays (tiny 0.1, small 0.4, base 0.5), which is what every ConvNeXt row before row 56 trained with."""
    if arch.startswith("timm/") and "vit" in arch:
        # a vision transformer (e.g. timm/vit_base_patch16_siglip_gap_512.v2_webli, SigLIP 2): the whole of it is the
        # trunk, its patch tokens the map; any input size, padded to the patch size
        import timm
        net = timm.create_model(arch[5:], pretrained=pretrained, num_classes=0, dynamic_img_size=True,
                                dynamic_img_pad=True, drop_path_rate=0.1 if drop_path is None else drop_path)
        return TokenMap(net), nn.Identity(), net.num_features
    if arch.startswith("timm/"):
        import timm                                     # only these configs need it
        net = timm.create_model(arch[5:], pretrained=pretrained, drop_path_rate=0.1 if drop_path is None else drop_path)
        if not (hasattr(net, "stem") and hasattr(net, "stages")):
            raise ValueError(f"{arch!r}: only timm networks with a stem and stages (the ConvNeXts)")
        if stem_scale > 1:
            net.stem[0] = scale_stem(net.stem[0], stem_scale)
        return nn.Sequential(net.stem, *net.stages[:-1]), net.stages[-1], net.num_features
    extra = {"stochastic_depth_prob": drop_path} if drop_path is not None and arch.startswith("convnext") else {}
    net = getattr(models, arch)(weights="DEFAULT" if pretrained else None, **extra)   # None: random weights
    if stem_scale > 1:
        if arch.startswith("resnet"):
            net.conv1 = scale_stem(net.conv1, stem_scale)
        elif arch.startswith(("efficientnet", "convnext")):
            net.features[0][0] = scale_stem(net.features[0][0], stem_scale)
        else:
            raise ValueError(f"stem_scale is not implemented for {arch!r}")
    if arch.startswith("resnet"):
        trunk = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool,
                              net.layer1, net.layer2, net.layer3)
        return trunk, net.layer4, net.fc.in_features
    if arch.startswith(("efficientnet", "convnext")):
        # lab 6, extra E3: `features` is a list of stages; the last, stride-32 stages are the tail
        return net.features[:6], net.features[6:], net.classifier[-1].in_features
    raise ValueError(f"unknown backbone {arch!r}")


class PretrainedCNN(nn.Module):
    """An ImageNet network with its classifier replaced by lab 4's head: one logit."""

    def __init__(self, arch: str = "resnet18", pretrained: bool = True, freeze: str = "none",
                 dropout: float = 0.0, prior: float = 0.5, pooling: str = "meanmax", stem_scale: int = 1,
                 drop_path: float | None = None, aux: dict | None = None, bins: int = 1):
        super().__init__()
        self.trunk, self.tail, width = split_backbone(arch, pretrained, stem_scale, drop_path)
        self.drop = nn.Dropout(dropout)
        # pooling "meanmax": lab 4's head, the mean and the maximum over positions. "attn": a third
        # vector too, the mean weighted by a learned attention over positions (a 1 x 1 convolution
        # and a softmax over the map), so that the head can look at where the damage is relative
        # to the text instead of the average or the worst response anywhere; starts at zero,
        # which is the plain mean, and learns where to look.
        self.pooling = pooling
        if pooling == "attn":
            self.attn = nn.Conv2d(width, 1, 1)
            nn.init.zeros_(self.attn.weight)
            nn.init.zeros_(self.attn.bias)
        # model.bins > 1: a distribution over that many bins from 0 to 1 instead of one logit (src/loss.py)
        # pooling "multi": the mean and maximum of the trunk's earlier stages too (strides 4/8/16 next to the last
        # stage's 32), each under its own LayerNorm, joined before the head: sharpness and texture live in the early
        # features, the last stage's are semantic and coarse (multi-level pooling as in HyperIQA, DBCNN, TOPIQ)
        self.taps, extra = [], 0
        if pooling == "multi":
            self.taps = [1, 2, 3] if arch.startswith("timm/") else TAPS[arch.split("_")[0]]
            with torch.no_grad():
                h, widths = torch.zeros(1, 3, 64, 64), []
                for i, block in enumerate(self.trunk):
                    h = block(h)
                    if i in self.taps:
                        widths.append(h.shape[1])
            self.level_norms = nn.ModuleList(nn.LayerNorm(2 * c) for c in widths)
            extra = 2 * sum(widths)
        # pooling "meanmaxstd": the standard deviation over positions as a third vector (how unevenly sharp the page is)
        self.head = nn.Linear((3 if pooling in ("attn", "meanmaxstd") else 2) * width + extra, max(1, int(bins)))
        # model.aux: side outputs trained on the training metadata (forward_aux; train.py), never inputs: the
        # type size, the language and the document family of the printed page, so that the features have to
        # say how big the text is and what kind of page it is, which decides how much blur the OCR survives.
        # The prediction (forward) does not use them; they start at zero.
        self.aux = nn.ModuleDict({k: nn.Linear(self.head.in_features, AUX_OUTPUTS[k]) for k in (aux or {})})
        for m in self.aux.values():
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        # the backbone's own pretraining statistics (a TokenMap carries them; everything else is ImageNet's)
        self.register_buffer("rgb_mean", torch.tensor(getattr(self.trunk, "norm_mean", IMAGENET_MEAN)).view(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor(getattr(self.trunk, "norm_std", IMAGENET_STD)).view(1, 3, 1, 1))

        # the head starts at zero weights with its bias at logit(prior), so that the
        # untrained network predicts exactly the training mean whatever the backbone's
        # feature scale (EfficientNet's pooled features are large: with SmallCNN's tiny
        # random weights its first predictions were off by 0.1-0.2; rows 6-10 were
        # trained with that tiny random start, a difference of the size of a seed)
        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        self._prior = p
        nn.init.zeros_(self.head.weight)
        if self.head.out_features == 1:
            nn.init.constant_(self.head.bias, math.log(p / (1 - p)))
        else:
            # an exponential tilt over the bin centres whose mean is the prior, found by bisection
            c = torch.linspace(0.0, 1.0, self.head.out_features)
            lo, hi = -100.0, 100.0
            for _ in range(100):
                beta = (lo + hi) / 2
                if float((torch.softmax(beta * c, 0) * c).sum()) < p:
                    lo = beta
                else:
                    hi = beta
            with torch.no_grad():
                self.head.bias.copy_(beta * c)

        # TASK 2a: the parts that do not learn
        self.frozen = {"none": [], "trunk": [self.trunk],
                       "backbone": [self.trunk, self.tail]}[freeze]
        for part in self.frozen:
            part.requires_grad_(False)

    def train(self, mode: bool = True) -> "PretrainedCNN":
        super().train(mode)
        for part in self.frozen:          # frozen BatchNorm keeps ImageNet's statistics
            part.eval()
        return self

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """The pooled feature vector of a batch of images: (N, 2·width), or (N, 3·width) with attention pooling."""
        # x: (N, 1, H, W) grey photographs in [0, 1], as Photos returns them, or (N, 3, H, W) in colour
        if x.shape[1] == 1:
            x = x.expand(-1, 3, -1, -1)
        x = (x - self.rgb_mean) / self.rgb_std
        early = []
        if self.taps:
            h = x
            for i, block in enumerate(self.trunk):
                h = block(h)
                if i in self.taps:
                    norm = self.level_norms[len(early)]
                    early.append(norm(torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1).float()).to(h.dtype))
            f = self.tail(h)
        else:
            f = self.tail(self.trunk(x))
        pooled = [f.mean((2, 3)), f.amax((2, 3))] + early
        if self.pooling == "meanmaxstd":
            pooled.append(f.float().std((2, 3)).to(f.dtype))
        if self.pooling == "attn":
            a = torch.softmax(self.attn(f).flatten(1).float(), dim=1)           # (N, H*W), sums to 1
            pooled.append((f.flatten(2).float() * a.unsqueeze(1)).sum(2).to(f.dtype))
        return torch.cat(pooled, dim=1)

    def forward_aux(self, x) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """The logit and the side outputs (model.aux), for training only."""
        f = self.features(x)
        return self.head(self.drop(f)).squeeze(1), {k: m(f) for k, m in self.aux.items()}

    def forward(self, x) -> torch.Tensor:
        if isinstance(x, dict):                 # a two-view model: see TwoViewCNN
            raise TypeError("this network takes one image; a config with data.tiles needs model.views: two")
        return self.head(self.drop(self.features(x))).squeeze(1)


class TwoViewCNN(PretrainedCNN):
    """The page twice: the whole page letterboxed (the global view, as PretrainedCNN sees it) and n
    windows of it at native resolution (the tiles, src/data.py `tiles`), through the same backbone.

    The global view says what the page is and how much of it is damaged, torn or cut off; the
    tiles say how sharp the ink is where it matters, which a page scaled to 768 px no longer
    shows (the error analysis: most of the error is between shots of one page by one person).
    The head sees the global feature vector, the mean over the tiles of their feature vectors and
    the maximum over the tiles (the sharpest and the blurriest window both count).
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        width = self.head.in_features                                   # 2·C or 3·C, per view
        # LayerNorm over the concatenated vector: the maxima over tiles of a ResNet's ReLU
        # features are tens, the global view's means are below one, and a 3·F-wide head on raw
        # scales saturated the sigmoid in Adam's first steps (the check could not overfit a batch)
        self.norm = nn.LayerNorm(3 * width)
        self.head = nn.Linear(3 * width, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, math.log(self._prior / (1 - self._prior)))

    def forward(self, x) -> torch.Tensor:
        g = self.features(x["global"])                                  # (N, F)
        t = x["tiles"]                                                  # (N, n, C, s, s)
        n = t.shape[1]
        ft = self.features(t.flatten(0, 1)).view(t.shape[0], n, -1)     # (N, n, F)
        f = self.norm(torch.cat([g, ft.mean(1), ft.amax(1)], dim=1).float())
        return self.head(self.drop(f)).squeeze(1)


def build_model(cfg: dict, prior: float = 0.5, pretrained: bool = True) -> nn.Module:
    """The network the config names. `pretrained=False` only skips the ImageNet download
    (load_checkpoint overwrites every weight anyway)."""
    m = cfg["model"]
    name = m.get("name", "smallcnn")
    if name == "smallcnn":
        return SmallCNN(m["widths"], m["stem_stride"], m["stem_kernel"], m["dropout"], prior)
    cls = TwoViewCNN if m.get("views", "one") == "two" else PretrainedCNN
    return cls(name, pretrained=pretrained and m.get("pretrained", True),
               freeze=m.get("freeze", "none"), dropout=m.get("dropout", 0.0), prior=prior,
               pooling=m.get("pooling", "meanmax"), stem_scale=int(m.get("stem_scale", 1)),
               drop_path=None if m.get("drop_path") is None else float(m["drop_path"]), aux=m.get("aux"), bins=int(m.get("bins", 1)))


def load_checkpoint(path: str | Path) -> tuple[nn.Module, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg, pretrained=False)
    model.load_state_dict(ck["state_dict"])
    return model, cfg
