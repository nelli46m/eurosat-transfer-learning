"""The backbone, the new head, freezing, batch norm, and the two learning rates.

Vocabulary:
    head     = the last Linear layer, which outputs the 10 class scores (new)
    backbone = everything else (convolutions, batch norms, residual blocks),
               learned on ImageNet when pretrained=True

This file is the core of the method and is written by hand; only the
architecture definitions and the ImageNet weights come from torchvision.
"""

import torch
import torch.nn as nn
import torchvision


def _new_linear(in_features, n_classes):
    """A fresh classifier: Xavier-uniform weights (the initialization for a
    layer followed by softmax / cross-entropy) and zero bias."""
    lin = nn.Linear(in_features, n_classes)
    nn.init.xavier_uniform_(lin.weight)
    nn.init.zeros_(lin.bias)
    return lin


def build_model(arch, pretrained, n_classes):
    """Return (model, head).  The ImageNet 1000-way layer is replaced by a new
    Linear(features, n_classes) layer in every case (also for scratch), so the
    three methods share exactly the same architecture."""
    if arch == "resnet18":
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = torchvision.models.resnet18(weights=w)
        model.fc = _new_linear(model.fc.in_features, n_classes)          # 512 -> 10
        head = model.fc
    elif arch == "mobilenet_v2":
        w = torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        model = torchvision.models.mobilenet_v2(weights=w)
        # classifier = Sequential(Dropout(0.2), Linear(1280, 1000)): keep the dropout
        model.classifier[1] = _new_linear(model.classifier[1].in_features, n_classes)
        head = model.classifier[1]
    else:
        raise ValueError(f"unknown arch {arch!r}")
    return model, head


def head_parameter_ids(head):
    return {id(p) for p in head.parameters()}


def backbone_parameters(model, head):
    ids = head_parameter_ids(head)
    return [p for p in model.parameters() if id(p) not in ids]


def freeze_backbone(model, head):
    """requires_grad=False on every backbone parameter.  Back-propagation then
    stops at the head: no gradient is computed for the backbone (and autograd
    does not even build the graph through it), and the optimizer never sees it."""
    for p in backbone_parameters(model, head):
        p.requires_grad = False
    for p in head.parameters():
        p.requires_grad = True


def set_bn_eval(model):
    """Every BatchNorm layer in eval mode; everything else stays as it is.

    In train mode BatchNorm normalizes with the statistics of the current batch
    and updates its running mean / variance.  With a frozen backbone those
    running statistics (estimated on 1.2 M ImageNet images) would drift towards
    our few satellite images while the weights around them stay fixed:
    freezing the weights but not the statistics would be half a freeze.
    Must be called AFTER model.train()."""
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


def count_params(model):
    """(trainable, frozen) number of scalar parameters."""
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    fr = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    return tr, fr


def param_groups(model, head, method, lr, lr_backbone=None):
    """The optimizer's parameter groups for each method.

    scratch  : one group, every parameter at lr (random initialization)
    frozen   : one group, the head only at lr (the backbone is not in the
               optimizer at all)
    finetune : TWO groups -- backbone at lr_backbone (small: the pretrained
               features should move only a little), head at lr (it starts
               from random and must move a lot)
    """
    head_params = list(head.parameters())
    if method == "scratch":
        return [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr, "name": "all"}]
    if method == "frozen":
        return [{"params": head_params, "lr": lr, "name": "head"}]
    if method == "finetune":
        if lr_backbone is None:
            raise ValueError("finetune needs lr_backbone")
        return [{"params": backbone_parameters(model, head), "lr": lr_backbone, "name": "backbone"},
                {"params": head_params, "lr": lr, "name": "head"}]
    raise ValueError(f"unknown method {method!r}")


def prepare(model, head, method):
    """Set requires_grad for the method (frozen: backbone off; others: all on)."""
    if method == "frozen":
        freeze_backbone(model, head)
    else:
        for p in model.parameters():
            p.requires_grad = True


def set_train_mode(model, method):
    """model.train(), and for the frozen method the BatchNorm layers in eval mode."""
    model.train()
    if method == "frozen":
        set_bn_eval(model)
