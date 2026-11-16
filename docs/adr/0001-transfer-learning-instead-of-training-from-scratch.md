# ADR-0001: Transfer learning (torchvision) instead of training from scratch

## Status
Accepted

## Context
The dataset contains 829 images across 30 crop classes (21–39 per class). Training a
convolutional network from scratch on ~28 images per class would overfit immediately and
reach poor generalization. Compute is CPU-only in the target environment.

## Decision
Use torchvision pretrained backbones (default `resnet18`, alternatives `mobilenet_v3_small`,
`efficientnet_b0`) with the classification head replaced, and fine-tune in two stages:
frozen backbone for a few epochs (head only), then full fine-tuning at a lower learning rate.

## Consequences
- (+) High accuracy is reachable with minutes of CPU training instead of hours/days.
- (+) Three supported backbones let us trade accuracy vs. latency without redesign.
- (−) Model inherits ImageNet biases/features; domain gap to agricultural imagery remains.
- (−) Pretrained weight download is required once at training time (must be network-available).
