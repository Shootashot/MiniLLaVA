# 🌋 Mini-LLaVA: A Minimal Implementation of LLaVA

[English](README.md) | [中文](README_zh.md)

**Mini-LLaVA** 是一个用于入门和研究的轻量级多模态大模型（LMM）实现。它从零构建了 LLaVA 架构，将强大的视觉编码器 **SigLIP** 与轻量级语言模型 **Qwen2.5-0.5B** 结合，支持多轮图文对话。

**Mini-LLaVA** is a lightweight implementation of the Large Language and Vision Assistant (LLaVA) built from scratch. It connects the **SigLIP** vision encoder with the **Qwen2.5-0.5B** LLM, enabling visual instruction tuning on consumer-grade GPUs.

## 🚀 Features (特性)

* **Architecture**: 
    * Vision Encoder: `google/siglip-so400m-patch14-384`
    * LLM: `Qwen/Qwen2.5-0.5B-Instruct`
    * Connector: 2-layer MLP Projector
* **Training Pipeline**:
    * Stage 1: Pretraining (Feature Alignment)
    * Stage 2: Visual Instruction Tuning (SFT with LoRA)
* **Efficient**: Optimized for training on single GPU (e.g., RTX 3090/4090) using PEFT/LoRA.

## 📂 Directory Structure (目录结构)

```text
Mini-LLaVA/
├── data/               # Data processing scripts (only code, no images)
├── models/             # Model definition (SigLIP + Qwen connector)
├── src/                # Training and inference scripts
├── weights/            # (Local only) Pretrained weights
└── output/             # (Local only) Training checkpoints