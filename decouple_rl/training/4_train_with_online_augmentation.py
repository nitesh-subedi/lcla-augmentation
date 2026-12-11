#!/usr/bin/env python3
"""
Training with ON-THE-FLY image augmentation and CLIP embedding generation.

This script:
1. Loads raw images from rollouts
2. Applies aggressive augmentation during training
3. Generates CLIP embeddings on-the-fly
4. Trains VLM adapter with reconstruction + distillation

Advantage: Fast iteration, no need to pre-generate embeddings!
"""

import os
# Fix for HuggingFace Tokenizers parallelism warning/deadlock
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from pathlib import Path
from PIL import Image
from torchvision import transforms

# Add project root
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from decouple_rl.models.alignment_models import MLP
from embedding_generation.vlm_models import CLIPMatcher
from embedding_generation.prompt_builder import PromptBuilder


class GaussianNoise(object):
    """Add Gaussian noise to tensor."""
    def __init__(self, mean=0., std=1.):
        self.std = std
        self.mean = mean

    def __call__(self, tensor):
        return tensor + torch.randn(tensor.size()) * self.std + self.mean


def get_aggressive_augmentation():
    """Aggressive augmentation for single-scene generalization."""
    return transforms.Compose([
        transforms.ColorJitter(brightness=0.6, contrast=0.6, saturation=0.4, hue=0.1),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
        transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.5),
        transforms.RandomApply([
            transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 2.5))
        ], p=0.5),
        transforms.ToTensor(),
        transforms.RandomErasing(p=0.3, scale=(0.02, 0.15), ratio=(0.3, 3.3)),
        transforms.RandomApply([GaussianNoise(mean=0., std=0.08)], p=0.5),
        transforms.ToPILImage(),
    ])


class OnlineAugmentationDataset(Dataset):
    """Dataset that loads images and applies augmentation on-the-fly."""
    
    def __init__(self, data_dir, augment=True):
        print(f"\nLoading rollouts from: {data_dir}")
        
        self.data_dir = Path(data_dir)
        self.augment = augment
        self.aug_transform = get_aggressive_augmentation() if augment else None
        
        # Load all rollout files
        pt_files = sorted(self.data_dir.glob("*.pt"))
        print(f"Found {len(pt_files)} rollout files")
        
        self.samples = []
        prompt_builder = PromptBuilder()
        
        for pt_file in tqdm(pt_files, desc="Loading rollouts"):
            data = torch.load(pt_file, map_location='cpu', weights_only=False)
            info = data.get('info', {})
            
            # Get image
            image = info.get('rgb1')
            if image is None:
                image = info.get('rgb')
            if image is None:
                continue
            
            # Get goal name for prompt
            goal_names = info.get('goal_names')
            goal_name = goal_names[0] if isinstance(goal_names, list) else goal_names
            
            # Get all prompt variants
            variants = prompt_builder.get_all_prompt_variants(goal_name) if goal_name else []
            if not variants:
                continue
            
            # Store sample
            self.samples.append({
                'image': image,
                'priv': data['obs']['policy'].squeeze(0).numpy(),
                'actions': data['actions'].squeeze(0).numpy(),
                'prompts': [v['prompt'] for v in variants]
            })
        
        if self.samples:
            all_actions = np.stack([s['actions'] for s in self.samples])
            self.action_mean = torch.from_numpy(all_actions.mean(axis=0)).float()
            self.action_std = torch.from_numpy(all_actions.std(axis=0)).float()
            # Avoid division by zero
            self.action_std = torch.where(self.action_std < 1e-6, torch.ones_like(self.action_std), self.action_std)
            print(f"Dataset Action Stats:\n  Mean: {self.action_mean}\n  Std:  {self.action_std}")
        else:
            self.action_mean = None
            self.action_std = None

        print(f"Loaded {len(self.samples)} samples")
        print(f"Augmentation: {'ENABLED' if augment else 'disabled'}\n")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = sample['image']
        
        # Convert to PIL if needed
        if not isinstance(image, Image.Image):
            if isinstance(image, np.ndarray):
                image = Image.fromarray(image)
            elif isinstance(image, torch.Tensor):
                if image.ndim == 3 and image.shape[0] in [1, 3]:
                    image = transforms.ToPILImage()(image)
                else:
                    image = Image.fromarray(image.numpy().astype(np.uint8))
        
        # Apply augmentation
        if self.augment and self.aug_transform:
            image = self.aug_transform(image)
        
        # Random prompt selection
        prompt = np.random.choice(sample['prompts'])
        
        return {
            'image': image,
            'prompt': prompt,
            'priv': torch.from_numpy(sample['priv']),
            'actions': torch.from_numpy(sample['actions'])
        }


class StateDecoder(nn.Module):
    """Decoder: Z → Privileged State"""
    def __init__(self, z_dim=256, priv_dim=159, hidden=512, layers=6):
        super().__init__()
        self.net = MLP(z_dim, priv_dim, hidden=hidden, layers=layers, use_ln=False, dropout=0.1)
    
    def forward(self, z):
        return self.net(z)


def load_priv_adapter(ckpt_path, device):
    """Load frozen A_priv (teacher encoder)."""
    print(f"Loading A_priv from: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    
    encoder = nn.Sequential(
        nn.Linear(159, 512),
        nn.ELU(),
        nn.Linear(512, 256),
        nn.ELU(),
    ).to(device)
    
    state_dict = ckpt['model_state_dict']
    encoder_state = {
        '0.weight': state_dict['encoder.0.weight'],
        '0.bias': state_dict['encoder.0.bias'],
        '2.weight': state_dict['encoder.2.weight'],
        '2.bias': state_dict['encoder.2.bias'],
    }
    encoder.load_state_dict(encoder_state)
    
    for param in encoder.parameters():
        param.requires_grad = False
    encoder.eval()
    
    print("  ✓ A_priv loaded and frozen\n")
    return encoder


def load_frozen_action_head(ckpt_path, input_dim, output_dim, device):
    """Load pre-trained Action Head (Frozen Reference)."""
    print(f"Loading Frozen Action Head from: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location='cpu')
    config = ckpt['config']
    
    # Assuming standard MLP action head as per training scripts
    hidden_dim = config.get('hidden_dim', 128)
    head_z_dim = config['z_dim']
    
    if head_z_dim != input_dim:
         print(f"WARNING: Action Head expects z={head_z_dim}, but we have z={input_dim}. Adapt if necessary.")

    # Architecture
    action_head = nn.Sequential(
        nn.Linear(head_z_dim, hidden_dim), 
        nn.ELU(),
        nn.Linear(hidden_dim, output_dim)
    ).to(device)
    
    # Load weights
    state_dict = ckpt['state_dict']
    clean_state = {k.replace('net.', ''): v for k, v in state_dict.items()}
    action_head.load_state_dict(clean_state)
    
    # Freeze
    for param in action_head.parameters():
        param.requires_grad = False
    action_head.eval()
    print("  ✓ Action Head loaded and frozen")
    return action_head


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")
    
    # 1. Load A_priv (frozen teacher)
    a_priv = load_priv_adapter(args.priv_adapter_path, device)
    
    # 2. Load CLIP model
    print("Loading CLIP model...")
    clip_model = CLIPMatcher(device=device)
    clip_model.model.eval()  # Freeze CLIP backbone
    for param in clip_model.model.parameters():
        param.requires_grad = False
    print(f"  ✓ CLIP loaded (embedding dim: {clip_model.embedding_dim})\n")
    
    # 3. Load dataset
    dataset = OnlineAugmentationDataset(args.data_dir, augment=args.augment)
    
    # Dataset stats for action normalization
    act_mean = dataset.action_mean.to(device) if dataset.action_mean is not None else None
    act_std = dataset.action_std.to(device) if dataset.action_std is not None else None
    
    def collate_fn(batch):
        return {
            'image': [x['image'] for x in batch],
            'prompt': [x['prompt'] for x in batch],
            'priv': torch.stack([x['priv'] for x in batch]),
            'actions': torch.stack([x['actions'] for x in batch])
        }
        
    dataloader = DataLoader(
        dataset, 
        batch_size=args.batch_size, 
        shuffle=True, 
        num_workers=2, 
        pin_memory=True,
        collate_fn=collate_fn,
        persistent_workers=True
    )
    
    # 4. Initialize trainable models
    # Concatenating image + text features (no normalization)
    vlm_dim = clip_model.embedding_dim * 2  
    z_dim = 256
    
    a_vlm = MLP(
        vlm_dim, z_dim,
        hidden=args.hidden_dim,
        layers=args.num_layers,
        use_ln=args.use_ln,
        dropout=args.dropout
    ).to(device)
    
    decoder = StateDecoder(z_dim=z_dim, priv_dim=159, hidden=512).to(device)
    
    # Load Action Head (Optional)
    action_head = None
    if args.frozen_action_head:
        # Assuming 2 action dims for now (consistent with dataset)
        action_head = load_frozen_action_head(args.frozen_action_head, z_dim, 2, device)
    
    print(f"Model Architecture:")
    print(f"  CLIP:        {vlm_dim} (Concat Image+Text, Unnormalized)")
    print(f"  A_vlm:       {vlm_dim} → {z_dim} ({args.hidden_dim} hidden, {args.num_layers} layers)")
    print(f"  Decoder:     {z_dim} → 159")
    print(f"  A_priv:      159 → 256 (frozen)")
    if action_head:
        print(f"  ActionHead:  256 → 2 (Frozen, Weight={args.lam_action})")
    print("")
    
    # 5. Optimizer
    optimizer = torch.optim.AdamW(
        list(a_vlm.parameters()) + list(decoder.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs) if args.use_cosine_schedule else None
    
    # 6. Training loop
    global_step = 0
    best_recon_loss = float('inf')
    
    print("Starting Training...\n")
    
    for epoch in range(args.epochs):
        a_vlm.train()
        decoder.train()
        
        epoch_recon = 0.0
        epoch_cycle = 0.0
        epoch_align = 0.0
        epoch_action = 0.0
        batches = 0
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{args.epochs}")
        
        for batch in pbar:
            images = batch['image']
            prompts = batch['prompt']
            priv = batch['priv'].to(device)
            actions = batch['actions'].to(device)
            
            # Generate CLIP embeddings on-the-fly (Concat, Unnormalized)
            with torch.no_grad():
                # Process inputs
                img_inp = clip_model.processor(images=images, return_tensors="pt").to(device)
                txt_inp = clip_model.processor(text=prompts, return_tensors="pt", padding=True).to(device)
                
                # Get raw features (unnormalized)
                img_feat = clip_model.model.get_image_features(**img_inp)
                txt_feat = clip_model.model.get_text_features(**txt_inp)
                
                # Concatenate: [B, 512] + [B, 512] -> [B, 1024]
                vlm_emb = torch.cat([img_feat, txt_feat], dim=-1)
            
            # Forward through A_vlm
            z_vlm = a_vlm(vlm_emb)
            
            # 1. Reconstruction loss
            pred_priv = decoder(z_vlm)
            loss_recon = F.mse_loss(pred_priv, priv)
            
            # 2. Direct distillation (cycle loss)
            with torch.no_grad():
                z_teacher = a_priv(priv)
            loss_cycle = F.mse_loss(z_vlm, z_teacher)
            
            # 3. Action Loss (Auxiliary)
            loss_action = torch.tensor(0.0, device=device)
            if action_head is not None and act_mean is not None:
                pred_actions = action_head(z_vlm)
                # Normalize GT actions to match action head's training (Z-score)
                target_actions = (actions - act_mean) / act_std
                loss_action = F.mse_loss(pred_actions, target_actions)
            
            # Total loss
            loss = args.lam_recon * loss_recon + args.lam_cycle * loss_cycle + args.lam_action * loss_action
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Metrics
            with torch.no_grad():
                align_mse = F.mse_loss(z_vlm, z_teacher)
            
            epoch_recon += loss_recon.item()
            epoch_cycle += loss_cycle.item()
            epoch_align += align_mse.item()
            epoch_action += loss_action.item()
            batches += 1
            global_step += 1
            
            pbar.set_postfix({
                'recon': f"{loss_recon.item():.4f}",
                'cycle': f"{loss_cycle.item():.4f}",
                'loss_act': f"{loss_action.item():.4f}" if action_head else "0.0"
            })
        
        if scheduler:
            scheduler.step()
        
        # Epoch summary
        avg_recon = epoch_recon / batches
        avg_cycle = epoch_cycle / batches
        avg_align = epoch_align / batches
        avg_action = epoch_action / batches
        
        summary = f"\nEpoch {epoch+1}: Recon={avg_recon:.4f}, Cycle={avg_cycle:.4f}, Align={avg_align:.4f}"
        if action_head:
            summary += f", ActMSE={avg_action:.4f}"
        print(summary)
        
        # Save best
        if avg_recon < best_recon_loss:
            best_recon_loss = avg_recon
            save_path = os.path.join(args.output_dir, f"adapter.clip_online.z{z_dim}_best.pt")
            
            torch.save({
                'epoch': epoch + 1,
                'a_vlm_state_dict': a_vlm.state_dict(),
                'decoder_state_dict': decoder.state_dict(),
                'config': {'z_dim': z_dim, 'vlm_dim': vlm_dim},
                'best_recon_loss': best_recon_loss
            }, save_path)
            print(f"  ✓ Saved best: {save_path}\n")
    
    print("Training complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    parser.add_argument("--priv_adapter_path", type=str, required=True)
    parser.add_argument("--frozen_action_head", type=str, default=None, help="Path to frozen action head for aux loss")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="output")
    
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--use_ln", action="store_true")
    parser.add_argument("--dropout", type=float, default=0.3)
    
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--use_cosine_schedule", action="store_true")
    
    parser.add_argument("--lam_recon", type=float, default=1.0)
    parser.add_argument("--lam_cycle", type=float, default=1.0)
    parser.add_argument("--lam_action", type=float, default=1.0, help="Weight for auxiliary action loss")
    
    parser.add_argument("--augment", action="store_true", default=True)
    parser.add_argument("--no-augment", dest='augment', action="store_false")
    
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    
    train(args)
