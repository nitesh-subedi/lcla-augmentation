#!/usr/bin/env python3
"""
Standalone script to test image patch and text embedding generation with SigLIP-2.

This script generates embeddings similar to 5_train_cross_attention.py but in a 
standalone way for rapid testing. Uses google/siglip2-base-patch16-224.

Usage:
    python test_siglip2_embeddings.py --image_path /path/to/image.jpg --text "Navigate to the red chair"
    python test_siglip2_embeddings.py --data_dir /path/to/rollouts --num_samples 5
"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import sys
import argparse
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

# Add project root
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from transformers import AutoTokenizer, AutoImageProcessor, AutoModel
from embedding_generation.prompt_builder import PromptBuilder


class GaussianNoise(object):
    """Add Gaussian noise to tensor."""
    def __init__(self, mean=0., std=1.):
        self.std = std
        self.mean = mean

    def __call__(self, tensor):
        return tensor + torch.randn(tensor.size()) * self.std + self.mean


def get_aggressive_augmentation():
    """
    EXTREME environment-invariant augmentation for single-environment training.
    Same as used in 5_train_cross_attention.py
    """
    return transforms.Compose([
        transforms.RandomResizedCrop(
            size=(224, 224), 
            scale=(0.5, 1.0),
            ratio=(0.8, 1.2),
        ),
        transforms.ColorJitter(
            brightness=0.6,
            contrast=0.6,
            saturation=0.6,
            hue=0.2
        ),
        transforms.RandomAutocontrast(p=0.4),
        transforms.RandomEqualize(p=0.3),
        transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.4),
        transforms.GaussianBlur(kernel_size=7, sigma=(0.1, 3.0)),
        transforms.RandomGrayscale(p=0.2),
        transforms.RandomPerspective(distortion_scale=0.3, p=0.5),
        transforms.ToTensor(),
        GaussianNoise(0., 0.1),
        transforms.RandomErasing(
            p=0.3,
            scale=(0.02, 0.15),
            ratio=(0.3, 3.3),
            value='random'
        ),
    ])


class SigLIP2EmbeddingGenerator:
    """Generate image patches and text embeddings using SigLIP-2."""
    
    def __init__(self, model_name="google/siglip2-base-patch16-224", device='cuda', augment=False):
        """
        Initialize SigLIP-2 model.
        
        Args:
            model_name: HuggingFace model identifier
            device: 'cuda' or 'cpu'
            augment: Whether to apply aggressive augmentation
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.augment = augment
        
        print(f"Loading SigLIP-2 ({model_name})...")
        # self.processor = AutoProcessor.from_pretrained(model_name)
        # Use separate tokenizer and image processor to avoid AutoProcessor issues with SigLIP-2
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.image_processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        
        # Freeze model (for consistency with training script)
        for p in self.model.parameters():
            p.requires_grad = False
        
        # Determine embedding dimensions
        if "base" in model_name:
            self.text_dim = 768
            self.image_dim = 768
        elif "so400m" in model_name:
            self.text_dim = 1152
            self.image_dim = 1152
        else:
            # Fallback: inspect model config
            self.text_dim = self.model.config.text_config.hidden_size
            self.image_dim = self.model.config.vision_config.hidden_size
        
        # Augmentation transform
        self.aug_transform = get_aggressive_augmentation() if augment else None
        
        print(f"  ✓ Model loaded on {self.device}")
        print(f"  ✓ Text dim: {self.text_dim}, Image dim: {self.image_dim}")
        print(f"  ✓ Augmentation: {'ENABLED' if augment else 'DISABLED'}\n")
    
    def process_image(self, image):
        """
        Process a single image.
        
        Args:
            image: PIL Image, numpy array, or torch Tensor
            
        Returns:
            torch.Tensor: Processed pixel values [3, H, W]
        """
        # Convert to PIL if needed
        if not isinstance(image, Image.Image):
            if isinstance(image, np.ndarray):
                image = Image.fromarray(image)
            elif isinstance(image, torch.Tensor):
                if image.ndim == 3 and image.shape[0] in [1, 3]:
                    image = transforms.ToPILImage()(image)
                else:
                    image = Image.fromarray(image.numpy().astype(np.uint8))
        
        # Apply augmentation if enabled
        if self.augment and self.aug_transform:
            image_tensor = self.aug_transform(image)
        else:
            image_tensor = transforms.ToTensor()(image)
        
        # Clamp and convert back to PIL for processor
        image_tensor_clamped = torch.clamp(image_tensor, 0, 1)
        image_pil = transforms.ToPILImage()(image_tensor_clamped)
        
        # Process through SigLIP processor
        inputs = self.image_processor(images=image_pil, return_tensors="pt")
        return inputs.pixel_values.squeeze(0)  # [3, H, W]
    
    def process_text(self, text):
        """
        Process a single text prompt.
        
        Args:
            text: String text prompt
            
        Returns:
            dict: Contains input_ids and attention_mask
        """
        inputs = self.tokenizer(
            text=[text], 
            padding="max_length", 
            max_length=64, 
            return_tensors="pt"
        )
        return {
            'input_ids': inputs.input_ids.squeeze(0),
            'attention_mask': inputs.attention_mask.squeeze(0) if 'attention_mask' in inputs else None
        }
    
    @torch.no_grad()
    def generate_embeddings(self, image, text):
        """
        Generate image patch embeddings and text embeddings.
        
        Args:
            image: PIL Image, numpy array, or torch Tensor
            text: String text prompt
            
        Returns:
            dict: {
                'image_patches': [num_patches, image_dim] - UNPOOLED patch embeddings,
                'text_embedding': [text_dim] - Pooled text embedding,
                'pixel_values': [3, H, W] - Preprocessed image tensor,
                'input_ids': [seq_len] - Text token IDs
            }
        """
        # Process inputs
        pixel_values = self.process_image(image).unsqueeze(0).to(self.device)  # [1, 3, H, W]
        text_inputs = self.process_text(text)
        input_ids = text_inputs['input_ids'].unsqueeze(0).to(self.device)  # [1, seq_len]
        
        # Generate embeddings
        outputs = self.model(pixel_values=pixel_values, input_ids=input_ids)
        
        # Extract features (matching 5_train_cross_attention.py logic)
        # Text: pooled embedding
        if hasattr(outputs, 'text_embeds'):
            text_feat = outputs.text_embeds.squeeze(0)  # [text_dim]
        else:
            text_feat = outputs.pooler_output.squeeze(0)  # [text_dim]
        
        # Image: unpooled patch embeddings (last_hidden_state)
        img_patches = outputs.vision_model_output.last_hidden_state.squeeze(0)  # [num_patches, image_dim]
        
        return {
            'image_patches': img_patches.cpu(),  # [num_patches, image_dim]
            'text_embedding': text_feat.cpu(),  # [text_dim]
            'pixel_values': pixel_values.squeeze(0).cpu(),  # [3, H, W]
            'input_ids': input_ids.squeeze(0).cpu(),  # [seq_len]
            'num_patches': img_patches.shape[0],
            'patch_dim': img_patches.shape[1],
            'text_dim': text_feat.shape[0]
        }
    
    def generate_from_rollout(self, rollout_path):
        """
        Generate embeddings from a rollout .pt file.
        
        Args:
            rollout_path: Path to .pt rollout file
            
        Returns:
            dict: Embeddings and metadata
        """
        print(f"Loading rollout: {rollout_path}")
        
        # Try to import tensordict if needed
        try:
            import tensordict
        except ImportError:
            pass  # Will handle below if needed
        
        # Load the data
        try:
            data = torch.load(rollout_path, map_location='cpu', weights_only=False)
        except ModuleNotFoundError as e:
            if 'tensordict' in str(e):
                raise ImportError(
                    "tensordict module is required to load this rollout file. "
                    "Install it with: pip install tensordict"
                ) from e
            raise
        info = data.get('info', {})
        
        # Get image
        image = info.get('rgb1')
        if image is None:
            image = info.get('rgb')
        if image is None:
            raise ValueError("No image found in rollout (expected 'rgb1' or 'rgb')")
        
        # Get goal name for prompt
        prompt_builder = PromptBuilder()
        goal_names = info.get('goal_names')
        goal_name = goal_names[0] if isinstance(goal_names, list) else goal_names
        
        if goal_name:
            variants = prompt_builder.get_all_prompt_variants(goal_name)
            prompts = [v['prompt'] for v in variants]
            print(f"  Goal: {goal_name}")
            print(f"  Generated {len(prompts)} prompt variants")
        else:
            prompts = ["Navigate to the object"]
            print("  Warning: No goal name found, using default prompt")
        
        # Generate embeddings for first prompt
        prompt = prompts[0]
        print(f"  Prompt: {prompt}")
        
        embeddings = self.generate_embeddings(image, prompt)
        
        # Add rollout metadata
        embeddings['goal_name'] = goal_name
        embeddings['all_prompts'] = prompts
        embeddings['privileged_state'] = data['obs']['policy'].squeeze(0).numpy()
        embeddings['actions'] = data['actions']
        
        return embeddings


def test_single_image(args):
    """Test with a single image and text prompt."""
    print("=" * 80)
    print("SINGLE IMAGE TEST")
    print("=" * 80 + "\n")
    
    # Initialize generator
    gen = SigLIP2EmbeddingGenerator(
        model_name=args.model_name,
        device=args.device,
        augment=args.augment
    )
    
    # Load image
    print(f"Loading image: {args.image_path}")
    image = Image.open(args.image_path).convert('RGB')
    print(f"  Image size: {image.size}\n")
    
    # Generate embeddings
    print(f"Generating embeddings for text: '{args.text}'")
    embeddings = gen.generate_embeddings(image, args.text)
    
    # Print results
    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(f"Image Patches Shape: {embeddings['image_patches'].shape}")
    print(f"  → Num patches: {embeddings['num_patches']}")
    print(f"  → Patch dim: {embeddings['patch_dim']}")
    print(f"\nText Embedding Shape: {embeddings['text_embedding'].shape}")
    print(f"  → Text dim: {embeddings['text_dim']}")
    print(f"\nPixel Values Shape: {embeddings['pixel_values'].shape}")
    print(f"Input IDs Shape: {embeddings['input_ids'].shape}")
    
    # Show patch statistics
    print("\nImage Patch Statistics:")
    print(f"  Mean: {embeddings['image_patches'].mean().item():.4f}")
    print(f"  Std: {embeddings['image_patches'].std().item():.4f}")
    print(f"  Min: {embeddings['image_patches'].min().item():.4f}")
    print(f"  Max: {embeddings['image_patches'].max().item():.4f}")
    
    print("\nText Embedding Statistics:")
    print(f"  Mean: {embeddings['text_embedding'].mean().item():.4f}")
    print(f"  Std: {embeddings['text_embedding'].std().item():.4f}")
    print(f"  Min: {embeddings['text_embedding'].min().item():.4f}")
    print(f"  Max: {embeddings['text_embedding'].max().item():.4f}")
    
    # Save if requested
    if args.output_path:
        print(f"\nSaving embeddings to: {args.output_path}")
        torch.save(embeddings, args.output_path)
        print("  ✓ Saved")


def test_rollout_data(args):
    """Test with rollout .pt files."""
    print("=" * 80)
    print("ROLLOUT DATA TEST")
    print("=" * 80 + "\n")
    
    # Initialize generator
    gen = SigLIP2EmbeddingGenerator(
        model_name=args.model_name,
        device=args.device,
        augment=args.augment
    )
    
    # Find rollout files
    data_dirs = args.data_dir.split()
    pt_files = []
    for data_dir_path in data_dirs:
        dir_pt_files = sorted(Path(data_dir_path).glob("*.pt"))
        pt_files.extend(dir_pt_files)
        print(f"Found {len(dir_pt_files)} files in {data_dir_path}")
    
    if not pt_files:
        print("No .pt files found!")
        return

    # Limit to num_samples
    if args.num_samples > 0:
        pt_files = pt_files[:args.num_samples]
    print(f"\nProcessing {len(pt_files)} rollouts...")
    if args.num_augmentations > 1:
        print(f"Generating {args.num_augmentations} augmented versions per rollout")
        print(f"Total embeddings to generate: {len(pt_files) * args.num_augmentations}\n")
    else:
        print()
    
    # Create output directory if saving
    output_dir = None
    if args.output_path:
        output_dir = Path(args.output_path)
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Output directory: {output_dir}")
        print(f"Saving embeddings individually to avoid memory issues...\n")
    
    # Process each rollout and save individually
    successful_count = 0
    total_embeddings_generated = 0
    goal_counts = {}
    skipped_count = 0
    
    for idx, pt_file in enumerate(tqdm(pt_files, desc="Processing rollouts")):
        try:
            # Load rollout data once
            print(f"\n[{idx+1}/{len(pt_files)}] Loading: {pt_file.name}")
            
            try:
                import tensordict
            except ImportError:
                pass
            
            try:
                data = torch.load(pt_file, map_location='cpu', weights_only=False)
            except ModuleNotFoundError as e:
                if 'tensordict' in str(e):
                    raise ImportError(
                        "tensordict module is required. Install with: pip install tensordict"
                    ) from e
                raise
            
            info = data.get('info', {})
            
            # Get image
            image = info.get('rgb1')
            if image is None:
                image = info.get('rgb')
            if image is None:
                print(f"  ⚠ No image found, skipping")
                continue
            
            # Get goal name and all prompt variants
            prompt_builder = PromptBuilder()
            goal_names = info.get('goal_names')
            goal_name = goal_names[0] if isinstance(goal_names, list) else goal_names
            
            if goal_name:
                variants = prompt_builder.get_all_prompt_variants(goal_name)
                prompts = [v['prompt'] for v in variants]
            else:
                prompts = ["Navigate to the object"]
            
            print(f"  Goal: {goal_name}")
            print(f"  Available prompts: {len(prompts)}")
            
            # Track statistics
            successful_count += 1
            goal_counts[goal_name] = goal_counts.get(goal_name, 0) + 1
            rollout_name = pt_file.stem
            
            # Generate augmented versions (or just 1 if no augmentation)
            # If augment is False, num_augmentations should be treated as 1 (or we just do 1 loop)
            num_iters = args.num_augmentations if args.augment else 1
            
            for aug_idx in range(num_iters):
                # Check if this augmentation already exists
                if output_dir:
                    text_path = output_dir / f"{rollout_name}_aug{aug_idx}_text.pt"
                    image_path = output_dir / f"{rollout_name}_aug{aug_idx}_image.pt"
                    
                    if text_path.exists() and image_path.exists():
                        skipped_count += 1
                        continue

                # 1. Generate ALL text embeddings for this goal
                all_text_embeddings = []
                for prompt in prompts:
                    # We only need text processing here, but our class couples them.
                    # We can use a dummy image or split the method.
                    # Efficient way: call process_text directly + model forward pass?
                    # Or just call generate_embeddings with the image repeatedly (inefficient for image).
                    
                    # Better: let's do one pass for image (to get patches) and then N passes for text.
                    pass 

                # Generate image patches once (with optional augmentation)
                # We need one call to get image patches.
                # Let's use the first prompt just to trigger the full pipeline, then we'll re-do text.
                base_embeddings = gen.generate_embeddings(image, prompts[0])
                
                img_patches = base_embeddings['image_patches']
                
                # Now generate all text embeddings efficiently
                text_embs_list = []
                for p_idx, p in enumerate(prompts):
                    # We can reuse the same generator instance
                    # We need to manually do what generate_embeddings does but just for text
                    # To remain consistent/simple, we can just call process_text + model text encoding
                    
                    t_inputs = gen.process_text(p)
                    t_ids = t_inputs['input_ids'].unsqueeze(0).to(gen.device)
                    
                    # We need to run the model to get the text embedding.
                    # Ideally we don't want to run vision encoder every time.
                    # But SigLIP model forward usually requires both or we need to access sub-modules.
                    # Let's try to access text model directly if possible, or just run full forward with dummy image? 
                    # Running full forward is safest for consistency but slow. 
                    # Note: SigLIP architecture is dual encoder. We can usually run them separately.
                    
                    with torch.no_grad():
                        if hasattr(gen.model, 'get_text_features'):
                            t_feat = gen.model.get_text_features(t_ids)
                        elif hasattr(gen.model, 'text_model'):
                            t_out = gen.model.text_model(t_ids)
                            t_feat = t_out.pooler_output
                        else:
                            # Fallback: run full model with the SAME image patches we already computed? 
                            # No, we can't inject patches easily into high level model.forward usually.
                            # Let's just run generate_embeddings again. It might be 8x slower but it's safe.
                            # Wait, we can optimize: The user wants "batch" processing.
                            pass
                            
                    # For now, simplest reliable change: call generate_embeddings for each prompt.
                    # We discard the image result for 2..N.
                    # This generates N image encodings (wasteful) but guarantees correctness.
                    
                    if p_idx == 0:
                        t_emb = base_embeddings['text_embedding']
                    else:
                        res = gen.generate_embeddings(image, p)
                        t_emb = res['text_embedding']
                    
                    text_embs_list.append(t_emb)
                
                # Stack
                all_text_embeddings = torch.stack(text_embs_list) # [num_prompts, text_dim]
                
                total_embeddings_generated += len(prompts)
                
                # Save
                if output_dir:
                    # Save text embedding (STACKED)
                    torch.save({
                        'text_embedding': all_text_embeddings,  # [num_prompts, text_dim]
                        'prompts': prompts,  # List of all prompts
                        'goal_name': goal_name,
                        'text_dim': base_embeddings['text_dim'],
                        'augmentation_index': aug_idx,
                    }, text_path)
                    
                    # Save image patches (just once)
                    torch.save({
                        'image_patches': img_patches,  # [num_patches, patch_dim]
                        'goal_name': goal_name,
                        'num_patches': base_embeddings['num_patches'],
                        'patch_dim': base_embeddings['patch_dim'],
                        'augmentation_index': aug_idx,
                    }, image_path)
                
        except Exception as e:
            print(f"\nError processing {pt_file}: {e}")
            import traceback
            traceback.print_exc()
    
    # Print summary statistics
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Successfully processed: {successful_count}/{len(pt_files)} rollouts")
    print(f"Total embeddings generated: {total_embeddings_generated}")
    if skipped_count > 0:
        print(f"Skipped (already exists): {skipped_count}")
    
    if successful_count > 0:
        print(f"\nUnique goals found: {len(goal_counts)}")
        for goal in sorted(goal_counts.keys()):
            count = goal_counts[goal]
            print(f"  - {goal}: {count} samples")
        
        if output_dir:
            expected_files = successful_count * args.num_augmentations * 2
            print(f"\n✓ Expected {expected_files} files in: {output_dir}")
            print(f"  • {successful_count * args.num_augmentations} text embedding files (*_augN_text.pt)")
            print(f"  • {successful_count * args.num_augmentations} image patch files (*_augN_image.pt)")
            print(f"\nMemory-efficient: Each embedding saved individually!")
            print("To load: torch.load('output_dir/step-XXXXXXXX_aug0_text.pt')")


def main():
    parser = argparse.ArgumentParser(
        description="Test SigLIP-2 image patch and text embedding generation"
    )
    
    # Mode selection
    parser.add_argument('--mode', type=str, choices=['single', 'rollout'], default=None,
                       help='Test mode: single image or rollout data (auto-detected if not specified)')
    
    # Single image mode
    parser.add_argument('--image_path', type=str,
                       help='Path to input image (for single mode)')
    parser.add_argument('--text', type=str, default='Navigate to the red chair',
                       help='Text prompt (for single mode)')
    
    # Rollout data mode
    parser.add_argument('--data_dir', type=str,
                       help='Directory(ies) containing rollout .pt files (space-separated)')
    parser.add_argument('--num_samples', type=int, default=0,
                       help='Number of rollouts to process (0 = all, for rollout mode)')
    parser.add_argument('--num_augmentations', type=int, default=1,
                       help='Number of augmented versions per sample (default: 1)')
    
    # Model settings
    parser.add_argument('--model_name', type=str, default='google/siglip2-base-patch16-224',
                       help='SigLIP-2 model name')
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'], help='Device to use')
    parser.add_argument('--augment', action='store_true',
                       help='Apply aggressive augmentation (as in training)')
    
    # Output
    parser.add_argument('--output_path', type=str,
                       help='Path to save embeddings (optional)')
    
    args = parser.parse_args()
    
    # Auto-detect mode if not specified
    if args.mode is None:
        if args.image_path:
            args.mode = 'single'
        elif args.data_dir:
            args.mode = 'rollout'
        else:
            print("Error: Must specify either --image_path or --data_dir")
            parser.print_help()
            return
    
    # Validate arguments
    if args.mode == 'single' and not args.image_path:
        print("Error: --image_path required for single mode")
        return
    
    if args.mode == 'rollout' and not args.data_dir:
        print("Error: --data_dir required for rollout mode")
        return
    
    # Run appropriate test
    if args.mode == 'single':
        test_single_image(args)
    else:
        test_rollout_data(args)


if __name__ == "__main__":
    main()
