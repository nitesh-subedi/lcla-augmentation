# LCLA: image augmentation for the SigLIP2 embeddings

Scripts that build the augmented SigLIP2 image and text embeddings used to train the LCLA adapter.
Exported on 2026-12-09 from the private `robotvlm` repository (branch `LCLA`, commit `f8558be`).
The folder layout mirrors that repository's root.

## Main script

`decouple_rl/scripts/generate_embeddings.py` (last changed 2026-01-19)

`get_aggressive_augmentation()` (line 43) applies:

- RandomResizedCrop to 224 (scale 0.5-1.0)
- ColorJitter (brightness, contrast and saturation 0.6; hue 0.2)
- RandomAutocontrast, RandomEqualize, RandomAdjustSharpness, GaussianBlur, RandomGrayscale, RandomPerspective
- Gaussian noise (std 0.1; class `GaussianNoise` in the same file)
- RandomErasing

For each rollout `.pt` file, the script reads the image (`info['rgb1']`, else `info['rgb']`) and the
goal (`info['goal_names']`), builds every prompt variant for that goal, embeds them with SigLIP2, and
writes `<rollout>_aug<i>_text.pt` and `<rollout>_aug<i>_image.pt` for i = 0 to N-1.

Run from the repository root:

```bash
python decouple_rl/scripts/generate_embeddings.py --data_dir <rollout dir> \
    --output_path <output dir> --augment --num_augmentations 4
```

Requirements: torch, torchvision, transformers, pillow, numpy, tqdm, and tensordict (for rollouts
saved as TensorDict). The first run downloads `google/siglip2-base-patch16-224`.

Supporting files: `embedding_generation/` (`__init__.py`, `prompt_builder.py`, `utils.py`) and
`scene_prompts_all.json`, the prompt variants for each goal, which `prompt_builder.py` reads from the
repository root.

## Historical scripts

These were deleted from robotvlm on 2026-01-11. The copies here are their last versions (the parent
of commit `51cbdc2`). Paths inside them point to the original machines; edit them before use.

- `decouple_rl/scripts/generate_augmented_embeddings.sh`: the run that produced the augmented
  embeddings (4 augmentations, SigLIP2 base patch16-224). It calls the main script by its old name,
  `test_siglip2_embeddings.py`, which was renamed to `generate_embeddings.py` on 2026-01-11.
  `get_aggressive_augmentation()` is the same in the version used for that run and in the version
  here; other parts of the script have changed since.
- `decouple_rl/training/4_train_with_online_augmentation.py` and
  `decouple_rl/scripts/train_online_augmentation.sh`: a variant that augments images on the fly
  during training. Reference only: it imports `decouple_rl/models/alignment_models.py` and
  `embedding_generation/vlm_models.py`, which are not included.

## Status

Checked: the main script starts (`--help`), and `prompt_builder.py` loads the bundled
`scene_prompts_all.json`. Augmentation and embedding generation were not rerun from this copy.

Not included: the data-collection script that recorded the rollouts.
