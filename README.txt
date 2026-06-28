Checkpoints Folder
==================
Place trained model checkpoint files here after running train.py.

Expected files per seed folder:
  seed_42/best_model_assistments_seed42.pt
  seed_42/best_model_ednet_seed42.pt
  seed_42/best_model_oulad_seed42.pt
  (repeat for seed_123, seed_456, seed_789, seed_1024)

Each .pt file is a PyTorch state dict saved at the epoch of lowest validation loss.
Run: python train.py --dataset assistments --seeds 42 123 456 789 1024
