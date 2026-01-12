#!/usr/bin/env python
"""
Training script for A.X-4.0-Light fine-tuning.

Usage:
    python scripts/train.py --config configs/training_config.yaml
    python scripts/train.py --config configs/training_config.yaml --use_lora
    python scripts/train.py --config configs/training_config.yaml --use_lora --use_qlora
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
from datasets import Dataset

from data.dataset import load_chat_dataset, create_sample_dataset
from model.loader import (
    load_tokenizer,
    load_model_for_training,
    get_peft_model_for_training,
    get_lora_config,
    get_quantization_config,
)
from training.trainer import TrainingConfig, create_trainer, get_training_arguments
from training.utils import set_seed, setup_logging, print_gpu_memory


def parse_args():
    parser = argparse.ArgumentParser(description="Train A.X-4.0-Light model")
    
    parser.add_argument(
        "--config",
        type=str,
        default="configs/training_config.yaml",
        help="Path to training config YAML file",
    )
    parser.add_argument(
        "--train_file",
        type=str,
        default=None,
        help="Override training data file path",
    )
    parser.add_argument(
        "--eval_file",
        type=str,
        default=None,
        help="Override evaluation data file path",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Override output directory",
    )
    parser.add_argument(
        "--use_lora",
        action="store_true",
        help="Use LoRA for parameter-efficient fine-tuning",
    )
    parser.add_argument(
        "--use_qlora",
        action="store_true",
        help="Use QLoRA (4-bit quantization + LoRA)",
    )
    parser.add_argument(
        "--lora_r",
        type=int,
        default=16,
        help="LoRA rank",
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=32,
        help="LoRA alpha",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of training epochs",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Override per-device batch size",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=None,
        help="Override learning rate",
    )
    parser.add_argument(
        "--max_seq_length",
        type=int,
        default=2048,
        help="Maximum sequence length",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from",
    )
    parser.add_argument(
        "--create_sample_data",
        action="store_true",
        help="Create sample training data if train_file doesn't exist",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--local_rank",
        type=int,
        default=-1,
        help="For distributed training",
    )
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Setup logging
    setup_logging(log_level="INFO")
    
    # Load config
    config_path = Path(args.config)
    if config_path.exists():
        config = TrainingConfig.from_yaml(args.config)
    else:
        print(f"Config file not found: {args.config}, using defaults")
        config = TrainingConfig()
    
    # Override config with command line arguments
    if args.train_file:
        config.train_file = args.train_file
    if args.eval_file:
        config.eval_file = args.eval_file
    if args.output_dir:
        config.output_dir = args.output_dir
    if args.use_lora or args.use_qlora:
        config.use_lora = True
    if args.use_qlora:
        config.use_quantization = True
    if args.lora_r:
        config.lora_r = args.lora_r
    if args.lora_alpha:
        config.lora_alpha = args.lora_alpha
    if args.epochs:
        config.num_train_epochs = args.epochs
    if args.batch_size:
        config.per_device_train_batch_size = args.batch_size
        config.per_device_eval_batch_size = args.batch_size
    if args.learning_rate:
        config.learning_rate = args.learning_rate
    if args.max_seq_length:
        config.max_seq_length = args.max_seq_length
    config.seed = args.seed
    
    # Set seed
    set_seed(config.seed)
    
    # Print configuration
    print("\n" + "="*50)
    print("Training Configuration")
    print("="*50)
    print(f"Model: {config.model_name}")
    print(f"LoRA: {config.use_lora}")
    print(f"Quantization (QLoRA): {config.use_quantization}")
    print(f"Train file: {config.train_file}")
    print(f"Output dir: {config.output_dir}")
    print(f"Epochs: {config.num_train_epochs}")
    print(f"Batch size: {config.per_device_train_batch_size}")
    print(f"Learning rate: {config.learning_rate}")
    print(f"Max seq length: {config.max_seq_length}")
    print("="*50 + "\n")
    
    # Print GPU info
    print_gpu_memory()
    
    # Check if training data exists
    train_path = Path(config.train_file)
    if not train_path.exists():
        if args.create_sample_data:
            print(f"\nCreating sample training data at {train_path}")
            create_sample_dataset(train_path, num_samples=100)
        else:
            print(f"\nError: Training file not found: {train_path}")
            print("Use --create_sample_data to create sample data for testing")
            sys.exit(1)
    
    # Load tokenizer
    print("\nLoading tokenizer...")
    tokenizer = load_tokenizer(config.model_name)
    
    # Load and process dataset
    print("Loading dataset...")
    train_dataset = load_chat_dataset(config.train_file)
    
    # Apply chat template to create text field
    def apply_chat_template(example):
        messages = example.get("messages", example.get("conversations", []))
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}
    
    train_dataset = train_dataset.map(apply_chat_template)
    print(f"Training samples: {len(train_dataset)}")
    
    eval_dataset = None
    if config.eval_file and Path(config.eval_file).exists():
        eval_dataset = load_chat_dataset(config.eval_file)
        eval_dataset = eval_dataset.map(apply_chat_template)
        print(f"Evaluation samples: {len(eval_dataset)}")
    
    # Load model
    print("\nLoading model...")
    torch_dtype = torch.bfloat16 if config.torch_dtype == "bfloat16" else torch.float16
    
    model = load_model_for_training(
        model_name=config.model_name,
        use_quantization=config.use_quantization,
        torch_dtype=torch_dtype,
        gradient_checkpointing=config.gradient_checkpointing,
    )
    
    # Apply LoRA if enabled
    if config.use_lora:
        print("\nApplying LoRA...")
        lora_config = get_lora_config(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=config.lora_target_modules,
        )
        model = get_peft_model_for_training(model, lora_config)
    
    # Print GPU memory after model loading
    print("\nGPU memory after model loading:")
    print_gpu_memory()
    
    # Create trainer
    print("\nCreating trainer...")
    trainer = create_trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        config=config,
    )
    
    # Train
    print("\nStarting training...")
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    
    # Save model
    print("\nSaving model...")
    trainer.save_model()
    tokenizer.save_pretrained(config.output_dir)
    
    print(f"\n✅ Training complete! Model saved to: {config.output_dir}")
    
    # Final GPU memory
    print("\nFinal GPU memory:")
    print_gpu_memory()


if __name__ == "__main__":
    main()
