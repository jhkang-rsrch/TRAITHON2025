"""
Training utilities for A.X-4.0-Light fine-tuning.
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
from pathlib import Path

import torch
from transformers import (
    TrainingArguments,
    PreTrainedModel,
    PreTrainedTokenizer,
)
from datasets import Dataset
from trl import SFTTrainer, SFTConfig
from peft import PeftModel

from ..model.loader import (
    load_model_for_training,
    load_tokenizer,
    get_peft_model_for_training,
    get_lora_config,
)
from .utils import load_config, set_seed


@dataclass
class TrainingConfig:
    """Training configuration dataclass."""
    
    # Model
    model_name: str = "skt/A.X-4.0-Light"
    torch_dtype: str = "bfloat16"
    trust_remote_code: bool = True
    
    # Data
    train_file: str = "data/train.jsonl"
    eval_file: Optional[str] = None
    max_seq_length: int = 2048
    
    # LoRA
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ])
    
    # Quantization
    use_quantization: bool = False
    
    # Training
    output_dir: str = "outputs/ax-light-finetuned"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    gradient_checkpointing: bool = True
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    logging_steps: int = 10
    eval_steps: int = 100
    save_steps: int = 100
    save_total_limit: int = 3
    bf16: bool = True
    seed: int = 42
    report_to: str = "wandb"
    run_name: Optional[str] = None
    
    @classmethod
    def from_yaml(cls, yaml_path: str) -> "TrainingConfig":
        """Load config from YAML file."""
        config_dict = load_config(yaml_path)
        
        # Flatten nested config
        flat_config = {}
        
        if "model" in config_dict:
            flat_config["model_name"] = config_dict["model"].get("name", cls.model_name)
            flat_config["torch_dtype"] = config_dict["model"].get("torch_dtype", cls.torch_dtype)
            flat_config["trust_remote_code"] = config_dict["model"].get("trust_remote_code", True)
        
        if "data" in config_dict:
            flat_config["train_file"] = config_dict["data"].get("train_file", cls.train_file)
            flat_config["eval_file"] = config_dict["data"].get("eval_file")
            flat_config["max_seq_length"] = config_dict["data"].get("max_seq_length", cls.max_seq_length)
        
        if "lora" in config_dict:
            flat_config["use_lora"] = config_dict["lora"].get("enabled", True)
            flat_config["lora_r"] = config_dict["lora"].get("r", cls.lora_r)
            flat_config["lora_alpha"] = config_dict["lora"].get("lora_alpha", cls.lora_alpha)
            flat_config["lora_dropout"] = config_dict["lora"].get("lora_dropout", cls.lora_dropout)
            if "target_modules" in config_dict["lora"]:
                flat_config["lora_target_modules"] = config_dict["lora"]["target_modules"]
        
        if "quantization" in config_dict:
            flat_config["use_quantization"] = config_dict["quantization"].get("enabled", False)
        
        if "training" in config_dict:
            training = config_dict["training"]
            for key in ["output_dir", "num_train_epochs", "per_device_train_batch_size",
                       "per_device_eval_batch_size", "gradient_accumulation_steps",
                       "gradient_checkpointing", "learning_rate", "weight_decay",
                       "warmup_ratio", "lr_scheduler_type", "logging_steps",
                       "eval_steps", "save_steps", "save_total_limit", "bf16", "seed"]:
                if key in training:
                    flat_config[key] = training[key]
            if "report_to" in training:
                flat_config["report_to"] = training["report_to"]
            if "run_name" in training:
                flat_config["run_name"] = training["run_name"]
        
        return cls(**flat_config)


def get_training_arguments(config: TrainingConfig) -> TrainingArguments:
    """Create TrainingArguments from config."""
    return TrainingArguments(
        output_dir=config.output_dir,
        num_train_epochs=config.num_train_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        gradient_checkpointing=config.gradient_checkpointing,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        lr_scheduler_type=config.lr_scheduler_type,
        logging_steps=config.logging_steps,
        eval_strategy="steps" if config.eval_file else "no",
        eval_steps=config.eval_steps if config.eval_file else None,
        save_strategy="steps",
        save_steps=config.save_steps,
        save_total_limit=config.save_total_limit,
        bf16=config.bf16,
        fp16=False,
        seed=config.seed,
        report_to=config.report_to,
        run_name=config.run_name,
        remove_unused_columns=False,
        dataloader_pin_memory=True,
    )


def create_trainer(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    train_dataset: Dataset,
    eval_dataset: Optional[Dataset] = None,
    config: Optional[TrainingConfig] = None,
    training_args: Optional[TrainingArguments] = None,
) -> SFTTrainer:
    """
    Create an SFTTrainer for supervised fine-tuning.
    
    Args:
        model: Model to train
        tokenizer: Tokenizer
        train_dataset: Training dataset
        eval_dataset: Optional evaluation dataset
        config: Training configuration
        training_args: Training arguments (overrides config if provided)
    
    Returns:
        SFTTrainer instance
    """
    if config is None:
        config = TrainingConfig()
    
    if training_args is None:
        training_args = get_training_arguments(config)
    
    # Create SFT config
    sft_config = SFTConfig(
        **training_args.to_dict(),
        max_seq_length=config.max_seq_length,
        packing=False,
        dataset_text_field="text",
    )
    
    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )
    
    return trainer


def train_model(
    config: TrainingConfig,
    train_dataset: Dataset,
    eval_dataset: Optional[Dataset] = None,
    resume_from_checkpoint: Optional[str] = None,
) -> SFTTrainer:
    """
    Full training pipeline.
    
    Args:
        config: Training configuration
        train_dataset: Training dataset
        eval_dataset: Optional evaluation dataset
        resume_from_checkpoint: Path to checkpoint to resume from
    
    Returns:
        Trained SFTTrainer
    """
    # Set seed
    set_seed(config.seed)
    
    # Get torch dtype
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map.get(config.torch_dtype, torch.bfloat16)
    
    # Load tokenizer
    tokenizer = load_tokenizer(config.model_name)
    
    # Load model
    model = load_model_for_training(
        model_name=config.model_name,
        use_quantization=config.use_quantization,
        torch_dtype=torch_dtype,
        gradient_checkpointing=config.gradient_checkpointing,
    )
    
    # Apply LoRA if enabled
    if config.use_lora:
        lora_config = get_lora_config(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=config.lora_target_modules,
        )
        model = get_peft_model_for_training(model, lora_config)
    
    # Create trainer
    trainer = create_trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        config=config,
    )
    
    # Train
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    
    # Save final model
    trainer.save_model()
    
    return trainer


def merge_lora_weights(
    base_model_name: str,
    adapter_path: str,
    output_path: str,
    torch_dtype: torch.dtype = torch.bfloat16,
):
    """
    Merge LoRA weights back into the base model.
    
    Args:
        base_model_name: Name of the base model
        adapter_path: Path to the LoRA adapter
        output_path: Path to save the merged model
    """
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    # Load base model
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch_dtype,
        device_map="auto",
    )
    
    # Load adapter
    model = PeftModel.from_pretrained(base_model, adapter_path)
    
    # Merge weights
    model = model.merge_and_unload()
    
    # Save merged model
    model.save_pretrained(output_path)
    
    # Save tokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    tokenizer.save_pretrained(output_path)
    
    print(f"Merged model saved to {output_path}")
