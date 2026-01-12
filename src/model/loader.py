"""
Model loading utilities for A.X-4.0-Light.
"""

from typing import Optional, Dict, Any, Union
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizer,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType,
)


DEFAULT_MODEL_NAME = "skt/A.X-4.0-Light"


def load_tokenizer(
    model_name: str = DEFAULT_MODEL_NAME,
    trust_remote_code: bool = True,
    **kwargs,
) -> PreTrainedTokenizer:
    """
    Load the tokenizer for A.X-4.0-Light.
    
    Args:
        model_name: HuggingFace model name or path
        trust_remote_code: Whether to trust remote code
        **kwargs: Additional arguments for AutoTokenizer
    
    Returns:
        PreTrainedTokenizer
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
        **kwargs,
    )
    
    # Set padding token if not set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    return tokenizer


def load_model(
    model_name: str = DEFAULT_MODEL_NAME,
    torch_dtype: Optional[torch.dtype] = torch.bfloat16,
    device_map: str = "auto",
    trust_remote_code: bool = True,
    use_cache: bool = True,
    **kwargs,
) -> PreTrainedModel:
    """
    Load the A.X-4.0-Light model for inference.
    
    Args:
        model_name: HuggingFace model name or path
        torch_dtype: Data type for model weights
        device_map: Device placement strategy
        trust_remote_code: Whether to trust remote code
        use_cache: Whether to use KV cache
        **kwargs: Additional arguments for AutoModelForCausalLM
    
    Returns:
        PreTrainedModel
    """
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map=device_map,
        trust_remote_code=trust_remote_code,
        use_cache=use_cache,
        **kwargs,
    )
    model.eval()
    
    return model


def get_quantization_config(
    load_in_4bit: bool = True,
    bnb_4bit_compute_dtype: torch.dtype = torch.bfloat16,
    bnb_4bit_use_double_quant: bool = True,
    bnb_4bit_quant_type: str = "nf4",
) -> BitsAndBytesConfig:
    """
    Get BitsAndBytes quantization config for QLoRA.
    
    Args:
        load_in_4bit: Load model in 4-bit precision
        bnb_4bit_compute_dtype: Compute dtype for 4-bit
        bnb_4bit_use_double_quant: Use double quantization
        bnb_4bit_quant_type: Quantization type (nf4 or fp4)
    
    Returns:
        BitsAndBytesConfig
    """
    return BitsAndBytesConfig(
        load_in_4bit=load_in_4bit,
        bnb_4bit_compute_dtype=bnb_4bit_compute_dtype,
        bnb_4bit_use_double_quant=bnb_4bit_use_double_quant,
        bnb_4bit_quant_type=bnb_4bit_quant_type,
    )


def get_lora_config(
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: Optional[list] = None,
    bias: str = "none",
    task_type: TaskType = TaskType.CAUSAL_LM,
) -> LoraConfig:
    """
    Get LoRA configuration for PEFT.
    
    Args:
        r: LoRA rank
        lora_alpha: LoRA alpha (scaling factor)
        lora_dropout: Dropout probability for LoRA layers
        target_modules: List of module names to apply LoRA
        bias: Bias training strategy
        task_type: Task type for PEFT
    
    Returns:
        LoraConfig
    """
    if target_modules is None:
        # Default target modules for Qwen2-based models
        target_modules = [
            "q_proj",
            "k_proj", 
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    
    return LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        bias=bias,
        task_type=task_type,
    )


def load_model_for_training(
    model_name: str = DEFAULT_MODEL_NAME,
    use_quantization: bool = False,
    quantization_config: Optional[BitsAndBytesConfig] = None,
    torch_dtype: Optional[torch.dtype] = torch.bfloat16,
    device_map: str = "auto",
    trust_remote_code: bool = True,
    gradient_checkpointing: bool = True,
    **kwargs,
) -> PreTrainedModel:
    """
    Load model configured for training (gradient checkpointing, etc.).
    
    Args:
        model_name: HuggingFace model name or path
        use_quantization: Whether to use quantization (for QLoRA)
        quantization_config: Custom quantization config
        torch_dtype: Data type for model weights
        device_map: Device placement strategy
        trust_remote_code: Whether to trust remote code
        gradient_checkpointing: Enable gradient checkpointing
        **kwargs: Additional arguments
    
    Returns:
        PreTrainedModel configured for training
    """
    if use_quantization:
        if quantization_config is None:
            quantization_config = get_quantization_config()
        
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quantization_config,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
            use_cache=False,
            **kwargs,
        )
        
        # Prepare model for k-bit training
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=gradient_checkpointing,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
            use_cache=False,
            **kwargs,
        )
        
        if gradient_checkpointing:
            model.gradient_checkpointing_enable()
    
    return model


def get_peft_model_for_training(
    model: PreTrainedModel,
    lora_config: Optional[LoraConfig] = None,
    **lora_kwargs,
) -> PreTrainedModel:
    """
    Wrap model with PEFT (LoRA) for efficient fine-tuning.
    
    Args:
        model: Base model to wrap
        lora_config: LoRA configuration
        **lora_kwargs: Arguments for LoRA config if not provided
    
    Returns:
        PEFT-wrapped model
    """
    if lora_config is None:
        lora_config = get_lora_config(**lora_kwargs)
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    return model


def print_model_info(model: PreTrainedModel):
    """Print model information including parameter counts."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Trainable percentage: {100 * trainable_params / total_params:.2f}%")
    
    # Memory estimation
    param_size_gb = total_params * 2 / (1024**3)  # Assuming bfloat16
    print(f"Estimated model size (bf16): {param_size_gb:.2f} GB")
