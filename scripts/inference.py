#!/usr/bin/env python
"""
Inference script for A.X-4.0-Light.

Usage:
    python scripts/inference.py --prompt "한국의 수도는 어디인가요?"
    python scripts/inference.py --model_path outputs/ax-light-finetuned --prompt "안녕하세요"
    python scripts/inference.py --interactive
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def parse_args():
    parser = argparse.ArgumentParser(description="Run inference with A.X-4.0-Light")
    
    parser.add_argument(
        "--model_name",
        type=str,
        default="skt/A.X-4.0-Light",
        help="Base model name or path",
    )
    parser.add_argument(
        "--adapter_path",
        type=str,
        default=None,
        help="Path to LoRA adapter (if using fine-tuned model)",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Path to merged model (alternative to base model)",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Input prompt for generation",
    )
    parser.add_argument(
        "--system_prompt",
        type=str,
        default=None,
        help="System prompt",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Run in interactive mode",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=512,
        help="Maximum number of new tokens to generate",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.9,
        help="Top-p (nucleus) sampling",
    )
    parser.add_argument(
        "--do_sample",
        action="store_true",
        default=True,
        help="Use sampling for generation",
    )
    parser.add_argument(
        "--no_sample",
        action="store_true",
        help="Use greedy decoding",
    )
    
    return parser.parse_args()


def load_model_and_tokenizer(args):
    """Load model and tokenizer based on arguments."""
    
    model_name = args.model_path if args.model_path else args.model_name
    
    print(f"Loading tokenizer from {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    print(f"Loading model from {model_name}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    
    # Load LoRA adapter if specified
    if args.adapter_path:
        print(f"Loading LoRA adapter from {args.adapter_path}...")
        model = PeftModel.from_pretrained(model, args.adapter_path)
    
    model.eval()
    
    return model, tokenizer


def generate_response(
    model,
    tokenizer,
    prompt: str,
    system_prompt: str = None,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.9,
    do_sample: bool = True,
) -> str:
    """Generate a response for the given prompt."""
    
    # Build messages
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    
    # Apply chat template
    input_ids = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)
    
    # Generate
    with torch.no_grad():
        output = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature if do_sample else None,
            top_p=top_p if do_sample else None,
            do_sample=do_sample,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    
    # Decode response
    response = tokenizer.decode(
        output[0][len(input_ids[0]):],
        skip_special_tokens=True,
    )
    
    return response


def interactive_mode(model, tokenizer, args):
    """Run interactive chat mode."""
    
    print("\n" + "="*50)
    print("Interactive Chat Mode")
    print("="*50)
    print("Commands:")
    print("  /quit or /exit - Exit the chat")
    print("  /clear - Clear chat history")
    print("  /system <prompt> - Set system prompt")
    print("="*50 + "\n")
    
    system_prompt = args.system_prompt
    history = []
    
    while True:
        try:
            user_input = input("\n[You]: ").strip()
            
            if not user_input:
                continue
            
            # Handle commands
            if user_input.lower() in ["/quit", "/exit"]:
                print("Goodbye!")
                break
            elif user_input.lower() == "/clear":
                history = []
                print("Chat history cleared.")
                continue
            elif user_input.lower().startswith("/system "):
                system_prompt = user_input[8:].strip()
                print(f"System prompt set to: {system_prompt}")
                continue
            
            # Generate response
            response = generate_response(
                model,
                tokenizer,
                user_input,
                system_prompt=system_prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                do_sample=not args.no_sample,
            )
            
            print(f"\n[AI]: {response}")
            
            history.append({"user": user_input, "assistant": response})
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break


def main():
    args = parse_args()
    
    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(args)
    
    if args.interactive:
        interactive_mode(model, tokenizer, args)
    elif args.prompt:
        print(f"\nPrompt: {args.prompt}")
        print("-" * 50)
        
        response = generate_response(
            model,
            tokenizer,
            args.prompt,
            system_prompt=args.system_prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            do_sample=not args.no_sample,
        )
        
        print(f"Response:\n{response}")
    else:
        print("Please provide a prompt with --prompt or use --interactive mode")
        sys.exit(1)


if __name__ == "__main__":
    main()
