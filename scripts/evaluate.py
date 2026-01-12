#!/usr/bin/env python
"""
Evaluation script for A.X-4.0-Light models.

Usage:
    python scripts/evaluate.py --model_path outputs/ax-light-finetuned --eval_file data/eval.jsonl
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Dict, Any

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate A.X-4.0-Light model")
    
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
        help="Path to LoRA adapter",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Path to merged model",
    )
    parser.add_argument(
        "--eval_file",
        type=str,
        required=True,
        help="Path to evaluation file (JSONL format)",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=None,
        help="Path to save evaluation results",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Maximum number of samples to evaluate",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=512,
        help="Maximum new tokens for generation",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Batch size for evaluation",
    )
    
    return parser.parse_args()


def load_model_and_tokenizer(args):
    """Load model and tokenizer."""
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
    
    if args.adapter_path:
        print(f"Loading LoRA adapter from {args.adapter_path}...")
        model = PeftModel.from_pretrained(model, args.adapter_path)
    
    model.eval()
    
    return model, tokenizer


def load_eval_data(eval_file: str, max_samples: int = None) -> List[Dict[str, Any]]:
    """Load evaluation data from JSONL file."""
    data = []
    
    with open(eval_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
                if max_samples and len(data) >= max_samples:
                    break
    
    return data


def calculate_perplexity(
    model,
    tokenizer,
    texts: List[str],
    max_length: int = 2048,
) -> float:
    """Calculate perplexity on a list of texts."""
    total_loss = 0.0
    total_tokens = 0
    
    for text in tqdm(texts, desc="Calculating perplexity"):
        encodings = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        ).to(model.device)
        
        with torch.no_grad():
            outputs = model(**encodings, labels=encodings["input_ids"])
            loss = outputs.loss
            
            total_loss += loss.item() * encodings["input_ids"].size(1)
            total_tokens += encodings["input_ids"].size(1)
    
    avg_loss = total_loss / total_tokens
    perplexity = np.exp(avg_loss)
    
    return perplexity


def generate_responses(
    model,
    tokenizer,
    prompts: List[Dict[str, Any]],
    max_new_tokens: int = 512,
) -> List[Dict[str, Any]]:
    """Generate responses for a list of prompts."""
    results = []
    
    for item in tqdm(prompts, desc="Generating responses"):
        messages = item.get("messages", item.get("conversations", []))
        
        # Get user message (last user turn for generation)
        user_messages = [m for m in messages if m["role"] == "user"]
        if not user_messages:
            continue
        
        # Find expected response
        expected = None
        for i, m in enumerate(messages):
            if m["role"] == "user" and i + 1 < len(messages):
                if messages[i + 1]["role"] == "assistant":
                    expected = messages[i + 1]["content"]
        
        # Build prompt (up to last user message)
        prompt_messages = []
        for m in messages:
            if m["role"] in ["system", "user"]:
                prompt_messages.append(m)
                if m["role"] == "user":
                    break
        
        # Generate
        input_ids = tokenizer.apply_chat_template(
            prompt_messages,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(model.device)
        
        with torch.no_grad():
            output = model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        
        generated = tokenizer.decode(
            output[0][len(input_ids[0]):],
            skip_special_tokens=True,
        )
        
        results.append({
            "prompt": prompt_messages[-1]["content"] if prompt_messages else "",
            "expected": expected,
            "generated": generated,
        })
    
    return results


def simple_accuracy(results: List[Dict[str, Any]]) -> float:
    """Calculate simple exact match accuracy."""
    if not results:
        return 0.0
    
    correct = sum(
        1 for r in results
        if r["expected"] and r["generated"].strip() == r["expected"].strip()
    )
    
    return correct / len(results)


def main():
    args = parse_args()
    
    # Load model
    model, tokenizer = load_model_and_tokenizer(args)
    
    # Load evaluation data
    print(f"\nLoading evaluation data from {args.eval_file}...")
    eval_data = load_eval_data(args.eval_file, args.max_samples)
    print(f"Loaded {len(eval_data)} samples")
    
    # Prepare texts for perplexity
    texts = []
    for item in eval_data:
        messages = item.get("messages", item.get("conversations", []))
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        texts.append(text)
    
    # Calculate perplexity
    print("\nCalculating perplexity...")
    perplexity = calculate_perplexity(model, tokenizer, texts)
    print(f"Perplexity: {perplexity:.4f}")
    
    # Generate responses and evaluate
    print("\nGenerating responses...")
    results = generate_responses(
        model,
        tokenizer,
        eval_data,
        max_new_tokens=args.max_new_tokens,
    )
    
    # Calculate metrics
    accuracy = simple_accuracy(results)
    print(f"\nExact Match Accuracy: {accuracy:.4f}")
    
    # Print sample results
    print("\n" + "="*50)
    print("Sample Results")
    print("="*50)
    for i, r in enumerate(results[:5]):
        print(f"\n[Sample {i+1}]")
        print(f"Prompt: {r['prompt'][:100]}...")
        print(f"Expected: {r['expected'][:100]}..." if r['expected'] else "Expected: N/A")
        print(f"Generated: {r['generated'][:100]}...")
    
    # Save results
    if args.output_file:
        output_data = {
            "perplexity": perplexity,
            "exact_match_accuracy": accuracy,
            "num_samples": len(eval_data),
            "results": results,
        }
        
        with open(args.output_file, "w", encoding="utf-8") as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        
        print(f"\nResults saved to {args.output_file}")
    
    # Summary
    print("\n" + "="*50)
    print("Evaluation Summary")
    print("="*50)
    print(f"Model: {args.model_path or args.model_name}")
    print(f"Samples: {len(eval_data)}")
    print(f"Perplexity: {perplexity:.4f}")
    print(f"Exact Match: {accuracy:.4f}")


if __name__ == "__main__":
    main()
