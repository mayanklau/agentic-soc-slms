#!/usr/bin/env python3
"""
Unified Training Script for Agentic SOC SLMs

Train any or all of the 9 specialized security agents with consistent
configuration and monitoring.

Usage:
    python train_all.py --agents detection triage --epochs 10
    python train_all.py --all --epochs 20 --output_dir ./models
"""

import argparse
import os
import sys
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Agent configurations
AGENT_CONFIGS = {
    "detection": {
        "module": "detection.detection_slm",
        "slm_factory": "create_detection_slm",
        "tokenizer_class": "DetectionTokenizer",
        "data_generator": "DetectionDataGenerator",
        "default_epochs": 10,
        "default_batch_size": 16,
        "default_lr": 2e-4,
    },
    "triage": {
        "module": "triage.triage_slm",
        "slm_factory": "create_triage_slm",
        "tokenizer_class": "TriageTokenizer",
        "data_generator": "TriageDataGenerator",
        "default_epochs": 10,
        "default_batch_size": 16,
        "default_lr": 2e-4,
    },
    "threat_intel": {
        "module": "threat_intel.threat_intel_slm",
        "slm_factory": "create_threat_intel_slm",
        "tokenizer_class": "ThreatIntelTokenizer",
        "data_generator": "ThreatIntelDataGenerator",
        "default_epochs": 15,
        "default_batch_size": 8,
        "default_lr": 1e-4,
    },
    "investigation": {
        "module": "investigation.investigation_slm",
        "slm_factory": "create_investigation_slm",
        "tokenizer_class": "InvestigationTokenizer",
        "data_generator": "InvestigationDataGenerator",
        "default_epochs": 12,
        "default_batch_size": 12,
        "default_lr": 2e-4,
    },
    "response": {
        "module": "response.response_slm",
        "slm_factory": "create_response_slm",
        "tokenizer_class": "ResponseTokenizer",
        "data_generator": "ResponseDataGenerator",
        "default_epochs": 12,
        "default_batch_size": 12,
        "default_lr": 2e-4,
    },
    "hunting": {
        "module": "hunting.hunting_slm",
        "slm_factory": "create_hunting_slm",
        "tokenizer_class": "HuntingTokenizer",
        "data_generator": "HuntingDataGenerator",
        "default_epochs": 15,
        "default_batch_size": 10,
        "default_lr": 1.5e-4,
    },
    "forensics": {
        "module": "forensics.forensics_slm",
        "slm_factory": "create_forensics_slm",
        "tokenizer_class": "ForensicsTokenizer",
        "data_generator": "ForensicsDataGenerator",
        "default_epochs": 12,
        "default_batch_size": 12,
        "default_lr": 2e-4,
    },
    "compliance": {
        "module": "compliance.compliance_slm",
        "slm_factory": "create_compliance_slm",
        "tokenizer_class": "ComplianceTokenizer",
        "data_generator": "ComplianceDataGenerator",
        "default_epochs": 10,
        "default_batch_size": 14,
        "default_lr": 2e-4,
    },
    "orchestrator": {
        "module": "orchestrator.orchestrator_slm",
        "slm_factory": "create_orchestrator_slm",
        "tokenizer_class": "OrchestratorTokenizer",
        "data_generator": "OrchestratorDataGenerator",
        "default_epochs": 15,
        "default_batch_size": 8,
        "default_lr": 1e-4,
    },
}


class SyntheticDataset(Dataset):
    """Dataset wrapper for synthetic training data."""
    
    def __init__(self, samples: List[Dict], tokenizer, max_length: int = 2048):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Tokenize input
        if isinstance(sample, dict):
            text = json.dumps(sample)
        else:
            text = str(sample)
        
        tokens = self.tokenizer.encode(text)
        
        # Truncate/pad
        if len(tokens) > self.max_length:
            tokens = tokens[:self.max_length]
        else:
            tokens = tokens + [self.tokenizer.pad_token_id] * (self.max_length - len(tokens))
        
        input_ids = torch.tensor(tokens[:-1], dtype=torch.long)
        labels = torch.tensor(tokens[1:], dtype=torch.long)
        
        return {"input_ids": input_ids, "labels": labels}


def import_agent_components(agent_name: str):
    """Dynamically import agent components."""
    config = AGENT_CONFIGS[agent_name]
    
    # Import the module
    import importlib
    module = importlib.import_module(f".{config['module']}", package="agentic_soc_slms")
    
    # Get components
    factory = getattr(module, config["slm_factory"])
    tokenizer_cls = getattr(module, config["tokenizer_class"])
    data_gen_cls = getattr(module, config["data_generator"])
    
    return factory, tokenizer_cls, data_gen_cls


def train_agent(
    agent_name: str,
    output_dir: Path,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    num_samples: int,
    device: str,
    mixed_precision: bool = True,
    gradient_accumulation: int = 4,
    save_every: int = 1,
) -> Dict[str, Any]:
    """Train a single agent."""
    
    logger.info(f"=" * 60)
    logger.info(f"Training {agent_name.upper()} Agent")
    logger.info(f"=" * 60)
    
    # Create output directory
    agent_output = output_dir / agent_name
    agent_output.mkdir(parents=True, exist_ok=True)
    
    # Import components
    try:
        factory, tokenizer_cls, data_gen_cls = import_agent_components(agent_name)
    except Exception as e:
        logger.error(f"Failed to import {agent_name}: {e}")
        return {"status": "failed", "error": str(e)}
    
    # Create tokenizer
    logger.info("Creating tokenizer...")
    tokenizer = tokenizer_cls()
    
    # Create model
    logger.info("Creating model...")
    model = factory(vocab_size=tokenizer.vocab_size)
    model = model.to(device)
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {num_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")
    
    # Generate training data
    logger.info(f"Generating {num_samples} training samples...")
    data_gen = data_gen_cls()
    train_samples = data_gen.generate_dataset(int(num_samples * 0.9))
    val_samples = data_gen.generate_dataset(int(num_samples * 0.1))
    
    # Create datasets
    train_dataset = SyntheticDataset(train_samples, tokenizer)
    val_dataset = SyntheticDataset(val_samples, tokenizer)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size,
        num_workers=0,
    )
    
    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0.01,
        betas=(0.9, 0.95),
    )
    
    total_steps = len(train_loader) * epochs // gradient_accumulation
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=learning_rate * 0.1
    )
    
    # Mixed precision
    scaler = torch.cuda.amp.GradScaler() if mixed_precision and device == "cuda" else None
    
    # Training loop
    best_val_loss = float("inf")
    history = {"train_loss": [], "val_loss": [], "lr": []}
    
    logger.info(f"Starting training for {epochs} epochs...")
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        num_batches = 0
        
        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            
            # Forward pass
            if scaler:
                with torch.cuda.amp.autocast():
                    outputs = model(input_ids, labels=labels)
                    loss = outputs["loss"] / gradient_accumulation
                
                scaler.scale(loss).backward()
                
                if (batch_idx + 1) % gradient_accumulation == 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
                    scheduler.step()
            else:
                outputs = model(input_ids, labels=labels)
                loss = outputs["loss"] / gradient_accumulation
                loss.backward()
                
                if (batch_idx + 1) % gradient_accumulation == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad()
                    scheduler.step()
            
            total_loss += loss.item() * gradient_accumulation
            num_batches += 1
        
        avg_train_loss = total_loss / num_batches
        
        # Validation
        model.eval()
        val_loss = 0
        val_batches = 0
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                labels = batch["labels"].to(device)
                
                outputs = model(input_ids, labels=labels)
                val_loss += outputs["loss"].item()
                val_batches += 1
        
        avg_val_loss = val_loss / val_batches if val_batches > 0 else 0
        current_lr = scheduler.get_last_lr()[0]
        
        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["lr"].append(current_lr)
        
        logger.info(
            f"Epoch {epoch + 1}/{epochs} - "
            f"Train Loss: {avg_train_loss:.4f} - "
            f"Val Loss: {avg_val_loss:.4f} - "
            f"LR: {current_lr:.2e}"
        )
        
        # Save checkpoint
        if (epoch + 1) % save_every == 0 or avg_val_loss < best_val_loss:
            checkpoint = {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": avg_train_loss,
                "val_loss": avg_val_loss,
            }
            
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save(checkpoint, agent_output / "best_model.pt")
                logger.info(f"Saved best model with val_loss: {avg_val_loss:.4f}")
            
            torch.save(checkpoint, agent_output / f"checkpoint_epoch_{epoch + 1}.pt")
    
    # Save final model
    torch.save(model.state_dict(), agent_output / "model.pt")
    
    # Save tokenizer vocab
    tokenizer.save(agent_output / "tokenizer.json")
    
    # Save training history
    with open(agent_output / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    
    # Save config
    config = {
        "agent": agent_name,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "num_samples": num_samples,
        "num_parameters": num_params,
        "best_val_loss": best_val_loss,
        "trained_at": datetime.utcnow().isoformat(),
    }
    with open(agent_output / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    
    logger.info(f"Training complete! Model saved to {agent_output}")
    
    return {
        "status": "success",
        "agent": agent_name,
        "best_val_loss": best_val_loss,
        "final_train_loss": history["train_loss"][-1],
        "output_dir": str(agent_output),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Train Agentic SOC SLM Agents",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    # Agent selection
    parser.add_argument(
        "--agents",
        nargs="+",
        choices=list(AGENT_CONFIGS.keys()),
        help="Agents to train (space-separated)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Train all agents",
    )
    
    # Training parameters
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./models",
        help="Output directory for trained models",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of training epochs (uses agent defaults if not specified)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Batch size (uses agent defaults if not specified)",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=None,
        help="Learning rate (uses agent defaults if not specified)",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=10000,
        help="Number of synthetic training samples",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to train on",
    )
    parser.add_argument(
        "--no_mixed_precision",
        action="store_true",
        help="Disable mixed precision training",
    )
    parser.add_argument(
        "--gradient_accumulation",
        type=int,
        default=4,
        help="Gradient accumulation steps",
    )
    
    args = parser.parse_args()
    
    # Determine agents to train
    if args.all:
        agents_to_train = list(AGENT_CONFIGS.keys())
    elif args.agents:
        agents_to_train = args.agents
    else:
        parser.error("Must specify --agents or --all")
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Training {len(agents_to_train)} agents: {agents_to_train}")
    logger.info(f"Device: {args.device}")
    logger.info(f"Output directory: {output_dir}")
    
    # Train each agent
    results = []
    for agent_name in agents_to_train:
        config = AGENT_CONFIGS[agent_name]
        
        result = train_agent(
            agent_name=agent_name,
            output_dir=output_dir,
            epochs=args.epochs or config["default_epochs"],
            batch_size=args.batch_size or config["default_batch_size"],
            learning_rate=args.learning_rate or config["default_lr"],
            num_samples=args.samples,
            device=args.device,
            mixed_precision=not args.no_mixed_precision,
            gradient_accumulation=args.gradient_accumulation,
        )
        results.append(result)
    
    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("TRAINING SUMMARY")
    logger.info("=" * 60)
    
    for result in results:
        status = "✓" if result["status"] == "success" else "✗"
        if result["status"] == "success":
            logger.info(
                f"{status} {result['agent']:15} - "
                f"Val Loss: {result['best_val_loss']:.4f} - "
                f"Saved to: {result['output_dir']}"
            )
        else:
            logger.info(f"{status} {result.get('agent', 'unknown'):15} - FAILED: {result.get('error')}")
    
    # Save overall summary
    summary_path = output_dir / "training_summary.json"
    with open(summary_path, "w") as f:
        json.dump({
            "timestamp": datetime.utcnow().isoformat(),
            "agents_trained": agents_to_train,
            "results": results,
        }, f, indent=2)
    
    logger.info(f"\nSummary saved to {summary_path}")


if __name__ == "__main__":
    main()
