"""
Base Training Infrastructure
===========================
Foundational training utilities for all agent-specific SLMs.
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List, Callable, Tuple
import json
import os
import time
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Training configuration for SLMs."""
    
    # Paths
    output_dir: str = "./output"
    data_dir: str = "./data"
    
    # Training parameters
    num_epochs: int = 10
    batch_size: int = 16
    gradient_accumulation_steps: int = 4
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.1
    
    # Optimizer
    optimizer: str = "adamw"
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    
    # Scheduler
    scheduler: str = "cosine"
    
    # Evaluation
    eval_steps: int = 500
    save_steps: int = 1000
    logging_steps: int = 100
    
    # Mixed precision
    fp16: bool = True
    bf16: bool = False
    
    # Hardware
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers: int = 4
    
    # Checkpointing
    save_total_limit: int = 3
    resume_from_checkpoint: Optional[str] = None
    
    # Early stopping
    early_stopping_patience: int = 5
    early_stopping_threshold: float = 0.001
    
    # Agent-specific
    agent_type: str = "base"
    use_auxiliary_loss: bool = True
    auxiliary_loss_weight: float = 0.3


class SecurityDataset(Dataset):
    """Base dataset for security training data."""
    
    def __init__(
        self,
        data: List[Dict[str, Any]],
        tokenizer,
        max_length: int = 2048,
        include_labels: bool = True,
    ):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.include_labels = include_labels
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.data[idx]
        
        # Get input and optionally target text
        input_text = item.get("input", item.get("text", ""))
        target_text = item.get("output", item.get("target", input_text))
        
        # Encode input
        encoded = self.tokenizer.encode(
            input_text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
        )
        
        result = {
            "input_ids": torch.tensor(encoded["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(encoded["attention_mask"], dtype=torch.long),
        }
        
        # Add labels for training
        if self.include_labels:
            if target_text != input_text:
                # Seq2seq style - encode target separately
                target_encoded = self.tokenizer.encode(
                    target_text,
                    max_length=self.max_length,
                    padding="max_length",
                    truncation=True,
                )
                result["labels"] = torch.tensor(target_encoded["input_ids"], dtype=torch.long)
            else:
                # Causal LM style - labels are shifted input_ids
                result["labels"] = result["input_ids"].clone()
        
        # Add classification labels if present
        if "classification_label" in item:
            result["classification_labels"] = torch.tensor(item["classification_label"], dtype=torch.long)
        
        if "severity_label" in item:
            result["severity_labels"] = torch.tensor(item["severity_label"], dtype=torch.long)
        
        return result


class BaseTrainer:
    """
    Base trainer for Security SLMs.
    
    Provides:
    - Mixed precision training
    - Gradient accumulation
    - Learning rate scheduling
    - Checkpointing
    - Early stopping
    - Metrics logging
    """
    
    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        config: TrainingConfig,
        train_dataset: Optional[Dataset] = None,
        eval_dataset: Optional[Dataset] = None,
        compute_metrics: Optional[Callable] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.compute_metrics = compute_metrics
        
        self.device = torch.device(config.device)
        self.model.to(self.device)
        
        # Initialize training state
        self.global_step = 0
        self.epoch = 0
        self.best_metric = float("inf")
        self.early_stopping_counter = 0
        
        # Setup training components
        self._setup_optimizer()
        self._setup_scaler()
        
        # Create output directory
        os.makedirs(config.output_dir, exist_ok=True)
        
        # Training history
        self.history = {
            "train_loss": [],
            "eval_loss": [],
            "learning_rate": [],
            "metrics": [],
        }
    
    def _setup_optimizer(self):
        """Setup optimizer and scheduler."""
        # Separate weight decay for different parameter groups
        no_decay = ["bias", "LayerNorm.weight", "layernorm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in self.model.named_parameters() 
                          if not any(nd in n for nd in no_decay)],
                "weight_decay": self.config.weight_decay,
            },
            {
                "params": [p for n, p in self.model.named_parameters() 
                          if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]
        
        self.optimizer = AdamW(
            optimizer_grouped_parameters,
            lr=self.config.learning_rate,
            betas=(self.config.adam_beta1, self.config.adam_beta2),
            eps=self.config.adam_epsilon,
        )
    
    def _setup_scheduler(self, num_training_steps: int):
        """Setup learning rate scheduler."""
        num_warmup_steps = int(num_training_steps * self.config.warmup_ratio)
        
        if self.config.scheduler == "cosine":
            self.scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=num_training_steps - num_warmup_steps,
            )
        elif self.config.scheduler == "onecycle":
            self.scheduler = OneCycleLR(
                self.optimizer,
                max_lr=self.config.learning_rate,
                total_steps=num_training_steps,
                pct_start=self.config.warmup_ratio,
            )
        else:
            self.scheduler = None
    
    def _setup_scaler(self):
        """Setup mixed precision scaler."""
        self.scaler = None
        if self.config.fp16 and self.device.type == "cuda":
            self.scaler = torch.amp.GradScaler("cuda")
    
    def get_train_dataloader(self) -> DataLoader:
        """Create training dataloader."""
        return DataLoader(
            self.train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
            pin_memory=True,
            drop_last=True,
        )
    
    def get_eval_dataloader(self) -> DataLoader:
        """Create evaluation dataloader."""
        return DataLoader(
            self.eval_dataset,
            batch_size=self.config.batch_size * 2,
            shuffle=False,
            num_workers=self.config.num_workers,
            pin_memory=True,
        )
    
    def training_step(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Single training step."""
        # Move batch to device
        batch = {k: v.to(self.device) for k, v in batch.items()}
        
        # Forward pass with mixed precision
        with torch.amp.autocast("cuda", enabled=self.config.fp16):
            outputs = self.model(**batch)
            loss = outputs.get("loss", outputs.get("lm_loss", torch.tensor(0.0)))
        
        # Scale loss for gradient accumulation
        loss = loss / self.config.gradient_accumulation_steps
        
        # Backward pass
        if self.scaler:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()
        
        return loss.detach() * self.config.gradient_accumulation_steps
    
    def optimizer_step(self):
        """Optimizer step with gradient clipping."""
        if self.scaler:
            self.scaler.unscale_(self.optimizer)
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            self.config.max_grad_norm
        )
        
        if self.scaler:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        
        if self.scheduler:
            self.scheduler.step()
        
        self.optimizer.zero_grad()
        self.global_step += 1
    
    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        """Evaluate model on eval dataset."""
        self.model.eval()
        
        total_loss = 0.0
        total_samples = 0
        all_preds = []
        all_labels = []
        
        eval_dataloader = self.get_eval_dataloader()
        
        for batch in eval_dataloader:
            batch = {k: v.to(self.device) for k, v in batch.items()}
            
            with torch.amp.autocast("cuda", enabled=self.config.fp16):
                outputs = self.model(**batch)
            
            loss = outputs.get("loss", torch.tensor(0.0))
            total_loss += loss.item() * batch["input_ids"].size(0)
            total_samples += batch["input_ids"].size(0)
            
            # Collect predictions for metrics
            if "logits" in outputs:
                preds = outputs["logits"].argmax(dim=-1)
                all_preds.extend(preds.cpu().tolist())
            
            if "labels" in batch:
                all_labels.extend(batch["labels"].cpu().tolist())
        
        self.model.train()
        
        metrics = {
            "eval_loss": total_loss / total_samples,
        }
        
        # Compute additional metrics
        if self.compute_metrics and all_preds and all_labels:
            custom_metrics = self.compute_metrics(all_preds, all_labels)
            metrics.update(custom_metrics)
        
        return metrics
    
    def train(self) -> Dict[str, Any]:
        """Run full training loop."""
        if self.train_dataset is None:
            raise ValueError("No training dataset provided")
        
        train_dataloader = self.get_train_dataloader()
        num_training_steps = len(train_dataloader) * self.config.num_epochs
        
        self._setup_scheduler(num_training_steps)
        
        logger.info(f"Starting training for {self.config.num_epochs} epochs")
        logger.info(f"Total training steps: {num_training_steps}")
        logger.info(f"Device: {self.device}")
        
        # Resume from checkpoint if specified
        if self.config.resume_from_checkpoint:
            self.load_checkpoint(self.config.resume_from_checkpoint)
        
        self.model.train()
        
        for epoch in range(self.epoch, self.config.num_epochs):
            self.epoch = epoch
            epoch_loss = 0.0
            epoch_steps = 0
            
            for step, batch in enumerate(train_dataloader):
                loss = self.training_step(batch)
                epoch_loss += loss.item()
                epoch_steps += 1
                
                # Optimizer step after gradient accumulation
                if (step + 1) % self.config.gradient_accumulation_steps == 0:
                    self.optimizer_step()
                    
                    # Logging
                    if self.global_step % self.config.logging_steps == 0:
                        avg_loss = epoch_loss / epoch_steps
                        lr = self.optimizer.param_groups[0]["lr"]
                        logger.info(
                            f"Epoch {epoch} | Step {self.global_step} | "
                            f"Loss: {avg_loss:.4f} | LR: {lr:.2e}"
                        )
                        self.history["train_loss"].append(avg_loss)
                        self.history["learning_rate"].append(lr)
                    
                    # Evaluation
                    if self.eval_dataset and self.global_step % self.config.eval_steps == 0:
                        metrics = self.evaluate()
                        logger.info(f"Eval metrics: {metrics}")
                        self.history["eval_loss"].append(metrics["eval_loss"])
                        self.history["metrics"].append(metrics)
                        
                        # Early stopping check
                        if self._check_early_stopping(metrics["eval_loss"]):
                            logger.info("Early stopping triggered")
                            break
                    
                    # Save checkpoint
                    if self.global_step % self.config.save_steps == 0:
                        self.save_checkpoint()
            
            if self.early_stopping_counter >= self.config.early_stopping_patience:
                break
        
        # Final save
        self.save_checkpoint(final=True)
        
        return self.history
    
    def _check_early_stopping(self, metric: float) -> bool:
        """Check if training should stop early."""
        if metric < self.best_metric - self.config.early_stopping_threshold:
            self.best_metric = metric
            self.early_stopping_counter = 0
            return False
        else:
            self.early_stopping_counter += 1
            return self.early_stopping_counter >= self.config.early_stopping_patience
    
    def save_checkpoint(self, final: bool = False):
        """Save training checkpoint."""
        checkpoint_name = "final" if final else f"checkpoint-{self.global_step}"
        checkpoint_dir = os.path.join(self.config.output_dir, checkpoint_name)
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Save model
        self.model.save_pretrained(checkpoint_dir)
        
        # Save tokenizer
        self.tokenizer.save(checkpoint_dir)
        
        # Save training state
        state = {
            "global_step": self.global_step,
            "epoch": self.epoch,
            "best_metric": self.best_metric,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "history": self.history,
        }
        
        if self.scheduler:
            state["scheduler_state_dict"] = self.scheduler.state_dict()
        
        if self.scaler:
            state["scaler_state_dict"] = self.scaler.state_dict()
        
        torch.save(state, os.path.join(checkpoint_dir, "trainer_state.pt"))
        
        # Save config
        with open(os.path.join(checkpoint_dir, "training_config.json"), "w") as f:
            json.dump(self.config.__dict__, f, indent=2)
        
        logger.info(f"Saved checkpoint to {checkpoint_dir}")
        
        # Manage checkpoint limit
        self._manage_checkpoints()
    
    def _manage_checkpoints(self):
        """Remove old checkpoints beyond save limit."""
        checkpoints = sorted([
            d for d in os.listdir(self.config.output_dir)
            if d.startswith("checkpoint-") and os.path.isdir(
                os.path.join(self.config.output_dir, d)
            )
        ], key=lambda x: int(x.split("-")[1]))
        
        while len(checkpoints) > self.config.save_total_limit:
            oldest = checkpoints.pop(0)
            import shutil
            shutil.rmtree(os.path.join(self.config.output_dir, oldest))
    
    def load_checkpoint(self, checkpoint_dir: str):
        """Load training checkpoint."""
        # Load model
        self.model = self.model.__class__.from_pretrained(checkpoint_dir)
        self.model.to(self.device)
        
        # Load training state
        state_path = os.path.join(checkpoint_dir, "trainer_state.pt")
        if os.path.exists(state_path):
            state = torch.load(state_path, map_location=self.device)
            
            self.global_step = state["global_step"]
            self.epoch = state["epoch"]
            self.best_metric = state["best_metric"]
            self.optimizer.load_state_dict(state["optimizer_state_dict"])
            self.history = state["history"]
            
            if self.scheduler and "scheduler_state_dict" in state:
                self.scheduler.load_state_dict(state["scheduler_state_dict"])
            
            if self.scaler and "scaler_state_dict" in state:
                self.scaler.load_state_dict(state["scaler_state_dict"])
        
        logger.info(f"Loaded checkpoint from {checkpoint_dir}")


class SyntheticDataGenerator:
    """Base class for generating synthetic training data."""
    
    def __init__(self, seed: int = 42):
        import random
        import numpy as np
        
        self.seed = seed
        random.seed(seed)
        np.random.seed(seed)
    
    def generate(self, num_samples: int) -> List[Dict[str, Any]]:
        """Generate synthetic training samples."""
        raise NotImplementedError("Subclasses must implement generate()")
    
    def save(self, data: List[Dict[str, Any]], path: str):
        """Save generated data to file."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
    
    def load(self, path: str) -> List[Dict[str, Any]]:
        """Load data from file."""
        with open(path) as f:
            return json.load(f)
