"""
Base Inference Engine
====================
Production-ready inference utilities for deployed SLMs.
"""

import torch
import torch.nn.functional as F
from typing import Dict, Any, List, Optional, Union, Generator
from dataclasses import dataclass
import time
import json
from concurrent.futures import ThreadPoolExecutor
import logging

logger = logging.getLogger(__name__)


@dataclass
class InferenceConfig:
    """Configuration for inference."""
    
    # Generation parameters
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_k: int = 50
    top_p: float = 0.9
    do_sample: bool = True
    repetition_penalty: float = 1.1
    
    # Batching
    batch_size: int = 1
    max_batch_wait_ms: int = 50
    
    # Caching
    use_kv_cache: bool = True
    
    # Performance
    use_fp16: bool = True
    compile_model: bool = False
    
    # Timeouts
    timeout_seconds: float = 30.0
    
    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class InferenceEngine:
    """
    Production inference engine for Security SLMs.
    
    Features:
    - KV caching for fast generation
    - Batched inference
    - Streaming generation
    - Structured output parsing
    - Performance monitoring
    """
    
    def __init__(
        self,
        model,
        tokenizer,
        config: Optional[InferenceConfig] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or InferenceConfig()
        
        self.device = torch.device(self.config.device)
        self.model.to(self.device)
        self.model.eval()
        
        # Optionally compile model for faster inference
        if self.config.compile_model and hasattr(torch, "compile"):
            self.model = torch.compile(self.model)
        
        # Metrics tracking
        self.metrics = {
            "total_requests": 0,
            "total_tokens_generated": 0,
            "total_latency_ms": 0,
            "errors": 0,
        }
    
    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        do_sample: Optional[bool] = None,
        stop_sequences: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Generate response for a single prompt.
        
        Returns:
            Dict with 'text', 'tokens', 'latency_ms', and optional 'parsed'
        """
        start_time = time.time()
        
        # Use config defaults if not specified
        max_new_tokens = max_new_tokens or self.config.max_new_tokens
        temperature = temperature if temperature is not None else self.config.temperature
        top_k = top_k or self.config.top_k
        top_p = top_p or self.config.top_p
        do_sample = do_sample if do_sample is not None else self.config.do_sample
        
        try:
            # Encode prompt
            encoded = self.tokenizer.encode(
                prompt,
                add_special_tokens=True,
                max_length=self.tokenizer.config.max_length - max_new_tokens,
                truncation=True,
                padding=False,
            )
            
            input_ids = torch.tensor([encoded["input_ids"]], device=self.device)
            attention_mask = torch.tensor([encoded["attention_mask"]], device=self.device)
            
            # Generate with mixed precision
            with torch.amp.autocast("cuda", enabled=self.config.use_fp16):
                output_ids = self._generate_tokens(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    do_sample=do_sample,
                    stop_sequences=stop_sequences,
                )
            
            # Decode output
            generated_ids = output_ids[0, input_ids.shape[1]:].tolist()
            generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            
            # Calculate metrics
            latency_ms = (time.time() - start_time) * 1000
            num_tokens = len(generated_ids)
            
            self.metrics["total_requests"] += 1
            self.metrics["total_tokens_generated"] += num_tokens
            self.metrics["total_latency_ms"] += latency_ms
            
            result = {
                "text": generated_text,
                "tokens": num_tokens,
                "latency_ms": latency_ms,
                "tokens_per_second": num_tokens / (latency_ms / 1000) if latency_ms > 0 else 0,
            }
            
            # Try to parse structured output
            parsed = self._try_parse_output(generated_text)
            if parsed:
                result["parsed"] = parsed
            
            return result
            
        except Exception as e:
            self.metrics["errors"] += 1
            logger.error(f"Generation error: {e}")
            return {
                "text": "",
                "tokens": 0,
                "latency_ms": (time.time() - start_time) * 1000,
                "error": str(e),
            }
    
    def _generate_tokens(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
        do_sample: bool,
        stop_sequences: Optional[List[str]] = None,
    ) -> torch.Tensor:
        """Core token generation with KV caching."""
        past_key_values = None
        generated = input_ids
        
        # Encode stop sequences
        stop_token_ids = []
        if stop_sequences:
            for seq in stop_sequences:
                encoded = self.tokenizer.encode(seq, add_special_tokens=False)
                if encoded["input_ids"]:
                    stop_token_ids.append(encoded["input_ids"])
        
        for _ in range(max_new_tokens):
            # Forward pass
            if past_key_values is None:
                outputs = self.model(
                    input_ids=generated,
                    attention_mask=attention_mask,
                    use_cache=self.config.use_kv_cache,
                )
            else:
                outputs = self.model(
                    input_ids=generated[:, -1:],
                    past_key_values=past_key_values,
                    use_cache=self.config.use_kv_cache,
                )
            
            logits = outputs["logits"][:, -1, :]
            past_key_values = outputs.get("past_key_values")
            
            # Apply repetition penalty
            if self.config.repetition_penalty != 1.0:
                for token_id in generated[0].tolist():
                    logits[0, token_id] /= self.config.repetition_penalty
            
            # Apply temperature
            if temperature > 0:
                logits = logits / temperature
            
            # Sample next token
            next_token = self._sample_token(logits, top_k, top_p, do_sample)
            
            # Append to generated
            generated = torch.cat([generated, next_token], dim=-1)
            attention_mask = torch.cat([
                attention_mask,
                torch.ones((1, 1), device=attention_mask.device)
            ], dim=-1)
            
            # Check for EOS
            if next_token.item() == self.tokenizer.eos_token_id:
                break
            
            # Check for stop sequences
            if stop_token_ids:
                generated_list = generated[0].tolist()
                for stop_ids in stop_token_ids:
                    if generated_list[-len(stop_ids):] == stop_ids:
                        return generated
        
        return generated
    
    def _sample_token(
        self,
        logits: torch.Tensor,
        top_k: int,
        top_p: float,
        do_sample: bool,
    ) -> torch.Tensor:
        """Sample next token from logits."""
        # Top-k filtering
        if top_k > 0:
            indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
            logits[indices_to_remove] = float("-inf")
        
        # Top-p filtering
        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            indices_to_remove = sorted_indices_to_remove.scatter(
                1, sorted_indices, sorted_indices_to_remove
            )
            logits[indices_to_remove] = float("-inf")
        
        # Sample or argmax
        if do_sample:
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
        else:
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
        
        return next_token
    
    def _try_parse_output(self, text: str) -> Optional[Dict[str, Any]]:
        """Try to parse structured output from generated text."""
        # Try JSON parsing
        try:
            # Look for JSON in the text
            import re
            json_match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        except:
            pass
        
        # Try key-value parsing
        try:
            result = {}
            for line in text.split("\n"):
                if ":" in line:
                    key, value = line.split(":", 1)
                    result[key.strip().lower().replace(" ", "_")] = value.strip()
            if result:
                return result
        except:
            pass
        
        return None
    
    def generate_stream(
        self,
        prompt: str,
        **kwargs
    ) -> Generator[str, None, None]:
        """
        Stream generation token by token.
        
        Yields tokens as they are generated.
        """
        max_new_tokens = kwargs.get("max_new_tokens", self.config.max_new_tokens)
        temperature = kwargs.get("temperature", self.config.temperature)
        top_k = kwargs.get("top_k", self.config.top_k)
        top_p = kwargs.get("top_p", self.config.top_p)
        do_sample = kwargs.get("do_sample", self.config.do_sample)
        
        # Encode prompt
        encoded = self.tokenizer.encode(prompt, add_special_tokens=True, padding=False)
        input_ids = torch.tensor([encoded["input_ids"]], device=self.device)
        
        past_key_values = None
        generated = input_ids
        
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=self.config.use_fp16):
            for _ in range(max_new_tokens):
                if past_key_values is None:
                    outputs = self.model(input_ids=generated, use_cache=True)
                else:
                    outputs = self.model(
                        input_ids=generated[:, -1:],
                        past_key_values=past_key_values,
                        use_cache=True
                    )
                
                logits = outputs["logits"][:, -1, :]
                past_key_values = outputs.get("past_key_values")
                
                if temperature > 0:
                    logits = logits / temperature
                
                next_token = self._sample_token(logits, top_k, top_p, do_sample)
                
                if next_token.item() == self.tokenizer.eos_token_id:
                    break
                
                generated = torch.cat([generated, next_token], dim=-1)
                
                # Decode and yield token
                token_text = self.tokenizer.decode([next_token.item()], skip_special_tokens=True)
                yield token_text
    
    def batch_generate(
        self,
        prompts: List[str],
        **kwargs
    ) -> List[Dict[str, Any]]:
        """Generate responses for multiple prompts in batch."""
        results = []
        
        for i in range(0, len(prompts), self.config.batch_size):
            batch = prompts[i:i + self.config.batch_size]
            batch_results = [self.generate(p, **kwargs) for p in batch]
            results.extend(batch_results)
        
        return results
    
    def classify(
        self,
        text: str,
        labels: List[str],
    ) -> Dict[str, float]:
        """
        Classify text into categories.
        
        Uses the model's classification head if available,
        otherwise uses generation-based classification.
        """
        if hasattr(self.model, "classification_head"):
            return self._classify_with_head(text, labels)
        else:
            return self._classify_with_generation(text, labels)
    
    @torch.no_grad()
    def _classify_with_head(
        self,
        text: str,
        labels: List[str],
    ) -> Dict[str, float]:
        """Classify using classification head."""
        encoded = self.tokenizer.encode(text, add_special_tokens=True)
        input_ids = torch.tensor([encoded["input_ids"]], device=self.device)
        
        with torch.amp.autocast("cuda", enabled=self.config.use_fp16):
            outputs = self.model(input_ids=input_ids)
        
        if "classification_logits" in outputs:
            logits = outputs["classification_logits"]
            probs = F.softmax(logits, dim=-1)[0]
            
            return {label: probs[i].item() for i, label in enumerate(labels)}
        
        return {}
    
    def _classify_with_generation(
        self,
        text: str,
        labels: List[str],
    ) -> Dict[str, float]:
        """Classify using generation-based approach."""
        prompt = f"Classify the following into one of [{', '.join(labels)}]:\n\n{text}\n\nClassification:"
        
        result = self.generate(
            prompt,
            max_new_tokens=20,
            temperature=0.1,
            do_sample=False,
        )
        
        generated = result["text"].strip().lower()
        
        # Simple matching
        scores = {}
        for label in labels:
            if label.lower() in generated:
                scores[label] = 1.0
            else:
                scores[label] = 0.0
        
        # Normalize
        total = sum(scores.values()) or 1.0
        return {k: v / total for k, v in scores.items()}
    
    def extract_entities(
        self,
        text: str,
        entity_types: Optional[List[str]] = None,
    ) -> Dict[str, List[str]]:
        """Extract security entities from text."""
        # Use tokenizer's IOC extraction
        _, iocs = self.tokenizer.normalize_iocs(text, replace=False)
        
        if entity_types:
            return {k: v for k, v in iocs.items() if k in entity_types}
        
        return iocs
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get inference performance metrics."""
        total_requests = self.metrics["total_requests"] or 1
        
        return {
            **self.metrics,
            "avg_latency_ms": self.metrics["total_latency_ms"] / total_requests,
            "avg_tokens_per_request": self.metrics["total_tokens_generated"] / total_requests,
            "error_rate": self.metrics["errors"] / total_requests,
        }
    
    def reset_metrics(self):
        """Reset performance metrics."""
        self.metrics = {
            "total_requests": 0,
            "total_tokens_generated": 0,
            "total_latency_ms": 0,
            "errors": 0,
        }
    
    @classmethod
    def from_pretrained(
        cls,
        model_class,
        tokenizer_class,
        path: str,
        config: Optional[InferenceConfig] = None,
    ) -> "InferenceEngine":
        """Load inference engine from pretrained path."""
        model = model_class.from_pretrained(path)
        tokenizer = tokenizer_class.load(path)
        
        return cls(model, tokenizer, config)
