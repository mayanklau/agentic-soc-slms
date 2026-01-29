"""
Base Security SLM Model Architecture
====================================
Foundational transformer architecture optimized for security operations.
All agent-specific SLMs inherit from this base.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict, Any, List
import math


@dataclass
class SLMConfig:
    """Configuration for Security SLM models."""
    
    # Model architecture
    vocab_size: int = 32000
    hidden_size: int = 768
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    intermediate_size: int = 3072
    hidden_act: str = "gelu"
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1
    max_position_embeddings: int = 2048
    type_vocab_size: int = 2
    initializer_range: float = 0.02
    layer_norm_eps: float = 1e-12
    
    # Security-specific settings
    agent_type: str = "base"
    use_security_embeddings: bool = True
    num_security_labels: int = 64
    use_rotary_embeddings: bool = True
    use_flash_attention: bool = True
    
    # Generation settings
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    
    # Specialized heads
    use_classification_head: bool = False
    use_extraction_head: bool = False
    use_severity_head: bool = False
    num_severity_levels: int = 5
    
    # Memory efficiency
    gradient_checkpointing: bool = False
    use_cache: bool = True


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding for better long-context handling."""
    
    def __init__(self, dim: int, max_seq_len: int = 2048, base: int = 10000):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self._build_cache(max_seq_len)
    
    def _build_cache(self, seq_len: int):
        t = torch.arange(seq_len, device=self.inv_freq.device)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :])
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :])
    
    def forward(self, x: torch.Tensor, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.max_seq_len:
            self._build_cache(seq_len)
        return (
            self.cos_cached[:, :, :seq_len, :],
            self.sin_cached[:, :, :seq_len, :]
        )


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dims of the input."""
    x1, x2 = x[..., :x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, 
                          cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to queries and keys."""
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class SecurityAttention(nn.Module):
    """Multi-head attention with security-aware optimizations."""
    
    def __init__(self, config: SLMConfig):
        super().__init__()
        self.config = config
        self.num_attention_heads = config.num_attention_heads
        self.hidden_size = config.hidden_size
        self.head_dim = config.hidden_size // config.num_attention_heads
        
        if self.head_dim * self.num_attention_heads != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_attention_heads"
            )
        
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size)
        
        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)
        
        if config.use_rotary_embeddings:
            self.rotary_emb = RotaryEmbedding(
                self.head_dim, 
                max_seq_len=config.max_position_embeddings
            )
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        batch_size, seq_len, _ = hidden_states.size()
        
        # Project to Q, K, V
        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)
        
        # Reshape for multi-head attention
        query_states = query_states.view(batch_size, seq_len, self.num_attention_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(batch_size, seq_len, self.num_attention_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(batch_size, seq_len, self.num_attention_heads, self.head_dim).transpose(1, 2)
        
        # Apply rotary embeddings
        if self.config.use_rotary_embeddings:
            cos, sin = self.rotary_emb(value_states, seq_len)
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        
        # Handle KV cache
        if past_key_value is not None:
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)
        
        past_key_value = (key_states, value_states) if use_cache else None
        
        # Compute attention
        attn_weights = torch.matmul(query_states, key_states.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)
        
        return attn_output, past_key_value


class SecurityMLP(nn.Module):
    """Feed-forward network with GELU activation."""
    
    def __init__(self, config: SLMConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size)
        self.act_fn = nn.GELU()
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SwiGLU-style activation
        gate = self.act_fn(self.gate_proj(x))
        up = self.up_proj(x)
        x = gate * up
        x = self.down_proj(x)
        x = self.dropout(x)
        return x


class SecurityTransformerBlock(nn.Module):
    """Single transformer block optimized for security tasks."""
    
    def __init__(self, config: SLMConfig):
        super().__init__()
        self.attention = SecurityAttention(config)
        self.mlp = SecurityMLP(config)
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        # Pre-norm architecture
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, present_key_value = self.attention(
            hidden_states, attention_mask, past_key_value, use_cache
        )
        hidden_states = residual + hidden_states
        
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        
        return hidden_states, present_key_value


class SecurityEmbeddings(nn.Module):
    """Enhanced embeddings with security-specific token types."""
    
    def __init__(self, config: SLMConfig):
        super().__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        
        if not config.use_rotary_embeddings:
            self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        
        if config.use_security_embeddings:
            self.security_type_embeddings = nn.Embedding(config.num_security_labels, config.hidden_size)
        
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.config = config
    
    def forward(
        self,
        input_ids: torch.Tensor,
        security_type_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        seq_len = input_ids.size(1)
        
        embeddings = self.word_embeddings(input_ids)
        
        if not self.config.use_rotary_embeddings:
            if position_ids is None:
                position_ids = torch.arange(seq_len, dtype=torch.long, device=input_ids.device)
                position_ids = position_ids.unsqueeze(0).expand_as(input_ids)
            embeddings = embeddings + self.position_embeddings(position_ids)
        
        if self.config.use_security_embeddings and security_type_ids is not None:
            embeddings = embeddings + self.security_type_embeddings(security_type_ids)
        
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        
        return embeddings


class BaseSecuritySLM(nn.Module):
    """
    Base Security Small Language Model.
    
    This is the foundational model that all agent-specific SLMs inherit from.
    It provides core transformer architecture with security-specific optimizations.
    """
    
    def __init__(self, config: SLMConfig):
        super().__init__()
        self.config = config
        
        self.embeddings = SecurityEmbeddings(config)
        self.layers = nn.ModuleList([
            SecurityTransformerBlock(config) 
            for _ in range(config.num_hidden_layers)
        ])
        self.norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        
        # Language modeling head
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        
        # Optional specialized heads
        if config.use_classification_head:
            self.classification_head = nn.Linear(config.hidden_size, config.num_security_labels)
        
        if config.use_severity_head:
            self.severity_head = nn.Linear(config.hidden_size, config.num_severity_levels)
        
        if config.use_extraction_head:
            self.extraction_head = nn.Linear(config.hidden_size, 2)  # start/end
        
        # Weight tying
        self.lm_head.weight = self.embeddings.word_embeddings.weight
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module: nn.Module):
        """Initialize weights."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
    
    def get_input_embeddings(self) -> nn.Embedding:
        return self.embeddings.word_embeddings
    
    def set_input_embeddings(self, value: nn.Embedding):
        self.embeddings.word_embeddings = value
    
    def _prepare_attention_mask(
        self,
        attention_mask: Optional[torch.Tensor],
        batch_size: int,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Prepare 4D causal attention mask."""
        if attention_mask is None:
            attention_mask = torch.ones((batch_size, seq_len), device=device)
        
        # Create causal mask
        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=dtype),
            diagonal=1
        )
        
        # Combine with padding mask
        padding_mask = attention_mask[:, None, None, :].to(dtype)
        padding_mask = (1.0 - padding_mask) * float("-inf")
        
        combined_mask = causal_mask[None, None, :, :] + padding_mask
        
        return combined_mask
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        security_type_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
        labels: Optional[torch.Tensor] = None,
        classification_labels: Optional[torch.Tensor] = None,
        severity_labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        
        # Get embeddings
        hidden_states = self.embeddings(input_ids, security_type_ids, position_ids)
        
        # Prepare attention mask
        attention_mask = self._prepare_attention_mask(
            attention_mask, batch_size, seq_len, device, hidden_states.dtype
        )
        
        # Process through transformer layers
        all_hidden_states = () if output_hidden_states else None
        present_key_values = () if use_cache else None
        
        for i, layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)
            
            past_key_value = past_key_values[i] if past_key_values else None
            
            hidden_states, present_key_value = layer(
                hidden_states, attention_mask, past_key_value, use_cache
            )
            
            if use_cache:
                present_key_values += (present_key_value,)
        
        hidden_states = self.norm(hidden_states)
        
        if output_hidden_states:
            all_hidden_states += (hidden_states,)
        
        # Compute outputs
        lm_logits = self.lm_head(hidden_states)
        
        outputs = {
            "logits": lm_logits,
            "hidden_states": all_hidden_states,
            "past_key_values": present_key_values,
            "last_hidden_state": hidden_states,
        }
        
        # Compute losses if labels provided
        loss = None
        
        if labels is not None:
            shift_logits = lm_logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1)
            )
            outputs["loss"] = loss
        
        # Classification head
        if self.config.use_classification_head and classification_labels is not None:
            cls_logits = self.classification_head(hidden_states[:, 0])
            cls_loss = F.cross_entropy(cls_logits, classification_labels)
            outputs["classification_logits"] = cls_logits
            outputs["classification_loss"] = cls_loss
            if loss is not None:
                outputs["loss"] = loss + 0.5 * cls_loss
        
        # Severity head
        if self.config.use_severity_head and severity_labels is not None:
            sev_logits = self.severity_head(hidden_states[:, 0])
            sev_loss = F.cross_entropy(sev_logits, severity_labels)
            outputs["severity_logits"] = sev_logits
            outputs["severity_loss"] = sev_loss
            if loss is not None:
                outputs["loss"] = outputs.get("loss", loss) + 0.3 * sev_loss
        
        return outputs
    
    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.9,
        do_sample: bool = True,
        eos_token_id: Optional[int] = None,
        pad_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """Generate tokens autoregressively."""
        eos_token_id = eos_token_id or self.config.eos_token_id
        pad_token_id = pad_token_id or self.config.pad_token_id
        
        batch_size = input_ids.shape[0]
        past_key_values = None
        
        for _ in range(max_new_tokens):
            outputs = self.forward(
                input_ids if past_key_values is None else input_ids[:, -1:],
                past_key_values=past_key_values,
                use_cache=True,
            )
            
            logits = outputs["logits"][:, -1, :]
            past_key_values = outputs["past_key_values"]
            
            # Apply temperature
            if temperature > 0:
                logits = logits / temperature
            
            # Top-k filtering
            if top_k > 0:
                indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
                logits[indices_to_remove] = float("-inf")
            
            # Top-p (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = float("-inf")
            
            # Sample or argmax
            if do_sample:
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
            
            input_ids = torch.cat([input_ids, next_token], dim=-1)
            
            # Check for EOS
            if (next_token == eos_token_id).all():
                break
        
        return input_ids
    
    def get_num_params(self) -> int:
        """Return total number of parameters."""
        return sum(p.numel() for p in self.parameters())
    
    def save_pretrained(self, path: str):
        """Save model and config to path."""
        import json
        import os
        os.makedirs(path, exist_ok=True)
        
        torch.save(self.state_dict(), os.path.join(path, "model.pt"))
        
        with open(os.path.join(path, "config.json"), "w") as f:
            json.dump(self.config.__dict__, f, indent=2)
    
    @classmethod
    def from_pretrained(cls, path: str, device: str = "cpu") -> "BaseSecuritySLM":
        """Load model from pretrained path."""
        import json
        import os
        
        with open(os.path.join(path, "config.json")) as f:
            config_dict = json.load(f)
        
        config = SLMConfig(**config_dict)
        model = cls(config)
        
        state_dict = torch.load(os.path.join(path, "model.pt"), map_location=device)
        model.load_state_dict(state_dict)
        
        return model
