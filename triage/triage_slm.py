"""
Triage Agent SLM
================
Specialized Small Language Model for alert prioritization, enrichment, and risk scoring.

Capabilities:
- Automatic alert prioritization
- Risk score calculation
- Context enrichment
- False positive assessment
- Alert correlation
- Analyst workload balancing
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional, Dict, Any, List, Tuple
import sys
import os
import math

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared.base_model import BaseSecuritySLM, SLMConfig
from shared.tokenizer_base import SecurityTokenizerBase, TokenizerConfig
from shared.training_base import BaseTrainer, TrainingConfig, SyntheticDataGenerator, SecurityDataset


@dataclass
class TriageSLMConfig(SLMConfig):
    """Configuration for Triage Agent SLM."""
    
    agent_type: str = "triage"
    
    # Triage-specific architecture
    use_classification_head: bool = True
    use_severity_head: bool = True
    num_severity_levels: int = 5
    
    # Priority scoring
    use_priority_head: bool = True
    num_priority_levels: int = 4  # P1, P2, P3, P4
    
    # Risk assessment
    use_risk_head: bool = True
    risk_factors: int = 8  # Different risk dimensions
    
    # False positive detection
    use_fp_detection_head: bool = True
    
    # Context relevance scoring
    use_context_head: bool = True
    num_context_factors: int = 16
    
    # Model size (balanced for triage speed)
    hidden_size: int = 512
    num_hidden_layers: int = 8
    num_attention_heads: int = 8
    intermediate_size: int = 2048
    max_position_embeddings: int = 2048


class TriageTokenizer(SecurityTokenizerBase):
    """Tokenizer specialized for triage tasks."""
    
    TRIAGE_VOCAB = [
        # Priority levels
        "p1_critical", "p2_high", "p3_medium", "p4_low",
        "priority_override", "priority_escalation", "priority_demotion",
        
        # Risk factors
        "asset_criticality", "data_sensitivity", "user_privilege",
        "network_exposure", "historical_risk", "threat_landscape",
        "vulnerability_score", "compliance_impact",
        
        # Risk levels
        "risk_critical", "risk_high", "risk_medium", "risk_low", "risk_minimal",
        
        # Enrichment fields
        "asset_info", "user_context", "network_context", "threat_intel",
        "historical_alerts", "related_events", "business_context",
        
        # False positive indicators
        "likely_fp", "unlikely_fp", "known_fp", "fp_pattern",
        "legitimate_activity", "expected_behavior", "authorized_action",
        "scheduled_maintenance", "testing_activity", "admin_action",
        
        # Triage actions
        "auto_close", "needs_investigation", "escalate_immediately",
        "aggregate_related", "defer_analysis", "request_context",
        
        # Alert status
        "triaged", "pending_triage", "auto_triaged", "manually_triaged",
        "needs_review", "confirmed_alert", "dismissed",
        
        # Correlation indicators
        "correlated_alert", "parent_alert", "child_alert", "related_alert",
        "attack_chain", "campaign_related", "isolated_event",
        
        # Business context
        "business_hours", "off_hours", "weekend", "holiday",
        "change_window", "freeze_period", "high_traffic_period",
        
        # Asset types
        "workstation", "server", "domain_controller", "database_server",
        "web_server", "email_server", "file_server", "vip_system",
        "critical_infrastructure", "dmz_host", "cloud_instance",
        
        # User types
        "standard_user", "privileged_user", "admin_user", "service_account",
        "vip_user", "contractor", "third_party", "system_account",
    ]
    
    def __init__(self, config: Optional[TokenizerConfig] = None):
        if config is None:
            config = TokenizerConfig(agent_type="triage")
        super().__init__(config)
        
        # Add triage-specific vocabulary
        self._add_tokens(self.TRIAGE_VOCAB)
        
        # Add special tokens for triage
        triage_special = [
            "<ALERT>", "</ALERT>", "<CONTEXT>", "</CONTEXT>",
            "<ASSET>", "</ASSET>", "<USER>", "</USER>",
            "<RISK>", "</RISK>", "<PRIORITY>", "</PRIORITY>",
            "<ENRICHMENT>", "</ENRICHMENT>", "<CORRELATION>", "</CORRELATION>",
        ]
        self._add_tokens(triage_special)
    
    def encode_alert_for_triage(self, alert: Dict[str, Any], context: Optional[Dict] = None) -> Dict[str, Any]:
        """Encode an alert with context for triage."""
        parts = ["<ALERT>"]
        
        # Core alert fields
        for field in ["alert_id", "severity", "source", "title", "description"]:
            if field in alert:
                parts.append(f"{field}={alert[field]}")
        
        parts.append("</ALERT>")
        
        # Add context if available
        if context:
            parts.append("<CONTEXT>")
            
            if "asset" in context:
                parts.append("<ASSET>")
                for k, v in context["asset"].items():
                    parts.append(f"{k}={v}")
                parts.append("</ASSET>")
            
            if "user" in context:
                parts.append("<USER>")
                for k, v in context["user"].items():
                    parts.append(f"{k}={v}")
                parts.append("</USER>")
            
            if "historical" in context:
                parts.append(f"historical_alerts={context['historical']}")
            
            parts.append("</CONTEXT>")
        
        parts.append("\nTriage this alert and determine priority:")
        
        text = " ".join(parts)
        return self.encode(text, return_security_type_ids=True)


class PriorityHead(nn.Module):
    """Classification head for priority assignment."""
    
    def __init__(self, config: TriageSLMConfig):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, config.num_priority_levels)
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = hidden_states[:, 0]  # CLS token
        x = self.dropout(x)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        return self.classifier(x)


class RiskAssessmentHead(nn.Module):
    """Multi-factor risk assessment head."""
    
    def __init__(self, config: TriageSLMConfig):
        super().__init__()
        self.factor_projections = nn.ModuleList([
            nn.Linear(config.hidden_size, config.hidden_size // 4)
            for _ in range(config.risk_factors)
        ])
        self.factor_scores = nn.ModuleList([
            nn.Linear(config.hidden_size // 4, 1)
            for _ in range(config.risk_factors)
        ])
        self.risk_aggregator = nn.Linear(config.risk_factors, 1)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
    
    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = hidden_states[:, 0]  # CLS token
        
        factor_outputs = []
        for proj, score in zip(self.factor_projections, self.factor_scores):
            factor = F.gelu(proj(x))
            factor = self.dropout(factor)
            factor_outputs.append(torch.sigmoid(score(factor)))
        
        # Stack factor scores
        factor_scores = torch.cat(factor_outputs, dim=-1)
        
        # Compute aggregate risk
        aggregate_risk = torch.sigmoid(self.risk_aggregator(factor_scores))
        
        return factor_scores, aggregate_risk


class FalsePositiveHead(nn.Module):
    """Binary classification for false positive detection."""
    
    def __init__(self, config: TriageSLMConfig):
        super().__init__()
        self.dense1 = nn.Linear(config.hidden_size, config.hidden_size // 2)
        self.dense2 = nn.Linear(config.hidden_size // 2, config.hidden_size // 4)
        self.classifier = nn.Linear(config.hidden_size // 4, 2)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = hidden_states[:, 0]
        x = F.gelu(self.dense1(x))
        x = self.dropout(x)
        x = F.gelu(self.dense2(x))
        x = self.dropout(x)
        return self.classifier(x)


class ContextRelevanceHead(nn.Module):
    """Score relevance of different context factors."""
    
    def __init__(self, config: TriageSLMConfig):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            config.hidden_size, num_heads=4, dropout=config.hidden_dropout_prob, batch_first=True
        )
        self.scorer = nn.Linear(config.hidden_size, config.num_context_factors)
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Self-attention over sequence
        attn_output, _ = self.attention(hidden_states, hidden_states, hidden_states)
        # Pool and score
        pooled = attn_output.mean(dim=1)
        return torch.sigmoid(self.scorer(pooled))


class TriageSLM(BaseSecuritySLM):
    """
    Triage Agent Small Language Model.
    
    Specialized for:
    - Alert prioritization
    - Risk score calculation
    - False positive detection
    - Context enrichment relevance
    - Analyst workload optimization
    """
    
    def __init__(self, config: TriageSLMConfig):
        super().__init__(config)
        self.config = config
        
        # Triage-specific heads
        if config.use_priority_head:
            self.priority_head = PriorityHead(config)
        
        if config.use_risk_head:
            self.risk_head = RiskAssessmentHead(config)
        
        if config.use_fp_detection_head:
            self.fp_head = FalsePositiveHead(config)
        
        if config.use_context_head:
            self.context_head = ContextRelevanceHead(config)
        
        # Initialize new weights
        self.apply(self._init_weights)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        security_type_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        priority_labels: Optional[torch.Tensor] = None,
        risk_labels: Optional[torch.Tensor] = None,
        fp_labels: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Dict[str, Any]:
        # Get base outputs
        outputs = super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            security_type_ids=security_type_ids,
            labels=labels,
            **kwargs
        )
        
        hidden_states = outputs["last_hidden_state"]
        
        # Priority classification
        if self.config.use_priority_head:
            priority_logits = self.priority_head(hidden_states)
            outputs["priority_logits"] = priority_logits
            
            if priority_labels is not None:
                priority_loss = F.cross_entropy(priority_logits, priority_labels)
                outputs["priority_loss"] = priority_loss
                if "loss" in outputs:
                    outputs["loss"] = outputs["loss"] + 0.4 * priority_loss
                else:
                    outputs["loss"] = priority_loss
        
        # Risk assessment
        if self.config.use_risk_head:
            factor_scores, aggregate_risk = self.risk_head(hidden_states)
            outputs["risk_factors"] = factor_scores
            outputs["risk_score"] = aggregate_risk
            
            if risk_labels is not None:
                risk_loss = F.mse_loss(aggregate_risk.squeeze(), risk_labels.float())
                outputs["risk_loss"] = risk_loss
                if "loss" in outputs:
                    outputs["loss"] = outputs["loss"] + 0.3 * risk_loss
        
        # False positive detection
        if self.config.use_fp_detection_head:
            fp_logits = self.fp_head(hidden_states)
            outputs["fp_logits"] = fp_logits
            outputs["fp_probability"] = F.softmax(fp_logits, dim=-1)[:, 1]
            
            if fp_labels is not None:
                fp_loss = F.cross_entropy(fp_logits, fp_labels)
                outputs["fp_loss"] = fp_loss
                if "loss" in outputs:
                    outputs["loss"] = outputs["loss"] + 0.2 * fp_loss
        
        # Context relevance
        if self.config.use_context_head:
            context_scores = self.context_head(hidden_states)
            outputs["context_relevance"] = context_scores
        
        return outputs
    
    def triage(
        self,
        alert: Dict[str, Any],
        context: Optional[Dict] = None,
        tokenizer: TriageTokenizer = None,
    ) -> Dict[str, Any]:
        """
        Triage a single alert.
        
        Returns:
        - priority: str (P1-P4)
        - risk_score: float (0-1)
        - risk_factors: Dict[str, float]
        - fp_probability: float
        - recommended_action: str
        - reasoning: str
        """
        self.eval()
        
        # Encode alert
        encoded = tokenizer.encode_alert_for_triage(alert, context)
        input_ids = torch.tensor([encoded["input_ids"]], device=next(self.parameters()).device)
        attention_mask = torch.tensor([encoded["attention_mask"]], device=input_ids.device)
        
        with torch.no_grad():
            outputs = self.forward(input_ids=input_ids, attention_mask=attention_mask)
        
        result = {}
        
        # Priority
        if "priority_logits" in outputs:
            priority_idx = outputs["priority_logits"].argmax(dim=-1).item()
            priority_map = ["P1", "P2", "P3", "P4"]
            result["priority"] = priority_map[priority_idx]
            result["priority_confidence"] = F.softmax(outputs["priority_logits"], dim=-1).max().item()
        
        # Risk score
        if "risk_score" in outputs:
            result["risk_score"] = outputs["risk_score"].item()
            
            risk_factor_names = [
                "asset_criticality", "data_sensitivity", "user_privilege",
                "network_exposure", "historical_risk", "threat_landscape",
                "vulnerability_score", "compliance_impact"
            ]
            result["risk_factors"] = {
                name: outputs["risk_factors"][0, i].item()
                for i, name in enumerate(risk_factor_names)
            }
        
        # False positive
        if "fp_probability" in outputs:
            result["fp_probability"] = outputs["fp_probability"].item()
            result["likely_fp"] = result["fp_probability"] > 0.7
        
        # Determine recommended action
        result["recommended_action"] = self._determine_action(result)
        
        # Generate reasoning
        result["reasoning"] = self._generate_reasoning(result, alert)
        
        return result
    
    def _determine_action(self, triage_result: Dict) -> str:
        """Determine recommended action based on triage results."""
        if triage_result.get("likely_fp", False):
            return "auto_close"
        
        priority = triage_result.get("priority", "P4")
        risk = triage_result.get("risk_score", 0.5)
        
        if priority == "P1" or risk > 0.8:
            return "escalate_immediately"
        elif priority == "P2" or risk > 0.6:
            return "needs_investigation"
        elif priority == "P3":
            return "aggregate_related"
        else:
            return "defer_analysis"
    
    def _generate_reasoning(self, result: Dict, alert: Dict) -> str:
        """Generate human-readable reasoning for triage decision."""
        reasons = []
        
        if "priority" in result:
            reasons.append(f"Priority {result['priority']} assigned")
        
        if "risk_score" in result:
            risk_level = "high" if result["risk_score"] > 0.7 else "medium" if result["risk_score"] > 0.4 else "low"
            reasons.append(f"Overall risk: {risk_level} ({result['risk_score']:.2f})")
            
            # Top risk factors
            if "risk_factors" in result:
                top_factors = sorted(
                    result["risk_factors"].items(),
                    key=lambda x: x[1],
                    reverse=True
                )[:3]
                factors_str = ", ".join([f"{k}: {v:.2f}" for k, v in top_factors])
                reasons.append(f"Key factors: {factors_str}")
        
        if result.get("likely_fp"):
            reasons.append(f"Likely false positive (confidence: {result['fp_probability']:.2f})")
        
        return " | ".join(reasons)


class TriageDataGenerator(SyntheticDataGenerator):
    """Generate synthetic triage training data."""
    
    ALERT_TEMPLATES = [
        {
            "title": "Failed Authentication Attempt",
            "severity": "medium",
            "base_risk": 0.4,
            "fp_likelihood": 0.3,
        },
        {
            "title": "Suspicious Process Execution",
            "severity": "high",
            "base_risk": 0.7,
            "fp_likelihood": 0.15,
        },
        {
            "title": "Unusual Network Traffic",
            "severity": "medium",
            "base_risk": 0.5,
            "fp_likelihood": 0.4,
        },
        {
            "title": "Privilege Escalation Attempt",
            "severity": "critical",
            "base_risk": 0.85,
            "fp_likelihood": 0.1,
        },
        {
            "title": "Data Exfiltration Detected",
            "severity": "critical",
            "base_risk": 0.9,
            "fp_likelihood": 0.05,
        },
        {
            "title": "Malware Detection",
            "severity": "high",
            "base_risk": 0.75,
            "fp_likelihood": 0.2,
        },
        {
            "title": "Port Scan Detected",
            "severity": "low",
            "base_risk": 0.3,
            "fp_likelihood": 0.6,
        },
        {
            "title": "Brute Force Attack",
            "severity": "high",
            "base_risk": 0.65,
            "fp_likelihood": 0.25,
        },
    ]
    
    ASSET_CONTEXTS = [
        {"type": "workstation", "criticality": 0.3, "exposure": 0.2},
        {"type": "server", "criticality": 0.6, "exposure": 0.5},
        {"type": "domain_controller", "criticality": 0.95, "exposure": 0.3},
        {"type": "database_server", "criticality": 0.9, "exposure": 0.4},
        {"type": "web_server", "criticality": 0.7, "exposure": 0.9},
        {"type": "vip_system", "criticality": 0.85, "exposure": 0.2},
    ]
    
    USER_CONTEXTS = [
        {"type": "standard_user", "privilege": 0.2, "risk_history": 0.1},
        {"type": "privileged_user", "privilege": 0.7, "risk_history": 0.2},
        {"type": "admin_user", "privilege": 0.95, "risk_history": 0.15},
        {"type": "service_account", "privilege": 0.6, "risk_history": 0.05},
        {"type": "vip_user", "privilege": 0.5, "risk_history": 0.1},
    ]
    
    def generate(self, num_samples: int) -> List[Dict[str, Any]]:
        """Generate triage training samples."""
        import random
        
        samples = []
        
        for _ in range(num_samples):
            # Select random alert template
            template = random.choice(self.ALERT_TEMPLATES)
            asset = random.choice(self.ASSET_CONTEXTS)
            user = random.choice(self.USER_CONTEXTS)
            
            # Generate alert
            alert = {
                "alert_id": f"ALT-{random.randint(10000, 99999)}",
                "title": template["title"],
                "severity": template["severity"],
                "source": random.choice(["EDR", "SIEM", "Firewall", "IDS", "WAF"]),
                "description": f"{template['title']} detected on {asset['type']}",
            }
            
            context = {
                "asset": asset,
                "user": user,
                "historical": random.randint(0, 10),
            }
            
            # Calculate risk score
            base_risk = template["base_risk"]
            asset_modifier = asset["criticality"] * 0.3
            user_modifier = user["privilege"] * 0.2
            exposure_modifier = asset["exposure"] * 0.1
            risk_score = min(1.0, base_risk + asset_modifier + user_modifier + exposure_modifier)
            
            # Add noise
            risk_score = max(0.0, min(1.0, risk_score + random.uniform(-0.1, 0.1)))
            
            # Determine if FP
            is_fp = random.random() < template["fp_likelihood"]
            
            # Determine priority
            if is_fp:
                priority = 3  # P4
            elif risk_score > 0.8:
                priority = 0  # P1
            elif risk_score > 0.6:
                priority = 1  # P2
            elif risk_score > 0.4:
                priority = 2  # P3
            else:
                priority = 3  # P4
            
            # Generate input/output
            input_text = self._format_input(alert, context)
            output_text = self._format_output(priority, risk_score, is_fp, alert, context)
            
            samples.append({
                "input": input_text,
                "output": output_text,
                "priority_label": priority,
                "risk_label": risk_score,
                "fp_label": 1 if is_fp else 0,
                "alert": alert,
                "context": context,
            })
        
        return samples
    
    def _format_input(self, alert: Dict, context: Dict) -> str:
        """Format alert and context as input."""
        parts = [
            f"<ALERT>alert_id={alert['alert_id']} title={alert['title']} severity={alert['severity']} source={alert['source']}</ALERT>",
            f"<CONTEXT><ASSET>type={context['asset']['type']} criticality={context['asset']['criticality']}</ASSET>",
            f"<USER>type={context['user']['type']} privilege={context['user']['privilege']}</USER>",
            f"historical_alerts={context['historical']}</CONTEXT>",
            "\nTriage this alert:",
        ]
        return " ".join(parts)
    
    def _format_output(self, priority: int, risk: float, is_fp: bool, alert: Dict, context: Dict) -> str:
        """Format triage output."""
        priority_map = ["P1", "P2", "P3", "P4"]
        action_map = {0: "escalate_immediately", 1: "needs_investigation", 2: "aggregate_related", 3: "defer_analysis"}
        
        if is_fp:
            action = "auto_close"
        else:
            action = action_map[priority]
        
        return f"<PRIORITY>{priority_map[priority]}</PRIORITY> <RISK>{risk:.2f}</RISK> fp_likely={is_fp} action={action}"


def create_triage_slm(
    vocab_size: int = 32000,
    pretrained_path: Optional[str] = None,
) -> Tuple[TriageSLM, TriageTokenizer]:
    """Factory function to create Triage SLM with tokenizer."""
    
    tokenizer_config = TokenizerConfig(vocab_size=vocab_size, agent_type="triage")
    tokenizer = TriageTokenizer(tokenizer_config)
    
    model_config = TriageSLMConfig(vocab_size=tokenizer.vocab_size)
    
    if pretrained_path:
        model = TriageSLM.from_pretrained(pretrained_path)
    else:
        model = TriageSLM(model_config)
    
    return model, tokenizer


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train Triage Agent SLM")
    parser.add_argument("--output_dir", default="./triage_slm_output")
    parser.add_argument("--num_samples", type=int, default=10000)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()
    
    print("Creating Triage SLM...")
    model, tokenizer = create_triage_slm()
    print(f"Model parameters: {model.get_num_params():,}")
    
    print("Generating training data...")
    generator = TriageDataGenerator()
    train_data = generator.generate(args.num_samples)
    eval_data = generator.generate(args.num_samples // 10)
    
    print("Creating datasets...")
    train_dataset = SecurityDataset(train_data, tokenizer)
    eval_dataset = SecurityDataset(eval_data, tokenizer)
    
    print("Starting training...")
    config = TrainingConfig(
        output_dir=args.output_dir,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        agent_type="triage",
    )
    
    trainer = BaseTrainer(
        model=model,
        tokenizer=tokenizer,
        config=config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )
    
    history = trainer.train()
    print(f"Training complete. Final loss: {history['train_loss'][-1]:.4f}")
