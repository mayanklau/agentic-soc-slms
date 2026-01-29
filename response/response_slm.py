"""
Response Agent SLM
==================
Specialized Small Language Model for incident response automation.

Capabilities:
- Playbook selection and execution
- Action recommendation and sequencing
- Rollback planning and execution
- Containment strategy generation
- Remediation planning
- Impact mitigation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional, Dict, Any, List, Tuple
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared.base_model import BaseSecuritySLM, SLMConfig
from shared.tokenizer_base import SecurityTokenizerBase, TokenizerConfig
from shared.training_base import BaseTrainer, TrainingConfig, SyntheticDataGenerator, SecurityDataset


@dataclass
class ResponseSLMConfig(SLMConfig):
    """Configuration for Response Agent SLM."""
    
    agent_type: str = "response"
    
    # Response-specific architecture
    use_classification_head: bool = True
    num_security_labels: int = 32
    
    # Playbook selection
    use_playbook_head: bool = True
    num_playbooks: int = 64
    
    # Action sequencing
    use_action_head: bool = True
    num_response_actions: int = 48
    max_action_sequence: int = 20
    
    # Risk assessment for actions
    use_risk_head: bool = True
    num_risk_factors: int = 8
    
    # Rollback planning
    use_rollback_head: bool = True
    max_rollback_steps: int = 10
    
    # Approval workflow
    use_approval_head: bool = True
    num_approval_levels: int = 4
    
    # Model size
    hidden_size: int = 640
    num_hidden_layers: int = 10
    num_attention_heads: int = 10
    intermediate_size: int = 2560
    max_position_embeddings: int = 2048


class ResponseTokenizer(SecurityTokenizerBase):
    """Tokenizer specialized for response actions."""
    
    RESPONSE_VOCAB = [
        # Response actions - Containment
        "isolate_host", "block_ip", "block_domain", "disable_user",
        "quarantine_file", "terminate_process", "block_port",
        "revoke_session", "reset_password", "disable_service",
        
        # Response actions - Eradication
        "remove_malware", "delete_file", "clean_registry",
        "remove_persistence", "patch_vulnerability", "update_signatures",
        "remove_scheduled_task", "clean_startup", "remove_backdoor",
        
        # Response actions - Recovery
        "restore_backup", "rebuild_system", "restore_config",
        "enable_service", "unblock_ip", "re_enable_user",
        "restore_permissions", "verify_integrity", "restart_service",
        
        # Playbook types
        "malware_response", "phishing_response", "ransomware_response",
        "data_breach_response", "insider_threat_response", "ddos_response",
        "apt_response", "account_compromise_response", "lateral_movement_response",
        
        # Execution status
        "action_pending", "action_approved", "action_executing",
        "action_completed", "action_failed", "action_rolled_back",
        "action_skipped", "action_manual",
        
        # Risk levels
        "risk_minimal", "risk_low", "risk_medium", "risk_high", "risk_critical",
        "impact_none", "impact_minor", "impact_moderate", "impact_major", "impact_severe",
        
        # Approval workflow
        "auto_approved", "analyst_approval", "manager_approval",
        "director_approval", "ciso_approval", "emergency_override",
        
        # Rollback indicators
        "reversible", "irreversible", "partial_rollback", "full_rollback",
        "rollback_available", "rollback_completed", "rollback_failed",
        
        # Timing
        "immediate", "scheduled", "delayed", "after_hours",
        "maintenance_window", "business_hours", "emergency",
        
        # Dependencies
        "depends_on", "blocks", "parallel", "sequential",
        "prerequisite", "post_action", "cleanup",
        
        # Target types
        "target_host", "target_user", "target_network", "target_application",
        "target_file", "target_process", "target_service", "target_account",
        
        # Integration points
        "edr_action", "firewall_action", "ad_action", "cloud_action",
        "email_action", "siem_action", "soar_action", "ticketing_action",
    ]
    
    def __init__(self, config: Optional[TokenizerConfig] = None):
        if config is None:
            config = TokenizerConfig(agent_type="response")
        super().__init__(config)
        
        self._add_tokens(self.RESPONSE_VOCAB)
        
        special = [
            "<INCIDENT>", "</INCIDENT>", "<ACTION>", "</ACTION>",
            "<PLAYBOOK>", "</PLAYBOOK>", "<ROLLBACK>", "</ROLLBACK>",
            "<APPROVAL>", "</APPROVAL>", "<SEQUENCE>", "</SEQUENCE>",
            "<RISK>", "</RISK>", "<TARGET>", "</TARGET>",
        ]
        self._add_tokens(special)
    
    def encode_incident_for_response(
        self,
        incident: Dict[str, Any],
        context: Optional[Dict] = None,
        constraints: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """Encode incident for response planning."""
        parts = ["<INCIDENT>"]
        
        for field in ["incident_id", "type", "severity", "status"]:
            if field in incident:
                parts.append(f"{field}={incident[field]}")
        
        # Affected assets
        if "affected_hosts" in incident:
            parts.append(f"hosts={','.join(incident['affected_hosts'][:5])}")
        if "affected_users" in incident:
            parts.append(f"users={','.join(incident['affected_users'][:5])}")
        
        parts.append("</INCIDENT>")
        
        # Add constraints
        if constraints:
            parts.append("<CONSTRAINTS>")
            if constraints.get("business_hours_only"):
                parts.append("timing=business_hours")
            if constraints.get("require_approval"):
                parts.append(f"approval_level={constraints['require_approval']}")
            if constraints.get("max_impact"):
                parts.append(f"max_impact={constraints['max_impact']}")
            parts.append("</CONSTRAINTS>")
        
        parts.append("\nGenerate response plan:")
        
        return self.encode(" ".join(parts), return_security_type_ids=True)


class PlaybookSelectionHead(nn.Module):
    """Select appropriate playbook for incident type."""
    
    def __init__(self, config: ResponseSLMConfig):
        super().__init__()
        self.classifier = nn.Linear(config.hidden_size, config.num_playbooks)
        self.confidence_scorer = nn.Linear(config.hidden_size, config.num_playbooks)
        self.applicability_scorer = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.GELU(),
            nn.Linear(config.hidden_size // 2, config.num_playbooks),
            nn.Sigmoid()
        )
    
    def forward(self, hidden_states: torch.Tensor) -> Dict[str, torch.Tensor]:
        cls_repr = hidden_states[:, 0]
        
        playbook_logits = self.classifier(cls_repr)
        confidence_scores = torch.sigmoid(self.confidence_scorer(cls_repr))
        applicability_scores = self.applicability_scorer(cls_repr)
        
        return {
            "playbook_logits": playbook_logits,
            "confidence_scores": confidence_scores,
            "applicability_scores": applicability_scores,
        }


class ActionSequencingHead(nn.Module):
    """Generate and sequence response actions."""
    
    def __init__(self, config: ResponseSLMConfig):
        super().__init__()
        self.action_classifier = nn.Linear(config.hidden_size, config.num_response_actions)
        
        # Sequence modeling with transformer decoder
        self.sequence_decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                d_model=config.hidden_size,
                nhead=8,
                dim_feedforward=config.intermediate_size,
                dropout=config.hidden_dropout_prob,
                batch_first=True
            ),
            num_layers=2
        )
        
        # Action embeddings for sequence generation
        self.action_embeddings = nn.Embedding(config.num_response_actions, config.hidden_size)
        self.sequence_output = nn.Linear(config.hidden_size, config.num_response_actions)
        
        # Dependency modeling
        self.dependency_matrix = nn.Parameter(
            torch.zeros(config.num_response_actions, config.num_response_actions)
        )
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        action_sequence: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        # Action classification (which actions are needed)
        action_logits = self.action_classifier(hidden_states[:, 0])
        
        outputs = {"action_logits": action_logits}
        
        # If sequence provided, decode step by step
        if action_sequence is not None:
            action_emb = self.action_embeddings(action_sequence)
            decoded = self.sequence_decoder(action_emb, hidden_states)
            sequence_logits = self.sequence_output(decoded)
            outputs["sequence_logits"] = sequence_logits
        
        # Dependency scores
        outputs["dependency_matrix"] = torch.sigmoid(self.dependency_matrix)
        
        return outputs


class ActionRiskHead(nn.Module):
    """Assess risk of response actions."""
    
    def __init__(self, config: ResponseSLMConfig):
        super().__init__()
        self.risk_factors = nn.ModuleList([
            nn.Linear(config.hidden_size, 1) for _ in range(config.num_risk_factors)
        ])
        self.risk_aggregator = nn.Linear(config.num_risk_factors, 1)
        self.impact_classifier = nn.Linear(config.hidden_size, 5)  # 5 impact levels
        self.reversibility_classifier = nn.Linear(config.hidden_size, 3)  # reversible, partial, irreversible
    
    def forward(self, hidden_states: torch.Tensor) -> Dict[str, torch.Tensor]:
        cls_repr = hidden_states[:, 0]
        
        # Individual risk factors
        factor_scores = torch.cat([
            torch.sigmoid(factor(cls_repr)) for factor in self.risk_factors
        ], dim=-1)
        
        # Aggregate risk
        aggregate_risk = torch.sigmoid(self.risk_aggregator(factor_scores))
        
        # Impact and reversibility
        impact_logits = self.impact_classifier(cls_repr)
        reversibility_logits = self.reversibility_classifier(cls_repr)
        
        return {
            "risk_factors": factor_scores,
            "aggregate_risk": aggregate_risk,
            "impact_logits": impact_logits,
            "reversibility_logits": reversibility_logits,
        }


class RollbackPlanningHead(nn.Module):
    """Plan rollback procedures for actions."""
    
    def __init__(self, config: ResponseSLMConfig):
        super().__init__()
        self.rollback_needed = nn.Linear(config.hidden_size, 2)  # yes/no
        self.rollback_sequence = nn.Linear(config.hidden_size, config.num_response_actions)
        self.rollback_priority = nn.Linear(config.hidden_size, config.max_rollback_steps)
        
        # Checkpoint modeling
        self.checkpoint_scorer = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.GELU(),
            nn.Linear(config.hidden_size // 2, config.max_rollback_steps),
            nn.Sigmoid()
        )
    
    def forward(self, hidden_states: torch.Tensor) -> Dict[str, torch.Tensor]:
        cls_repr = hidden_states[:, 0]
        
        rollback_needed_logits = self.rollback_needed(cls_repr)
        rollback_sequence_logits = self.rollback_sequence(cls_repr)
        rollback_priority = torch.sigmoid(self.rollback_priority(cls_repr))
        checkpoint_scores = self.checkpoint_scorer(cls_repr)
        
        return {
            "rollback_needed_logits": rollback_needed_logits,
            "rollback_sequence_logits": rollback_sequence_logits,
            "rollback_priority": rollback_priority,
            "checkpoint_scores": checkpoint_scores,
        }


class ApprovalWorkflowHead(nn.Module):
    """Determine approval requirements for actions."""
    
    def __init__(self, config: ResponseSLMConfig):
        super().__init__()
        self.approval_level = nn.Linear(config.hidden_size, config.num_approval_levels)
        self.auto_approve_score = nn.Linear(config.hidden_size, 1)
        self.urgency_score = nn.Linear(config.hidden_size, 1)
        self.justification_encoder = nn.Linear(config.hidden_size, config.hidden_size // 2)
    
    def forward(self, hidden_states: torch.Tensor) -> Dict[str, torch.Tensor]:
        cls_repr = hidden_states[:, 0]
        
        approval_level_logits = self.approval_level(cls_repr)
        auto_approve_score = torch.sigmoid(self.auto_approve_score(cls_repr))
        urgency_score = torch.sigmoid(self.urgency_score(cls_repr))
        justification_repr = self.justification_encoder(cls_repr)
        
        return {
            "approval_level_logits": approval_level_logits,
            "auto_approve_score": auto_approve_score,
            "urgency_score": urgency_score,
            "justification_repr": justification_repr,
        }


class ResponseSLM(BaseSecuritySLM):
    """
    Response Agent Small Language Model.
    
    Specialized for:
    - Playbook selection and execution
    - Action recommendation and sequencing
    - Risk assessment for response actions
    - Rollback planning
    - Approval workflow determination
    """
    
    def __init__(self, config: ResponseSLMConfig):
        super().__init__(config)
        self.config = config
        
        # Response-specific heads
        if config.use_playbook_head:
            self.playbook_head = PlaybookSelectionHead(config)
        
        if config.use_action_head:
            self.action_head = ActionSequencingHead(config)
        
        if config.use_risk_head:
            self.risk_head = ActionRiskHead(config)
        
        if config.use_rollback_head:
            self.rollback_head = RollbackPlanningHead(config)
        
        if config.use_approval_head:
            self.approval_head = ApprovalWorkflowHead(config)
        
        self.apply(self._init_weights)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        security_type_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        playbook_labels: Optional[torch.Tensor] = None,
        action_labels: Optional[torch.Tensor] = None,
        risk_labels: Optional[torch.Tensor] = None,
        approval_labels: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Dict[str, Any]:
        # Base forward pass
        outputs = super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            security_type_ids=security_type_ids,
            labels=labels,
            **kwargs
        )
        
        hidden_states = outputs["last_hidden_state"]
        
        # Playbook selection
        if self.config.use_playbook_head:
            playbook_outputs = self.playbook_head(hidden_states)
            outputs.update({f"playbook_{k}": v for k, v in playbook_outputs.items()})
            
            if playbook_labels is not None:
                playbook_loss = F.cross_entropy(playbook_outputs["playbook_logits"], playbook_labels)
                outputs["playbook_loss"] = playbook_loss
                outputs["loss"] = outputs.get("loss", torch.tensor(0.0)) + 0.3 * playbook_loss
        
        # Action sequencing
        if self.config.use_action_head:
            action_outputs = self.action_head(hidden_states)
            outputs.update({f"action_{k}": v for k, v in action_outputs.items()})
            
            if action_labels is not None:
                action_loss = F.binary_cross_entropy_with_logits(
                    action_outputs["action_logits"], action_labels.float()
                )
                outputs["action_loss"] = action_loss
                outputs["loss"] = outputs.get("loss", torch.tensor(0.0)) + 0.25 * action_loss
        
        # Risk assessment
        if self.config.use_risk_head:
            risk_outputs = self.risk_head(hidden_states)
            outputs.update({f"risk_{k}": v for k, v in risk_outputs.items()})
            
            if risk_labels is not None:
                risk_loss = F.mse_loss(risk_outputs["aggregate_risk"].squeeze(), risk_labels.float())
                outputs["risk_loss"] = risk_loss
                outputs["loss"] = outputs.get("loss", torch.tensor(0.0)) + 0.2 * risk_loss
        
        # Rollback planning
        if self.config.use_rollback_head:
            rollback_outputs = self.rollback_head(hidden_states)
            outputs.update({f"rollback_{k}": v for k, v in rollback_outputs.items()})
        
        # Approval workflow
        if self.config.use_approval_head:
            approval_outputs = self.approval_head(hidden_states)
            outputs.update({f"approval_{k}": v for k, v in approval_outputs.items()})
            
            if approval_labels is not None:
                approval_loss = F.cross_entropy(approval_outputs["approval_level_logits"], approval_labels)
                outputs["approval_loss"] = approval_loss
                outputs["loss"] = outputs.get("loss", torch.tensor(0.0)) + 0.15 * approval_loss
        
        return outputs
    
    def plan_response(
        self,
        incident: Dict[str, Any],
        tokenizer: ResponseTokenizer,
        constraints: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """
        Generate response plan for an incident.
        
        Returns:
        - playbook: Selected playbook with confidence
        - actions: Ordered list of response actions
        - risk_assessment: Risk factors and aggregate risk
        - rollback_plan: Steps to rollback if needed
        - approval: Required approval level
        """
        self.eval()
        
        encoded = tokenizer.encode_incident_for_response(incident, constraints=constraints)
        input_ids = torch.tensor([encoded["input_ids"]], device=next(self.parameters()).device)
        attention_mask = torch.tensor([encoded["attention_mask"]], device=input_ids.device)
        
        with torch.no_grad():
            outputs = self.forward(input_ids=input_ids, attention_mask=attention_mask)
        
        result = {"incident_id": incident.get("incident_id", "unknown")}
        
        # Playbook selection
        if "playbook_playbook_logits" in outputs:
            playbook_idx = outputs["playbook_playbook_logits"].argmax(dim=-1).item()
            playbook_conf = F.softmax(outputs["playbook_playbook_logits"], dim=-1).max().item()
            playbook_names = [
                "malware_containment", "phishing_response", "ransomware_response",
                "data_breach_response", "insider_threat_response", "ddos_mitigation",
                "apt_response", "account_compromise", "lateral_movement_response",
                "privilege_escalation_response", "exfiltration_response",
                "credential_theft_response", "web_attack_response", "email_compromise",
                "cloud_incident_response", "container_incident_response",
            ]
            result["playbook"] = {
                "name": playbook_names[playbook_idx % len(playbook_names)],
                "confidence": playbook_conf,
                "applicability": outputs["playbook_applicability_scores"][0, playbook_idx].item()
            }
        
        # Actions
        if "action_action_logits" in outputs:
            action_probs = torch.sigmoid(outputs["action_action_logits"])
            selected_actions = (action_probs > 0.3).squeeze().nonzero().flatten().tolist()
            action_names = [
                "isolate_host", "block_ip", "block_domain", "disable_user",
                "quarantine_file", "terminate_process", "block_port",
                "revoke_session", "reset_password", "disable_service",
                "remove_malware", "delete_file", "clean_registry",
                "remove_persistence", "patch_vulnerability", "update_signatures",
                "restore_backup", "rebuild_system", "restore_config",
                "enable_monitoring", "collect_evidence", "notify_stakeholders",
                "update_firewall", "scan_network", "check_backups",
                "verify_integrity", "document_incident", "conduct_review",
            ]
            result["actions"] = [
                {
                    "action": action_names[a] if a < len(action_names) else f"action_{a}",
                    "confidence": action_probs[0, a].item(),
                    "order": i
                }
                for i, a in enumerate(selected_actions[:10])
            ]
        
        # Risk assessment
        if "risk_aggregate_risk" in outputs:
            risk_factor_names = [
                "business_disruption", "data_loss", "service_availability",
                "regulatory_impact", "reputation_damage", "financial_impact",
                "recovery_complexity", "scope_expansion"
            ]
            result["risk_assessment"] = {
                "aggregate_risk": outputs["risk_aggregate_risk"].item(),
                "factors": {
                    name: outputs["risk_risk_factors"][0, i].item()
                    for i, name in enumerate(risk_factor_names)
                },
                "impact_level": ["none", "minor", "moderate", "major", "severe"][
                    outputs["risk_impact_logits"].argmax(dim=-1).item()
                ],
                "reversibility": ["reversible", "partial", "irreversible"][
                    outputs["risk_reversibility_logits"].argmax(dim=-1).item()
                ]
            }
        
        # Rollback plan
        if "rollback_rollback_needed_logits" in outputs:
            needs_rollback = outputs["rollback_rollback_needed_logits"].argmax(dim=-1).item() == 1
            result["rollback_plan"] = {
                "needed": needs_rollback,
                "priority_scores": outputs["rollback_rollback_priority"][0].tolist()[:5],
                "checkpoints": [
                    i for i, score in enumerate(outputs["rollback_checkpoint_scores"][0].tolist())
                    if score > 0.5
                ]
            }
        
        # Approval
        if "approval_approval_level_logits" in outputs:
            approval_idx = outputs["approval_approval_level_logits"].argmax(dim=-1).item()
            approval_levels = ["auto_approved", "analyst", "manager", "director"]
            result["approval"] = {
                "level": approval_levels[approval_idx],
                "auto_approve_score": outputs["approval_auto_approve_score"].item(),
                "urgency": outputs["approval_urgency_score"].item()
            }
        
        return result


class ResponseDataGenerator(SyntheticDataGenerator):
    """Generate synthetic response training data."""
    
    INCIDENT_TYPES = [
        {"type": "malware", "severity": "critical", "playbook": 0},
        {"type": "phishing", "severity": "high", "playbook": 1},
        {"type": "ransomware", "severity": "critical", "playbook": 2},
        {"type": "data_breach", "severity": "critical", "playbook": 3},
        {"type": "insider_threat", "severity": "high", "playbook": 4},
        {"type": "ddos", "severity": "high", "playbook": 5},
        {"type": "apt", "severity": "critical", "playbook": 6},
        {"type": "account_compromise", "severity": "high", "playbook": 7},
    ]
    
    def generate(self, num_samples: int) -> List[Dict[str, Any]]:
        """Generate response training samples."""
        import random
        
        samples = []
        
        for _ in range(num_samples):
            incident_type = random.choice(self.INCIDENT_TYPES)
            
            # Generate incident
            incident = {
                "incident_id": f"INC-{random.randint(10000, 99999)}",
                "type": incident_type["type"],
                "severity": incident_type["severity"],
                "status": "active",
                "affected_hosts": [f"host-{random.randint(1, 100):03d}" for _ in range(random.randint(1, 5))],
                "affected_users": [f"user{random.randint(1, 50):03d}" for _ in range(random.randint(1, 3))],
            }
            
            # Action labels
            num_actions = 48
            action_labels = [0] * num_actions
            num_selected = random.randint(3, 8)
            for _ in range(num_selected):
                action_labels[random.randint(0, num_actions - 1)] = 1
            
            # Risk score
            risk_score = random.uniform(0.3, 0.9) if incident_type["severity"] == "critical" else random.uniform(0.1, 0.6)
            
            # Approval level
            if risk_score > 0.7:
                approval_level = 3  # director
            elif risk_score > 0.5:
                approval_level = 2  # manager
            elif risk_score > 0.3:
                approval_level = 1  # analyst
            else:
                approval_level = 0  # auto
            
            # Generate text
            input_text = self._format_input(incident)
            output_text = self._format_output(incident_type, action_labels, risk_score, approval_level)
            
            samples.append({
                "input": input_text,
                "output": output_text,
                "playbook_label": incident_type["playbook"],
                "action_labels": action_labels,
                "risk_label": risk_score,
                "approval_label": approval_level,
                "incident": incident,
            })
        
        return samples
    
    def _format_input(self, incident: Dict) -> str:
        """Format incident input."""
        return (
            f"<INCIDENT>incident_id={incident['incident_id']} type={incident['type']} "
            f"severity={incident['severity']} hosts={','.join(incident['affected_hosts'][:3])} "
            f"users={','.join(incident['affected_users'][:2])}</INCIDENT>\nGenerate response plan:"
        )
    
    def _format_output(self, incident_type: Dict, actions: List, risk: float, approval: int) -> str:
        """Format response output."""
        approval_names = ["auto_approved", "analyst", "manager", "director"]
        return (
            f"<PLAYBOOK>id={incident_type['playbook']} type={incident_type['type']}_response</PLAYBOOK> "
            f"<RISK>score={risk:.2f}</RISK> <APPROVAL>level={approval_names[approval]}</APPROVAL>"
        )


def create_response_slm(
    vocab_size: int = 32000,
    pretrained_path: Optional[str] = None,
) -> Tuple[ResponseSLM, ResponseTokenizer]:
    """Factory function to create Response SLM with tokenizer."""
    
    tokenizer_config = TokenizerConfig(vocab_size=vocab_size, agent_type="response")
    tokenizer = ResponseTokenizer(tokenizer_config)
    
    model_config = ResponseSLMConfig(vocab_size=tokenizer.vocab_size)
    
    if pretrained_path:
        model = ResponseSLM.from_pretrained(pretrained_path)
    else:
        model = ResponseSLM(model_config)
    
    return model, tokenizer


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train Response Agent SLM")
    parser.add_argument("--output_dir", default="./response_slm_output")
    parser.add_argument("--num_samples", type=int, default=10000)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()
    
    print("Creating Response SLM...")
    model, tokenizer = create_response_slm()
    print(f"Model parameters: {model.get_num_params():,}")
    
    print("Generating training data...")
    generator = ResponseDataGenerator()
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
        agent_type="response",
    )
    
    trainer = BaseTrainer(
        model=model, tokenizer=tokenizer, config=config,
        train_dataset=train_dataset, eval_dataset=eval_dataset,
    )
    
    history = trainer.train()
    print(f"Training complete. Final loss: {history['train_loss'][-1]:.4f}")
