"""
Investigation Agent SLM
=======================
Specialized Small Language Model for security investigation workflows.

Capabilities:
- Query generation (KQL, SPL, SQL)
- Timeline construction from events
- Evidence correlation and linking
- Hypothesis generation and testing
- Investigation path recommendation
- Root cause analysis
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
class InvestigationSLMConfig(SLMConfig):
    """Configuration for Investigation Agent SLM."""
    
    agent_type: str = "investigation"
    
    # Investigation-specific architecture
    use_classification_head: bool = True
    num_security_labels: int = 32
    
    # Query generation
    use_query_head: bool = True
    num_query_types: int = 8  # KQL, SPL, SQL, Sigma, Lucene, etc.
    max_query_length: int = 512
    
    # Timeline modeling
    use_timeline_head: bool = True
    max_timeline_events: int = 100
    temporal_embedding_dim: int = 64
    
    # Evidence correlation
    use_correlation_head: bool = True
    num_evidence_types: int = 24
    correlation_hidden_dim: int = 256
    
    # Hypothesis scoring
    use_hypothesis_head: bool = True
    num_hypothesis_types: int = 16
    
    # Investigation path recommendation
    use_path_head: bool = True
    num_investigation_actions: int = 32
    
    # Model size (larger for complex reasoning)
    hidden_size: int = 768
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    intermediate_size: int = 3072
    max_position_embeddings: int = 4096


class InvestigationTokenizer(SecurityTokenizerBase):
    """Tokenizer specialized for investigation tasks."""
    
    INVESTIGATION_VOCAB = [
        # Query languages
        "kql_query", "spl_query", "sql_query", "sigma_query", "lucene_query",
        "eql_query", "yara_query", "regex_pattern",
        
        # Query operators
        "where", "search", "filter", "join", "union", "project", "extend",
        "summarize", "count", "distinct", "sort", "top", "limit", "between",
        "contains", "startswith", "endswith", "matches", "in", "not_in",
        
        # Investigation phases
        "initial_triage", "scope_assessment", "evidence_collection",
        "timeline_analysis", "hypothesis_testing", "root_cause_analysis",
        "impact_assessment", "remediation_planning", "documentation",
        
        # Evidence types
        "log_evidence", "file_evidence", "memory_evidence", "network_evidence",
        "registry_evidence", "process_evidence", "authentication_evidence",
        "email_evidence", "artifact_evidence", "forensic_image",
        
        # Timeline markers
        "first_seen", "last_seen", "event_time", "timestamp", "duration",
        "time_delta", "sequence_number", "temporal_order", "concurrent",
        
        # Correlation indicators
        "correlated_event", "related_artifact", "linked_entity",
        "same_session", "same_user", "same_host", "same_process",
        "parent_child", "network_flow", "lateral_movement",
        
        # Investigation actions
        "expand_scope", "collect_logs", "analyze_memory", "image_disk",
        "interview_user", "check_backups", "review_changes", "trace_origin",
        "identify_impact", "document_finding", "escalate_incident",
        
        # Hypothesis types
        "malware_execution", "data_exfiltration", "privilege_escalation",
        "persistence_mechanism", "lateral_movement_hypothesis",
        "initial_access_vector", "command_and_control", "insider_threat",
        
        # Data sources
        "windows_security", "windows_system", "windows_application",
        "sysmon", "powershell", "firewall_logs", "proxy_logs", "dns_logs",
        "endpoint_telemetry", "cloud_audit", "email_gateway", "dlp_logs",
        
        # Findings
        "confirmed_finding", "suspected_finding", "benign_activity",
        "inconclusive", "needs_more_data", "false_positive_finding",
        
        # Severity and confidence
        "investigation_priority", "confidence_level", "evidence_strength",
        "finding_severity", "impact_scope",
    ]
    
    def __init__(self, config: Optional[TokenizerConfig] = None):
        if config is None:
            config = TokenizerConfig(agent_type="investigation")
        super().__init__(config)
        
        self._add_tokens(self.INVESTIGATION_VOCAB)
        
        special = [
            "<QUERY>", "</QUERY>", "<TIMELINE>", "</TIMELINE>",
            "<EVIDENCE>", "</EVIDENCE>", "<HYPOTHESIS>", "</HYPOTHESIS>",
            "<FINDING>", "</FINDING>", "<ACTION>", "</ACTION>",
            "<CORRELATION>", "</CORRELATION>", "<EVENT>", "</EVENT>",
        ]
        self._add_tokens(special)
    
    def encode_investigation_context(
        self,
        alert: Dict[str, Any],
        events: List[Dict] = None,
        artifacts: List[Dict] = None,
    ) -> Dict[str, Any]:
        """Encode investigation context for query generation."""
        parts = ["<EVIDENCE>"]
        
        # Alert info
        for field in ["alert_id", "title", "severity", "host", "user"]:
            if field in alert:
                parts.append(f"{field}={alert[field]}")
        
        # Related events
        if events:
            parts.append("<TIMELINE>")
            for event in events[:10]:  # Limit events
                parts.append(f"<EVENT>{event.get('time', 'unknown')} {event.get('type', 'event')} {event.get('description', '')}</EVENT>")
            parts.append("</TIMELINE>")
        
        # Artifacts
        if artifacts:
            for artifact in artifacts[:5]:
                parts.append(f"artifact={artifact.get('type', 'unknown')}:{artifact.get('value', '')}")
        
        parts.append("</EVIDENCE>")
        parts.append("\nGenerate investigation query and next steps:")
        
        return self.encode(" ".join(parts), return_security_type_ids=True)


class QueryGenerationHead(nn.Module):
    """Generate investigation queries in multiple languages."""
    
    def __init__(self, config: InvestigationSLMConfig):
        super().__init__()
        self.query_type_classifier = nn.Linear(config.hidden_size, config.num_query_types)
        self.query_decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                d_model=config.hidden_size,
                nhead=8,
                dim_feedforward=config.intermediate_size,
                dropout=config.hidden_dropout_prob,
                batch_first=True
            ),
            num_layers=2
        )
        self.query_projection = nn.Linear(config.hidden_size, config.vocab_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        query_targets: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        # Query type classification
        query_type_logits = self.query_type_classifier(hidden_states[:, 0])
        
        outputs = {"query_type_logits": query_type_logits}
        
        # If training with targets, decode query
        if query_targets is not None:
            decoded = self.query_decoder(query_targets, hidden_states)
            query_logits = self.query_projection(decoded)
            outputs["query_logits"] = query_logits
        
        return outputs


class TimelineModelingHead(nn.Module):
    """Model temporal relationships between events."""
    
    def __init__(self, config: InvestigationSLMConfig):
        super().__init__()
        self.temporal_embedding = nn.Linear(1, config.temporal_embedding_dim)
        self.event_encoder = nn.Linear(
            config.hidden_size + config.temporal_embedding_dim,
            config.hidden_size
        )
        self.sequence_attention = nn.MultiheadAttention(
            config.hidden_size, num_heads=4, batch_first=True
        )
        self.order_classifier = nn.Linear(config.hidden_size * 2, 3)  # before, after, concurrent
        self.importance_scorer = nn.Linear(config.hidden_size, 1)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        timestamps: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        batch_size, seq_len, hidden_dim = hidden_states.shape
        
        # Add temporal embeddings if timestamps provided
        if timestamps is not None:
            temporal_emb = self.temporal_embedding(timestamps.unsqueeze(-1))
            combined = torch.cat([hidden_states, temporal_emb], dim=-1)
            event_repr = self.event_encoder(combined)
        else:
            event_repr = hidden_states
        
        # Self-attention over timeline
        attended, attn_weights = self.sequence_attention(event_repr, event_repr, event_repr)
        attended = self.dropout(attended)
        
        # Event importance scores
        importance_scores = torch.sigmoid(self.importance_scorer(attended))
        
        return {
            "timeline_representation": attended,
            "attention_weights": attn_weights,
            "importance_scores": importance_scores.squeeze(-1),
        }


class EvidenceCorrelationHead(nn.Module):
    """Correlate evidence across multiple sources."""
    
    def __init__(self, config: InvestigationSLMConfig):
        super().__init__()
        self.evidence_type_classifier = nn.Linear(config.hidden_size, config.num_evidence_types)
        self.correlation_encoder = nn.Sequential(
            nn.Linear(config.hidden_size * 2, config.correlation_hidden_dim),
            nn.GELU(),
            nn.Dropout(config.hidden_dropout_prob),
            nn.Linear(config.correlation_hidden_dim, config.correlation_hidden_dim),
        )
        self.correlation_scorer = nn.Linear(config.correlation_hidden_dim, 1)
        self.link_classifier = nn.Linear(config.correlation_hidden_dim, 8)  # Link types
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        evidence_pairs: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        # Evidence type classification
        evidence_type_logits = self.evidence_type_classifier(hidden_states[:, 0])
        
        outputs = {"evidence_type_logits": evidence_type_logits}
        
        # If pairs provided, compute correlations
        if evidence_pairs is not None:
            # evidence_pairs: (batch, num_pairs, 2, hidden_size)
            pair_concat = evidence_pairs.view(evidence_pairs.size(0), -1, evidence_pairs.size(-1) * 2)
            correlation_repr = self.correlation_encoder(pair_concat)
            
            outputs["correlation_scores"] = torch.sigmoid(self.correlation_scorer(correlation_repr))
            outputs["link_type_logits"] = self.link_classifier(correlation_repr)
        
        return outputs


class HypothesisHead(nn.Module):
    """Score and rank investigation hypotheses."""
    
    def __init__(self, config: InvestigationSLMConfig):
        super().__init__()
        self.hypothesis_classifier = nn.Linear(config.hidden_size, config.num_hypothesis_types)
        self.confidence_scorer = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.GELU(),
            nn.Linear(config.hidden_size // 2, 1),
            nn.Sigmoid()
        )
        self.evidence_support = nn.Linear(config.hidden_size, config.num_evidence_types)
    
    def forward(self, hidden_states: torch.Tensor) -> Dict[str, torch.Tensor]:
        cls_repr = hidden_states[:, 0]
        
        hypothesis_logits = self.hypothesis_classifier(cls_repr)
        confidence = self.confidence_scorer(cls_repr)
        evidence_support_logits = self.evidence_support(cls_repr)
        
        return {
            "hypothesis_logits": hypothesis_logits,
            "hypothesis_confidence": confidence,
            "evidence_support_logits": evidence_support_logits,
        }


class InvestigationPathHead(nn.Module):
    """Recommend next investigation actions."""
    
    def __init__(self, config: InvestigationSLMConfig):
        super().__init__()
        self.action_classifier = nn.Linear(config.hidden_size, config.num_investigation_actions)
        self.priority_scorer = nn.Linear(config.hidden_size, config.num_investigation_actions)
        self.dependency_matrix = nn.Parameter(
            torch.randn(config.num_investigation_actions, config.num_investigation_actions) * 0.1
        )
    
    def forward(self, hidden_states: torch.Tensor) -> Dict[str, torch.Tensor]:
        cls_repr = hidden_states[:, 0]
        
        action_logits = self.action_classifier(cls_repr)
        priority_scores = torch.sigmoid(self.priority_scorer(cls_repr))
        
        # Compute action dependencies
        action_probs = F.softmax(action_logits, dim=-1)
        dependency_weights = torch.matmul(action_probs, torch.sigmoid(self.dependency_matrix))
        
        return {
            "action_logits": action_logits,
            "priority_scores": priority_scores,
            "dependency_weights": dependency_weights,
        }


class InvestigationSLM(BaseSecuritySLM):
    """
    Investigation Agent Small Language Model.
    
    Specialized for:
    - Query generation in multiple languages
    - Timeline construction and analysis
    - Evidence correlation
    - Hypothesis generation and scoring
    - Investigation path recommendation
    """
    
    def __init__(self, config: InvestigationSLMConfig):
        super().__init__(config)
        self.config = config
        
        # Investigation-specific heads
        if config.use_query_head:
            self.query_head = QueryGenerationHead(config)
        
        if config.use_timeline_head:
            self.timeline_head = TimelineModelingHead(config)
        
        if config.use_correlation_head:
            self.correlation_head = EvidenceCorrelationHead(config)
        
        if config.use_hypothesis_head:
            self.hypothesis_head = HypothesisHead(config)
        
        if config.use_path_head:
            self.path_head = InvestigationPathHead(config)
        
        self.apply(self._init_weights)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        security_type_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        query_type_labels: Optional[torch.Tensor] = None,
        hypothesis_labels: Optional[torch.Tensor] = None,
        action_labels: Optional[torch.Tensor] = None,
        timestamps: Optional[torch.Tensor] = None,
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
        
        # Query generation
        if self.config.use_query_head:
            query_outputs = self.query_head(hidden_states)
            outputs.update({f"query_{k}": v for k, v in query_outputs.items()})
            
            if query_type_labels is not None:
                query_loss = F.cross_entropy(query_outputs["query_type_logits"], query_type_labels)
                outputs["query_loss"] = query_loss
                outputs["loss"] = outputs.get("loss", torch.tensor(0.0)) + 0.25 * query_loss
        
        # Timeline modeling
        if self.config.use_timeline_head:
            timeline_outputs = self.timeline_head(hidden_states, timestamps)
            outputs.update({f"timeline_{k}": v for k, v in timeline_outputs.items()})
        
        # Evidence correlation
        if self.config.use_correlation_head:
            correlation_outputs = self.correlation_head(hidden_states)
            outputs.update({f"correlation_{k}": v for k, v in correlation_outputs.items()})
        
        # Hypothesis scoring
        if self.config.use_hypothesis_head:
            hypothesis_outputs = self.hypothesis_head(hidden_states)
            outputs.update({f"hypothesis_{k}": v for k, v in hypothesis_outputs.items()})
            
            if hypothesis_labels is not None:
                hyp_loss = F.binary_cross_entropy_with_logits(
                    hypothesis_outputs["hypothesis_logits"], hypothesis_labels.float()
                )
                outputs["hypothesis_loss"] = hyp_loss
                outputs["loss"] = outputs.get("loss", torch.tensor(0.0)) + 0.3 * hyp_loss
        
        # Investigation path
        if self.config.use_path_head:
            path_outputs = self.path_head(hidden_states)
            outputs.update({f"path_{k}": v for k, v in path_outputs.items()})
            
            if action_labels is not None:
                action_loss = F.cross_entropy(path_outputs["action_logits"], action_labels)
                outputs["action_loss"] = action_loss
                outputs["loss"] = outputs.get("loss", torch.tensor(0.0)) + 0.2 * action_loss
        
        return outputs
    
    def investigate(
        self,
        alert: Dict[str, Any],
        events: List[Dict] = None,
        artifacts: List[Dict] = None,
        tokenizer: InvestigationTokenizer = None,
    ) -> Dict[str, Any]:
        """
        Run investigation analysis on an alert.
        
        Returns:
        - recommended_queries: List of generated queries
        - timeline: Structured timeline of events
        - hypotheses: Ranked hypotheses with confidence
        - next_actions: Recommended investigation steps
        - correlations: Identified evidence correlations
        """
        self.eval()
        
        encoded = tokenizer.encode_investigation_context(alert, events, artifacts)
        input_ids = torch.tensor([encoded["input_ids"]], device=next(self.parameters()).device)
        attention_mask = torch.tensor([encoded["attention_mask"]], device=input_ids.device)
        
        with torch.no_grad():
            outputs = self.forward(input_ids=input_ids, attention_mask=attention_mask)
        
        result = {"alert_id": alert.get("alert_id", "unknown")}
        
        # Query recommendations
        if "query_query_type_logits" in outputs:
            query_type_idx = outputs["query_query_type_logits"].argmax(dim=-1).item()
            query_types = ["KQL", "SPL", "SQL", "Sigma", "Lucene", "EQL", "YARA", "Regex"]
            result["recommended_query_type"] = query_types[query_type_idx]
            result["query_template"] = self._generate_query_template(query_type_idx, alert)
        
        # Timeline analysis
        if "timeline_importance_scores" in outputs:
            result["event_importance"] = outputs["timeline_importance_scores"][0].tolist()
        
        # Hypotheses
        if "hypothesis_hypothesis_logits" in outputs:
            hyp_probs = torch.sigmoid(outputs["hypothesis_hypothesis_logits"])
            top_hypotheses = (hyp_probs > 0.3).squeeze().nonzero().flatten().tolist()
            hyp_names = [
                "malware_execution", "data_exfiltration", "privilege_escalation",
                "persistence", "lateral_movement", "initial_access", "c2_activity",
                "insider_threat", "credential_theft", "reconnaissance",
                "impact_destruction", "collection", "defense_evasion", "discovery",
                "resource_hijacking", "account_manipulation"
            ]
            result["hypotheses"] = [
                {
                    "type": hyp_names[h] if h < len(hyp_names) else f"hypothesis_{h}",
                    "confidence": hyp_probs[0, h].item()
                }
                for h in top_hypotheses[:5]
            ]
            result["hypothesis_confidence"] = outputs.get("hypothesis_hypothesis_confidence", torch.tensor([0.5])).item()
        
        # Next actions
        if "path_action_logits" in outputs:
            action_probs = F.softmax(outputs["path_action_logits"], dim=-1)
            top_actions = action_probs.topk(5, dim=-1)
            action_names = [
                "expand_scope", "collect_logs", "analyze_memory", "image_disk",
                "interview_user", "check_backups", "review_changes", "trace_origin",
                "identify_impact", "document_finding", "escalate_incident",
                "correlate_events", "enrich_iocs", "check_threat_intel",
                "review_permissions", "analyze_network", "check_persistence",
                "review_authentication", "analyze_processes", "check_files",
                "review_registry", "analyze_scheduled_tasks", "check_services",
                "review_firewall", "analyze_dns", "check_email",
                "review_cloud_logs", "analyze_containers", "check_certificates",
                "review_baselines", "create_timeline", "generate_report"
            ]
            result["recommended_actions"] = [
                {
                    "action": action_names[idx] if idx < len(action_names) else f"action_{idx}",
                    "priority": outputs["path_priority_scores"][0, idx].item(),
                    "confidence": top_actions.values[0, i].item()
                }
                for i, idx in enumerate(top_actions.indices[0].tolist())
            ]
        
        return result
    
    def _generate_query_template(self, query_type: int, alert: Dict) -> str:
        """Generate a query template based on type and alert context."""
        host = alert.get("host", "TARGET_HOST")
        user = alert.get("user", "TARGET_USER")
        
        templates = {
            0: f'SecurityEvent | where Computer == "{host}" | where TimeGenerated > ago(24h)',  # KQL
            1: f'index=* host="{host}" | stats count by sourcetype',  # SPL
            2: f"SELECT * FROM events WHERE host = '{host}' AND timestamp > NOW() - INTERVAL 24 HOUR",  # SQL
            3: f'title: Investigation Query\nlogsource:\n  product: windows\ndetection:\n  selection:\n    Computer: "{host}"',  # Sigma
            4: f'host:"{host}" AND @timestamp:[now-24h TO now]',  # Lucene
            5: f'process where host.name == "{host}"',  # EQL
            6: 'rule investigation_rule { strings: $s1 = "suspicious" condition: $s1 }',  # YARA
            7: f'.*{host}.*',  # Regex
        }
        return templates.get(query_type, templates[0])


class InvestigationDataGenerator(SyntheticDataGenerator):
    """Generate synthetic investigation training data."""
    
    ALERT_SCENARIOS = [
        {"type": "malware", "severity": "critical", "query_type": 0},
        {"type": "phishing", "severity": "high", "query_type": 1},
        {"type": "lateral_movement", "severity": "critical", "query_type": 0},
        {"type": "data_exfiltration", "severity": "critical", "query_type": 2},
        {"type": "privilege_escalation", "severity": "high", "query_type": 0},
        {"type": "suspicious_login", "severity": "medium", "query_type": 4},
        {"type": "policy_violation", "severity": "low", "query_type": 2},
        {"type": "anomalous_traffic", "severity": "medium", "query_type": 1},
    ]
    
    INVESTIGATION_ACTIONS = [
        "expand_scope", "collect_logs", "analyze_memory", "trace_origin",
        "correlate_events", "enrich_iocs", "check_threat_intel", "create_timeline",
    ]
    
    def generate(self, num_samples: int) -> List[Dict[str, Any]]:
        """Generate investigation training samples."""
        import random
        
        samples = []
        
        for _ in range(num_samples):
            scenario = random.choice(self.ALERT_SCENARIOS)
            
            # Generate alert
            alert = {
                "alert_id": f"INV-{random.randint(10000, 99999)}",
                "type": scenario["type"],
                "severity": scenario["severity"],
                "host": f"host-{random.randint(1, 100):03d}",
                "user": f"user{random.randint(1, 50):03d}",
            }
            
            # Generate events
            num_events = random.randint(3, 15)
            events = [
                {
                    "time": f"2024-01-15T{10+i:02d}:00:00Z",
                    "type": random.choice(["process", "network", "auth", "file"]),
                    "description": f"Event {i} related to {scenario['type']}"
                }
                for i in range(num_events)
            ]
            
            # Generate hypotheses
            num_hypotheses = 16
            hypothesis_labels = [0] * num_hypotheses
            primary_hyp = random.randint(0, num_hypotheses - 1)
            hypothesis_labels[primary_hyp] = 1
            if random.random() > 0.5:
                hypothesis_labels[random.randint(0, num_hypotheses - 1)] = 1
            
            # Generate input/output
            input_text = self._format_input(alert, events)
            output_text = self._format_output(scenario, alert)
            
            samples.append({
                "input": input_text,
                "output": output_text,
                "query_type_label": scenario["query_type"],
                "hypothesis_labels": hypothesis_labels,
                "action_label": random.randint(0, len(self.INVESTIGATION_ACTIONS) - 1),
                "alert": alert,
                "events": events,
            })
        
        return samples
    
    def _format_input(self, alert: Dict, events: List[Dict]) -> str:
        """Format investigation input."""
        parts = [
            f"<EVIDENCE>alert_id={alert['alert_id']} type={alert['type']} severity={alert['severity']}",
            f"host={alert['host']} user={alert['user']}</EVIDENCE>",
            "<TIMELINE>",
        ]
        for event in events[:5]:
            parts.append(f"<EVENT>{event['time']} {event['type']} {event['description']}</EVENT>")
        parts.append("</TIMELINE>")
        parts.append("\nGenerate investigation plan:")
        return " ".join(parts)
    
    def _format_output(self, scenario: Dict, alert: Dict) -> str:
        """Format investigation output."""
        query_types = ["KQL", "SPL", "SQL", "Sigma", "Lucene", "EQL", "YARA", "Regex"]
        return f"<QUERY>type={query_types[scenario['query_type']]} target={alert['host']}</QUERY> <ACTION>primary=collect_logs secondary=correlate_events</ACTION>"


def create_investigation_slm(
    vocab_size: int = 32000,
    pretrained_path: Optional[str] = None,
) -> Tuple[InvestigationSLM, InvestigationTokenizer]:
    """Factory function to create Investigation SLM with tokenizer."""
    
    tokenizer_config = TokenizerConfig(vocab_size=vocab_size, agent_type="investigation")
    tokenizer = InvestigationTokenizer(tokenizer_config)
    
    model_config = InvestigationSLMConfig(vocab_size=tokenizer.vocab_size)
    
    if pretrained_path:
        model = InvestigationSLM.from_pretrained(pretrained_path)
    else:
        model = InvestigationSLM(model_config)
    
    return model, tokenizer


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train Investigation Agent SLM")
    parser.add_argument("--output_dir", default="./investigation_slm_output")
    parser.add_argument("--num_samples", type=int, default=10000)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()
    
    print("Creating Investigation SLM...")
    model, tokenizer = create_investigation_slm()
    print(f"Model parameters: {model.get_num_params():,}")
    
    print("Generating training data...")
    generator = InvestigationDataGenerator()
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
        agent_type="investigation",
    )
    
    trainer = BaseTrainer(
        model=model, tokenizer=tokenizer, config=config,
        train_dataset=train_dataset, eval_dataset=eval_dataset,
    )
    
    history = trainer.train()
    print(f"Training complete. Final loss: {history['train_loss'][-1]:.4f}")
