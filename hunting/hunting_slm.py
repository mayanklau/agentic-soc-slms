"""
Hunting Agent SLM
=================
Specialized Small Language Model for proactive threat hunting.

Capabilities:
- Hypothesis generation based on threat intelligence
- Query crafting for multiple platforms
- Anomaly detection and scoring
- Behavioral pattern recognition
- Hunt campaign management
- TTP-based hunting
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
class HuntingSLMConfig(SLMConfig):
    """Configuration for Hunting Agent SLM."""
    
    agent_type: str = "hunting"
    
    # Hunting-specific architecture
    use_classification_head: bool = True
    num_security_labels: int = 32
    
    # Hypothesis generation
    use_hypothesis_head: bool = True
    num_hypothesis_types: int = 32
    hypothesis_embedding_dim: int = 128
    
    # Query generation
    use_query_head: bool = True
    num_query_platforms: int = 8
    max_query_length: int = 512
    
    # Anomaly detection
    use_anomaly_head: bool = True
    num_anomaly_types: int = 24
    anomaly_threshold_learnable: bool = True
    
    # Pattern recognition
    use_pattern_head: bool = True
    num_behavioral_patterns: int = 48
    
    # TTP mapping
    use_ttp_head: bool = True
    num_tactics: int = 14
    num_techniques: int = 256
    
    # Model size
    hidden_size: int = 640
    num_hidden_layers: int = 10
    num_attention_heads: int = 10
    intermediate_size: int = 2560
    max_position_embeddings: int = 4096


class HuntingTokenizer(SecurityTokenizerBase):
    """Tokenizer specialized for threat hunting."""
    
    HUNTING_VOCAB = [
        # Hunt types
        "ttp_hunt", "ioc_hunt", "behavioral_hunt", "anomaly_hunt",
        "hypothesis_driven", "intel_driven", "baseline_deviation",
        "lateral_movement_hunt", "persistence_hunt", "exfiltration_hunt",
        
        # Hypothesis types
        "initial_access_hypothesis", "execution_hypothesis", "persistence_hypothesis",
        "privilege_escalation_hypothesis", "defense_evasion_hypothesis",
        "credential_access_hypothesis", "discovery_hypothesis", "lateral_movement_hypothesis",
        "collection_hypothesis", "exfiltration_hypothesis", "c2_hypothesis",
        
        # Query platforms
        "splunk", "elastic", "microsoft_sentinel", "crowdstrike",
        "carbon_black", "cortex_xdr", "chronicle", "sumo_logic",
        
        # Query constructs
        "base_query", "filter_condition", "aggregation", "correlation",
        "time_window", "threshold", "grouping", "sorting",
        
        # Anomaly types
        "statistical_anomaly", "behavioral_anomaly", "temporal_anomaly",
        "volumetric_anomaly", "sequence_anomaly", "peer_group_anomaly",
        "baseline_anomaly", "rare_event",
        
        # Pattern types
        "process_chain", "network_pattern", "authentication_pattern",
        "file_access_pattern", "registry_pattern", "scheduled_task_pattern",
        "service_pattern", "powershell_pattern", "wmi_pattern",
        
        # Hunt status
        "hunt_active", "hunt_scheduled", "hunt_completed", "hunt_paused",
        "finding_detected", "no_finding", "needs_review", "false_positive_hunt",
        
        # Data sources
        "edr_telemetry", "network_flow", "dns_logs", "proxy_logs",
        "authentication_logs", "cloud_trail", "endpoint_logs", "email_logs",
        
        # Scoring
        "high_fidelity", "medium_fidelity", "low_fidelity",
        "confidence_high", "confidence_medium", "confidence_low",
        
        # MITRE tactics (abbreviated)
        "ta0001_initial_access", "ta0002_execution", "ta0003_persistence",
        "ta0004_priv_escalation", "ta0005_defense_evasion", "ta0006_cred_access",
        "ta0007_discovery", "ta0008_lateral_movement", "ta0009_collection",
        "ta0010_exfiltration", "ta0011_command_control",
        
        # Behavioral indicators
        "rare_process", "unusual_parent_child", "suspicious_command_line",
        "abnormal_network", "off_hours_activity", "new_scheduled_task",
        "registry_persistence", "service_creation", "wmi_subscription",
    ]
    
    def __init__(self, config: Optional[TokenizerConfig] = None):
        if config is None:
            config = TokenizerConfig(agent_type="hunting")
        super().__init__(config)
        
        self._add_tokens(self.HUNTING_VOCAB)
        
        special = [
            "<HUNT>", "</HUNT>", "<HYPOTHESIS>", "</HYPOTHESIS>",
            "<QUERY>", "</QUERY>", "<ANOMALY>", "</ANOMALY>",
            "<PATTERN>", "</PATTERN>", "<TTP>", "</TTP>",
            "<FINDING>", "</FINDING>", "<BASELINE>", "</BASELINE>",
        ]
        self._add_tokens(special)
    
    def encode_hunt_context(
        self,
        intel: Optional[Dict] = None,
        baseline: Optional[Dict] = None,
        scope: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """Encode hunting context for hypothesis generation."""
        parts = ["<HUNT>"]
        
        if intel:
            parts.append("<TTP>")
            if "tactics" in intel:
                parts.append(f"tactics={','.join(intel['tactics'][:5])}")
            if "techniques" in intel:
                parts.append(f"techniques={','.join(intel['techniques'][:10])}")
            if "actors" in intel:
                parts.append(f"actors={','.join(intel['actors'][:3])}")
            parts.append("</TTP>")
        
        if baseline:
            parts.append("<BASELINE>")
            for k, v in list(baseline.items())[:5]:
                parts.append(f"{k}={v}")
            parts.append("</BASELINE>")
        
        if scope:
            for k, v in scope.items():
                parts.append(f"{k}={v}")
        
        parts.append("</HUNT>")
        parts.append("\nGenerate hunting hypothesis and queries:")
        
        return self.encode(" ".join(parts), return_security_type_ids=True)


class HypothesisGenerationHead(nn.Module):
    """Generate and score hunting hypotheses."""
    
    def __init__(self, config: HuntingSLMConfig):
        super().__init__()
        self.hypothesis_classifier = nn.Linear(config.hidden_size, config.num_hypothesis_types)
        self.hypothesis_encoder = nn.Sequential(
            nn.Linear(config.hidden_size, config.hypothesis_embedding_dim * 2),
            nn.GELU(),
            nn.Linear(config.hypothesis_embedding_dim * 2, config.hypothesis_embedding_dim),
        )
        self.priority_scorer = nn.Linear(config.hidden_size, config.num_hypothesis_types)
        self.feasibility_scorer = nn.Linear(config.hidden_size, config.num_hypothesis_types)
        self.coverage_scorer = nn.Linear(config.hidden_size, config.num_hypothesis_types)
    
    def forward(self, hidden_states: torch.Tensor) -> Dict[str, torch.Tensor]:
        cls_repr = hidden_states[:, 0]
        
        hypothesis_logits = self.hypothesis_classifier(cls_repr)
        hypothesis_embedding = F.normalize(self.hypothesis_encoder(cls_repr), dim=-1)
        priority_scores = torch.sigmoid(self.priority_scorer(cls_repr))
        feasibility_scores = torch.sigmoid(self.feasibility_scorer(cls_repr))
        coverage_scores = torch.sigmoid(self.coverage_scorer(cls_repr))
        
        return {
            "hypothesis_logits": hypothesis_logits,
            "hypothesis_embedding": hypothesis_embedding,
            "priority_scores": priority_scores,
            "feasibility_scores": feasibility_scores,
            "coverage_scores": coverage_scores,
        }


class QueryCraftingHead(nn.Module):
    """Generate hunting queries for multiple platforms."""
    
    def __init__(self, config: HuntingSLMConfig):
        super().__init__()
        self.platform_classifier = nn.Linear(config.hidden_size, config.num_query_platforms)
        
        # Platform-specific query generators
        self.query_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=config.hidden_size,
                nhead=8,
                dim_feedforward=config.intermediate_size,
                dropout=config.hidden_dropout_prob,
                batch_first=True
            ),
            num_layers=2
        )
        self.query_projection = nn.Linear(config.hidden_size, config.vocab_size)
        
        # Query component scorers
        self.filter_scorer = nn.Linear(config.hidden_size, 32)  # Common filter components
        self.aggregation_scorer = nn.Linear(config.hidden_size, 16)  # Aggregation types
    
    def forward(self, hidden_states: torch.Tensor) -> Dict[str, torch.Tensor]:
        cls_repr = hidden_states[:, 0]
        
        platform_logits = self.platform_classifier(cls_repr)
        
        encoded = self.query_encoder(hidden_states)
        query_logits = self.query_projection(encoded)
        
        filter_scores = torch.sigmoid(self.filter_scorer(cls_repr))
        aggregation_scores = torch.sigmoid(self.aggregation_scorer(cls_repr))
        
        return {
            "platform_logits": platform_logits,
            "query_logits": query_logits,
            "filter_scores": filter_scores,
            "aggregation_scores": aggregation_scores,
        }


class AnomalyDetectionHead(nn.Module):
    """Detect and score anomalies."""
    
    def __init__(self, config: HuntingSLMConfig):
        super().__init__()
        self.anomaly_classifier = nn.Linear(config.hidden_size, config.num_anomaly_types)
        self.anomaly_scorer = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.GELU(),
            nn.Linear(config.hidden_size // 2, 1),
            nn.Sigmoid()
        )
        
        # Learnable thresholds
        if config.anomaly_threshold_learnable:
            self.thresholds = nn.Parameter(torch.ones(config.num_anomaly_types) * 0.5)
        else:
            self.register_buffer("thresholds", torch.ones(config.num_anomaly_types) * 0.5)
        
        # Context encoder for baseline comparison
        self.context_encoder = nn.Linear(config.hidden_size, config.hidden_size // 2)
        self.deviation_scorer = nn.Linear(config.hidden_size // 2, config.num_anomaly_types)
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        baseline_repr: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        cls_repr = hidden_states[:, 0]
        
        anomaly_logits = self.anomaly_classifier(cls_repr)
        anomaly_score = self.anomaly_scorer(cls_repr)
        
        outputs = {
            "anomaly_logits": anomaly_logits,
            "anomaly_score": anomaly_score,
            "thresholds": self.thresholds,
        }
        
        # Compute deviation from baseline if provided
        if baseline_repr is not None:
            context = self.context_encoder(cls_repr)
            baseline_context = self.context_encoder(baseline_repr)
            deviation = torch.abs(context - baseline_context)
            deviation_scores = torch.sigmoid(self.deviation_scorer(deviation))
            outputs["deviation_scores"] = deviation_scores
        
        return outputs


class BehavioralPatternHead(nn.Module):
    """Recognize behavioral patterns indicative of threats."""
    
    def __init__(self, config: HuntingSLMConfig):
        super().__init__()
        self.pattern_classifier = nn.Linear(config.hidden_size, config.num_behavioral_patterns)
        self.sequence_encoder = nn.LSTM(
            config.hidden_size, config.hidden_size // 2,
            num_layers=2, batch_first=True, bidirectional=True
        )
        self.pattern_scorer = nn.Linear(config.hidden_size, config.num_behavioral_patterns)
        self.confidence_scorer = nn.Linear(config.hidden_size, config.num_behavioral_patterns)
    
    def forward(self, hidden_states: torch.Tensor) -> Dict[str, torch.Tensor]:
        # Sequence encoding
        seq_output, (h_n, _) = self.sequence_encoder(hidden_states)
        seq_repr = torch.cat([h_n[-2], h_n[-1]], dim=-1)  # Bidirectional
        
        cls_repr = hidden_states[:, 0]
        
        pattern_logits = self.pattern_classifier(cls_repr)
        pattern_scores = torch.sigmoid(self.pattern_scorer(seq_repr))
        confidence_scores = torch.sigmoid(self.confidence_scorer(seq_repr))
        
        return {
            "pattern_logits": pattern_logits,
            "pattern_scores": pattern_scores,
            "confidence_scores": confidence_scores,
            "sequence_repr": seq_repr,
        }


class TTPMappingHead(nn.Module):
    """Map findings to MITRE ATT&CK TTPs."""
    
    def __init__(self, config: HuntingSLMConfig):
        super().__init__()
        self.tactic_classifier = nn.Linear(config.hidden_size, config.num_tactics)
        self.technique_classifier = nn.Linear(config.hidden_size, config.num_techniques)
        
        # Tactic-technique relationship
        self.tactic_technique_map = nn.Parameter(
            torch.zeros(config.num_tactics, config.num_techniques)
        )
        
        self.coverage_scorer = nn.Linear(config.hidden_size, config.num_tactics)
    
    def forward(self, hidden_states: torch.Tensor) -> Dict[str, torch.Tensor]:
        cls_repr = hidden_states[:, 0]
        
        tactic_logits = self.tactic_classifier(cls_repr)
        technique_logits = self.technique_classifier(cls_repr)
        
        # Apply tactic-technique relationships
        tactic_probs = torch.sigmoid(tactic_logits)
        technique_modifier = torch.matmul(tactic_probs, torch.sigmoid(self.tactic_technique_map))
        adjusted_technique_logits = technique_logits + technique_modifier
        
        coverage_scores = torch.sigmoid(self.coverage_scorer(cls_repr))
        
        return {
            "tactic_logits": tactic_logits,
            "technique_logits": adjusted_technique_logits,
            "coverage_scores": coverage_scores,
        }


class HuntingSLM(BaseSecuritySLM):
    """
    Hunting Agent Small Language Model.
    
    Specialized for:
    - Hypothesis generation for threat hunting
    - Query crafting for multiple SIEM platforms
    - Anomaly detection and scoring
    - Behavioral pattern recognition
    - TTP-based hunting
    """
    
    def __init__(self, config: HuntingSLMConfig):
        super().__init__(config)
        self.config = config
        
        # Hunting-specific heads
        if config.use_hypothesis_head:
            self.hypothesis_head = HypothesisGenerationHead(config)
        
        if config.use_query_head:
            self.query_head = QueryCraftingHead(config)
        
        if config.use_anomaly_head:
            self.anomaly_head = AnomalyDetectionHead(config)
        
        if config.use_pattern_head:
            self.pattern_head = BehavioralPatternHead(config)
        
        if config.use_ttp_head:
            self.ttp_head = TTPMappingHead(config)
        
        self.apply(self._init_weights)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        security_type_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        hypothesis_labels: Optional[torch.Tensor] = None,
        platform_labels: Optional[torch.Tensor] = None,
        anomaly_labels: Optional[torch.Tensor] = None,
        pattern_labels: Optional[torch.Tensor] = None,
        tactic_labels: Optional[torch.Tensor] = None,
        technique_labels: Optional[torch.Tensor] = None,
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
        
        # Hypothesis generation
        if self.config.use_hypothesis_head:
            hyp_outputs = self.hypothesis_head(hidden_states)
            outputs.update({f"hypothesis_{k}": v for k, v in hyp_outputs.items()})
            
            if hypothesis_labels is not None:
                hyp_loss = F.binary_cross_entropy_with_logits(
                    hyp_outputs["hypothesis_logits"], hypothesis_labels.float()
                )
                outputs["hypothesis_loss"] = hyp_loss
                outputs["loss"] = outputs.get("loss", torch.tensor(0.0)) + 0.3 * hyp_loss
        
        # Query crafting
        if self.config.use_query_head:
            query_outputs = self.query_head(hidden_states)
            outputs.update({f"query_{k}": v for k, v in query_outputs.items()})
            
            if platform_labels is not None:
                platform_loss = F.cross_entropy(query_outputs["platform_logits"], platform_labels)
                outputs["platform_loss"] = platform_loss
                outputs["loss"] = outputs.get("loss", torch.tensor(0.0)) + 0.2 * platform_loss
        
        # Anomaly detection
        if self.config.use_anomaly_head:
            anomaly_outputs = self.anomaly_head(hidden_states)
            outputs.update({f"anomaly_{k}": v for k, v in anomaly_outputs.items()})
            
            if anomaly_labels is not None:
                anomaly_loss = F.binary_cross_entropy_with_logits(
                    anomaly_outputs["anomaly_logits"], anomaly_labels.float()
                )
                outputs["anomaly_loss"] = anomaly_loss
                outputs["loss"] = outputs.get("loss", torch.tensor(0.0)) + 0.2 * anomaly_loss
        
        # Pattern recognition
        if self.config.use_pattern_head:
            pattern_outputs = self.pattern_head(hidden_states)
            outputs.update({f"pattern_{k}": v for k, v in pattern_outputs.items()})
            
            if pattern_labels is not None:
                pattern_loss = F.binary_cross_entropy_with_logits(
                    pattern_outputs["pattern_logits"], pattern_labels.float()
                )
                outputs["pattern_loss"] = pattern_loss
                outputs["loss"] = outputs.get("loss", torch.tensor(0.0)) + 0.15 * pattern_loss
        
        # TTP mapping
        if self.config.use_ttp_head:
            ttp_outputs = self.ttp_head(hidden_states)
            outputs.update({f"ttp_{k}": v for k, v in ttp_outputs.items()})
            
            if tactic_labels is not None:
                tactic_loss = F.binary_cross_entropy_with_logits(
                    ttp_outputs["tactic_logits"], tactic_labels.float()
                )
                outputs["tactic_loss"] = tactic_loss
                outputs["loss"] = outputs.get("loss", torch.tensor(0.0)) + 0.1 * tactic_loss
            
            if technique_labels is not None:
                technique_loss = F.binary_cross_entropy_with_logits(
                    ttp_outputs["technique_logits"], technique_labels.float()
                )
                outputs["technique_loss"] = technique_loss
                outputs["loss"] = outputs.get("loss", torch.tensor(0.0)) + 0.1 * technique_loss
        
        return outputs
    
    def generate_hunt(
        self,
        intel: Optional[Dict] = None,
        baseline: Optional[Dict] = None,
        scope: Optional[Dict] = None,
        tokenizer: HuntingTokenizer = None,
    ) -> Dict[str, Any]:
        """
        Generate a threat hunt plan.
        
        Returns:
        - hypotheses: Ranked hunting hypotheses
        - queries: Platform-specific queries
        - anomaly_focus: Anomaly types to hunt for
        - patterns: Behavioral patterns to detect
        - ttps: Targeted TTPs
        """
        self.eval()
        
        encoded = tokenizer.encode_hunt_context(intel, baseline, scope)
        input_ids = torch.tensor([encoded["input_ids"]], device=next(self.parameters()).device)
        attention_mask = torch.tensor([encoded["attention_mask"]], device=input_ids.device)
        
        with torch.no_grad():
            outputs = self.forward(input_ids=input_ids, attention_mask=attention_mask)
        
        result = {"hunt_id": f"HUNT-{hash(str(intel))%100000:05d}"}
        
        # Hypotheses
        if "hypothesis_hypothesis_logits" in outputs:
            hyp_probs = torch.sigmoid(outputs["hypothesis_hypothesis_logits"])
            top_hyps = hyp_probs.topk(5, dim=-1)
            hypothesis_names = [
                "initial_access", "execution", "persistence", "privilege_escalation",
                "defense_evasion", "credential_access", "discovery", "lateral_movement",
                "collection", "exfiltration", "command_control", "impact",
                "reconnaissance", "resource_development", "supply_chain",
                "trusted_relationship", "valid_accounts", "phishing",
                "malware_execution", "scheduled_task_abuse", "registry_modification",
                "service_creation", "powershell_abuse", "wmi_abuse",
                "network_enumeration", "process_injection", "dll_hijacking",
                "pass_the_hash", "kerberoasting", "golden_ticket",
                "data_staging", "archive_collection",
            ]
            result["hypotheses"] = [
                {
                    "type": hypothesis_names[idx] if idx < len(hypothesis_names) else f"hypothesis_{idx}",
                    "confidence": top_hyps.values[0, i].item(),
                    "priority": outputs["hypothesis_priority_scores"][0, idx].item(),
                    "feasibility": outputs["hypothesis_feasibility_scores"][0, idx].item(),
                }
                for i, idx in enumerate(top_hyps.indices[0].tolist())
            ]
        
        # Query platform
        if "query_platform_logits" in outputs:
            platform_idx = outputs["query_platform_logits"].argmax(dim=-1).item()
            platforms = ["Splunk", "Elastic", "Microsoft Sentinel", "CrowdStrike",
                        "Carbon Black", "Cortex XDR", "Chronicle", "Sumo Logic"]
            result["recommended_platform"] = platforms[platform_idx]
            result["query_template"] = self._generate_hunt_query(platform_idx, intel)
        
        # Anomalies
        if "anomaly_anomaly_logits" in outputs:
            anomaly_probs = torch.sigmoid(outputs["anomaly_anomaly_logits"])
            top_anomalies = (anomaly_probs > 0.3).squeeze().nonzero().flatten().tolist()
            anomaly_names = [
                "statistical", "behavioral", "temporal", "volumetric",
                "sequence", "peer_group", "baseline", "rare_event",
                "frequency", "pattern_break", "new_entity", "relationship",
                "communication", "access_pattern", "privilege_usage",
                "geographic", "time_of_day", "resource_usage",
                "authentication", "network_flow", "file_access", "process_chain",
                "command_line", "registry_access",
            ]
            result["anomaly_focus"] = [
                {
                    "type": anomaly_names[a] if a < len(anomaly_names) else f"anomaly_{a}",
                    "score": anomaly_probs[0, a].item()
                }
                for a in top_anomalies[:8]
            ]
            result["anomaly_score"] = outputs["anomaly_anomaly_score"].item()
        
        # Patterns
        if "pattern_pattern_logits" in outputs:
            pattern_probs = torch.sigmoid(outputs["pattern_pattern_logits"])
            top_patterns = (pattern_probs > 0.3).squeeze().nonzero().flatten().tolist()
            pattern_names = [
                "process_chain", "network_beaconing", "authentication_spray",
                "file_staging", "registry_persistence", "scheduled_task",
                "service_creation", "powershell_download", "wmi_execution",
                "encoded_commands", "remote_execution", "credential_dumping",
                "dns_tunneling", "http_c2", "lateral_smb", "lateral_wmi",
                "data_compression", "archive_creation", "cloud_api_abuse",
            ]
            result["behavioral_patterns"] = [
                {
                    "pattern": pattern_names[p] if p < len(pattern_names) else f"pattern_{p}",
                    "confidence": outputs["pattern_confidence_scores"][0, p].item()
                }
                for p in top_patterns[:6]
            ]
        
        # TTPs
        if "ttp_tactic_logits" in outputs:
            tactic_probs = torch.sigmoid(outputs["ttp_tactic_logits"])
            technique_probs = torch.sigmoid(outputs["ttp_technique_logits"])
            
            top_tactics = (tactic_probs > 0.3).squeeze().nonzero().flatten().tolist()
            top_techniques = technique_probs.topk(10, dim=-1).indices[0].tolist()
            
            tactic_names = [
                "TA0001", "TA0002", "TA0003", "TA0004", "TA0005",
                "TA0006", "TA0007", "TA0008", "TA0009", "TA0010",
                "TA0011", "TA0040", "TA0042", "TA0043"
            ]
            result["targeted_ttps"] = {
                "tactics": [tactic_names[t] if t < len(tactic_names) else f"TA{t:04d}" for t in top_tactics],
                "techniques": [f"T{1000+t}" for t in top_techniques],
                "coverage": outputs["ttp_coverage_scores"][0].mean().item()
            }
        
        return result
    
    def _generate_hunt_query(self, platform: int, intel: Optional[Dict]) -> str:
        """Generate platform-specific hunt query."""
        technique = intel.get("techniques", ["T1059"])[0] if intel else "T1059"
        
        templates = {
            0: f'index=* sourcetype=*process* | search CommandLine="*{technique}*" | stats count by host, user',  # Splunk
            1: f'{{"query": {{"bool": {{"must": [{{"match": {{"process.command_line": "*{technique}*"}}}}]}}}}}}',  # Elastic
            2: f'SecurityEvent | where CommandLine contains "{technique}" | summarize count() by Computer, Account',  # Sentinel
            3: f'event_simpleName=ProcessRollup2 CommandLine="*{technique}*" | groupBy([aid, UserName])',  # CrowdStrike
            4: f'process_cmdline:*{technique}* | group device_name, process_username',  # Carbon Black
            5: f'dataset=xdr_data | filter action_process_command_line contains "{technique}"',  # Cortex XDR
            6: f'metadata.event_type="PROCESS_LAUNCH" target.process.command_line=~".*{technique}.*"',  # Chronicle
            7: f'_sourceCategory=* "{technique}" | count by _sourceHost, user',  # Sumo Logic
        }
        return templates.get(platform, templates[0])


class HuntingDataGenerator(SyntheticDataGenerator):
    """Generate synthetic hunting training data."""
    
    HUNT_SCENARIOS = [
        {"focus": "initial_access", "tactics": [0], "techniques": [1, 2, 3]},
        {"focus": "execution", "tactics": [1], "techniques": [10, 11, 12]},
        {"focus": "persistence", "tactics": [2], "techniques": [20, 21, 22]},
        {"focus": "privilege_escalation", "tactics": [3], "techniques": [30, 31, 32]},
        {"focus": "defense_evasion", "tactics": [4], "techniques": [40, 41, 42]},
        {"focus": "credential_access", "tactics": [5], "techniques": [50, 51, 52]},
        {"focus": "lateral_movement", "tactics": [7], "techniques": [70, 71, 72]},
        {"focus": "exfiltration", "tactics": [9], "techniques": [90, 91, 92]},
    ]
    
    def generate(self, num_samples: int) -> List[Dict[str, Any]]:
        """Generate hunting training samples."""
        import random
        
        samples = []
        
        for _ in range(num_samples):
            scenario = random.choice(self.HUNT_SCENARIOS)
            
            # Intel context
            intel = {
                "tactics": [f"TA{1000+t:04d}" for t in scenario["tactics"]],
                "techniques": [f"T{1000+t}" for t in scenario["techniques"]],
                "actors": [random.choice(["APT28", "APT29", "Lazarus", "FIN7", "Carbanak"])]
            }
            
            # Hypothesis labels
            num_hypotheses = 32
            hypothesis_labels = [0] * num_hypotheses
            for t in scenario["tactics"]:
                hypothesis_labels[t % num_hypotheses] = 1
            
            # Platform
            platform = random.randint(0, 7)
            
            # Anomaly labels
            num_anomalies = 24
            anomaly_labels = [0] * num_anomalies
            for _ in range(random.randint(2, 5)):
                anomaly_labels[random.randint(0, num_anomalies - 1)] = 1
            
            # Pattern labels
            num_patterns = 48
            pattern_labels = [0] * num_patterns
            for _ in range(random.randint(1, 4)):
                pattern_labels[random.randint(0, num_patterns - 1)] = 1
            
            # TTP labels
            tactic_labels = [1 if i in scenario["tactics"] else 0 for i in range(14)]
            technique_labels = [1 if i in scenario["techniques"] else 0 for i in range(256)]
            
            # Generate text
            input_text = self._format_input(intel)
            output_text = self._format_output(scenario, platform)
            
            samples.append({
                "input": input_text,
                "output": output_text,
                "hypothesis_labels": hypothesis_labels,
                "platform_label": platform,
                "anomaly_labels": anomaly_labels,
                "pattern_labels": pattern_labels,
                "tactic_labels": tactic_labels,
                "technique_labels": technique_labels,
            })
        
        return samples
    
    def _format_input(self, intel: Dict) -> str:
        """Format hunting input."""
        return (
            f"<HUNT><TTP>tactics={','.join(intel['tactics'])} "
            f"techniques={','.join(intel['techniques'])} "
            f"actors={','.join(intel['actors'])}</TTP></HUNT>\n"
            "Generate hunting hypothesis and queries:"
        )
    
    def _format_output(self, scenario: Dict, platform: int) -> str:
        """Format hunting output."""
        platforms = ["Splunk", "Elastic", "Sentinel", "CrowdStrike",
                    "CarbonBlack", "CortexXDR", "Chronicle", "SumoLogic"]
        return (
            f"<HYPOTHESIS>type={scenario['focus']} priority=high</HYPOTHESIS> "
            f"<QUERY>platform={platforms[platform]}</QUERY>"
        )


def create_hunting_slm(
    vocab_size: int = 32000,
    pretrained_path: Optional[str] = None,
) -> Tuple[HuntingSLM, HuntingTokenizer]:
    """Factory function to create Hunting SLM with tokenizer."""
    
    tokenizer_config = TokenizerConfig(vocab_size=vocab_size, agent_type="hunting")
    tokenizer = HuntingTokenizer(tokenizer_config)
    
    model_config = HuntingSLMConfig(vocab_size=tokenizer.vocab_size)
    
    if pretrained_path:
        model = HuntingSLM.from_pretrained(pretrained_path)
    else:
        model = HuntingSLM(model_config)
    
    return model, tokenizer


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train Hunting Agent SLM")
    parser.add_argument("--output_dir", default="./hunting_slm_output")
    parser.add_argument("--num_samples", type=int, default=10000)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()
    
    print("Creating Hunting SLM...")
    model, tokenizer = create_hunting_slm()
    print(f"Model parameters: {model.get_num_params():,}")
    
    print("Generating training data...")
    generator = HuntingDataGenerator()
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
        agent_type="hunting",
    )
    
    trainer = BaseTrainer(
        model=model, tokenizer=tokenizer, config=config,
        train_dataset=train_dataset, eval_dataset=eval_dataset,
    )
    
    history = trainer.train()
    print(f"Training complete. Final loss: {history['train_loss'][-1]:.4f}")
