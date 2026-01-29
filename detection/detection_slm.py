"""
Detection Agent SLM
==================
Specialized Small Language Model for threat detection and alert generation.

Capabilities:
- Process normalized security events
- Apply detection rules (Sigma, YARA patterns)
- Generate alerts with severity classification
- Correlate related events
- Identify attack patterns and techniques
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
class DetectionSLMConfig(SLMConfig):
    """Configuration for Detection Agent SLM."""
    
    agent_type: str = "detection"
    
    # Detection-specific architecture
    use_classification_head: bool = True
    use_severity_head: bool = True
    num_severity_levels: int = 5  # critical, high, medium, low, info
    num_security_labels: int = 128  # attack types, techniques
    
    # Detection heads
    use_technique_head: bool = True
    num_mitre_techniques: int = 256
    use_confidence_head: bool = True
    
    # Enhanced context
    max_position_embeddings: int = 4096  # Longer context for log analysis
    
    # Model size (optimized for detection speed)
    hidden_size: int = 512
    num_hidden_layers: int = 8
    num_attention_heads: int = 8
    intermediate_size: int = 2048


class DetectionTokenizer(SecurityTokenizerBase):
    """Tokenizer specialized for detection tasks."""
    
    # Detection-specific vocabulary
    DETECTION_VOCAB = [
        # Windows Security Events
        "logon_success", "logon_failure", "logon_type_2", "logon_type_3", 
        "logon_type_10", "special_privilege", "process_creation", "process_termination",
        "registry_modification", "file_created", "file_deleted", "file_modified",
        "scheduled_task_created", "service_installed", "driver_loaded",
        
        # Sysmon Events
        "sysmon_1", "sysmon_3", "sysmon_7", "sysmon_8", "sysmon_10", "sysmon_11",
        "sysmon_12", "sysmon_13", "sysmon_15", "sysmon_22", "sysmon_23",
        
        # MITRE ATT&CK Techniques (subset)
        "t1059", "t1053", "t1055", "t1036", "t1003", "t1018", "t1021",
        "t1071", "t1105", "t1047", "t1057", "t1082", "t1083", "t1016",
        "t1049", "t1012", "t1518", "t1027", "t1140", "t1070", "t1112",
        "t1543", "t1547", "t1548", "t1134", "t1098", "t1087", "t1069",
        
        # Detection patterns
        "sigma_rule", "yara_rule", "kql_query", "ml_detection", "behavioral",
        "signature_based", "anomaly_based", "heuristic", "correlation_rule",
        
        # Alert fields
        "alert_id", "alert_name", "alert_severity", "alert_source",
        "alert_timestamp", "alert_description", "detection_engine",
        
        # Process fields
        "parent_process", "child_process", "command_line", "image_path",
        "current_directory", "process_guid", "parent_guid", "integrity_level",
        
        # Network fields
        "source_ip", "dest_ip", "source_port", "dest_port", "protocol",
        "bytes_in", "bytes_out", "connection_direction", "dns_query",
        
        # Authentication fields  
        "logon_id", "target_user", "source_user", "auth_package",
        "workstation_name", "elevated_token", "restricted_admin",
        
        # Common suspicious patterns
        "powershell_encoded", "wmi_process", "lolbin_execution",
        "credential_dumping", "pass_the_hash", "lateral_movement_detected",
        "persistence_mechanism", "defense_evasion", "data_staged",
        
        # Confidence markers
        "high_confidence", "medium_confidence", "low_confidence",
        "confirmed_malicious", "potentially_malicious", "suspicious_activity",
    ]
    
    def __init__(self, config: Optional[TokenizerConfig] = None):
        if config is None:
            config = TokenizerConfig(agent_type="detection")
        super().__init__(config)
        
        # Add detection-specific vocabulary
        self._add_tokens(self.DETECTION_VOCAB)
        
        # Add special tokens for detection
        detection_special = [
            "<RULE>", "</RULE>", "<EVENT>", "</EVENT>",
            "<ALERT>", "</ALERT>", "<TECHNIQUE>", "</TECHNIQUE>",
            "<PROCESS>", "</PROCESS>", "<NETWORK>", "</NETWORK>",
        ]
        self._add_tokens(detection_special)
    
    def encode_event(self, event: Dict[str, Any]) -> Dict[str, Any]:
        """Encode a security event for detection."""
        # Build event string representation
        event_parts = ["<EVENT>"]
        
        # Add core fields
        for field in ["EventID", "EventType", "SourceName", "Computer"]:
            if field in event:
                event_parts.append(f"{field.lower()}={event[field]}")
        
        # Add process info
        if "ProcessName" in event or "CommandLine" in event:
            event_parts.append("<PROCESS>")
            for field in ["ProcessName", "CommandLine", "ParentProcessName"]:
                if field in event:
                    event_parts.append(f"{field.lower()}={event[field]}")
            event_parts.append("</PROCESS>")
        
        # Add network info
        if "SourceIp" in event or "DestinationIp" in event:
            event_parts.append("<NETWORK>")
            for field in ["SourceIp", "DestinationIp", "SourcePort", "DestinationPort"]:
                if field in event:
                    event_parts.append(f"{field.lower()}={event[field]}")
            event_parts.append("</NETWORK>")
        
        event_parts.append("</EVENT>")
        
        event_text = " ".join(event_parts)
        return self.encode(event_text, return_security_type_ids=True)


class TechniqueClassificationHead(nn.Module):
    """Multi-label classification head for MITRE ATT&CK techniques."""
    
    def __init__(self, config: DetectionSLMConfig):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, config.num_mitre_techniques)
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Use CLS token representation
        x = hidden_states[:, 0]
        x = self.dropout(x)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        logits = self.classifier(x)
        return logits


class ConfidenceHead(nn.Module):
    """Regression head for detection confidence scoring."""
    
    def __init__(self, config: DetectionSLMConfig):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size // 2)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.regressor = nn.Linear(config.hidden_size // 2, 1)
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = hidden_states[:, 0]
        x = self.dropout(x)
        x = self.dense(x)
        x = F.gelu(x)
        x = self.dropout(x)
        confidence = torch.sigmoid(self.regressor(x))
        return confidence


class DetectionSLM(BaseSecuritySLM):
    """
    Detection Agent Small Language Model.
    
    Specialized for:
    - Security event analysis
    - Threat detection and classification
    - Alert generation with severity assessment
    - MITRE ATT&CK technique identification
    - Confidence scoring
    """
    
    def __init__(self, config: DetectionSLMConfig):
        super().__init__(config)
        self.config = config
        
        # Detection-specific heads
        if config.use_technique_head:
            self.technique_head = TechniqueClassificationHead(config)
        
        if config.use_confidence_head:
            self.confidence_head = ConfidenceHead(config)
        
        # Detection embeddings for rule types
        self.rule_type_embedding = nn.Embedding(8, config.hidden_size)
        
        # Initialize new weights
        self.apply(self._init_weights)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        security_type_ids: Optional[torch.Tensor] = None,
        rule_type_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        classification_labels: Optional[torch.Tensor] = None,
        severity_labels: Optional[torch.Tensor] = None,
        technique_labels: Optional[torch.Tensor] = None,
        confidence_labels: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Dict[str, Any]:
        # Get base model outputs
        outputs = super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            security_type_ids=security_type_ids,
            labels=labels,
            classification_labels=classification_labels,
            severity_labels=severity_labels,
            **kwargs
        )
        
        hidden_states = outputs["last_hidden_state"]
        
        # Technique classification
        if self.config.use_technique_head:
            technique_logits = self.technique_head(hidden_states)
            outputs["technique_logits"] = technique_logits
            
            if technique_labels is not None:
                technique_loss = F.binary_cross_entropy_with_logits(
                    technique_logits, technique_labels.float()
                )
                outputs["technique_loss"] = technique_loss
                if "loss" in outputs:
                    outputs["loss"] = outputs["loss"] + 0.3 * technique_loss
        
        # Confidence scoring
        if self.config.use_confidence_head:
            confidence = self.confidence_head(hidden_states)
            outputs["confidence"] = confidence
            
            if confidence_labels is not None:
                confidence_loss = F.mse_loss(confidence.squeeze(), confidence_labels.float())
                outputs["confidence_loss"] = confidence_loss
                if "loss" in outputs:
                    outputs["loss"] = outputs["loss"] + 0.2 * confidence_loss
        
        return outputs
    
    def detect(
        self,
        event: Dict[str, Any],
        tokenizer: DetectionTokenizer,
        threshold: float = 0.5,
    ) -> Dict[str, Any]:
        """
        Run detection on a single event.
        
        Returns detection result with:
        - is_alert: bool
        - severity: str
        - confidence: float
        - techniques: List[str]
        - description: str
        """
        self.eval()
        
        # Encode event
        encoded = tokenizer.encode_event(event)
        input_ids = torch.tensor([encoded["input_ids"]], device=next(self.parameters()).device)
        attention_mask = torch.tensor([encoded["attention_mask"]], device=input_ids.device)
        
        with torch.no_grad():
            outputs = self.forward(input_ids=input_ids, attention_mask=attention_mask)
        
        result = {
            "is_alert": False,
            "severity": "info",
            "confidence": 0.0,
            "techniques": [],
            "description": "",
        }
        
        # Get confidence
        if "confidence" in outputs:
            confidence = outputs["confidence"].item()
            result["confidence"] = confidence
            result["is_alert"] = confidence > threshold
        
        # Get severity
        if "severity_logits" in outputs:
            severity_idx = outputs["severity_logits"].argmax(dim=-1).item()
            severity_map = ["info", "low", "medium", "high", "critical"]
            result["severity"] = severity_map[severity_idx]
        
        # Get techniques
        if "technique_logits" in outputs:
            technique_probs = torch.sigmoid(outputs["technique_logits"])
            detected_techniques = (technique_probs > 0.5).squeeze().nonzero().flatten().tolist()
            result["techniques"] = [f"T{1000 + t}" for t in detected_techniques]
        
        # Generate description
        if result["is_alert"]:
            prompt = f"Generate alert description for: {event}"
            gen_ids = self.generate(input_ids, max_new_tokens=64, temperature=0.3)
            result["description"] = tokenizer.decode(gen_ids[0].tolist())
        
        return result


class DetectionDataGenerator(SyntheticDataGenerator):
    """Generate synthetic detection training data."""
    
    # Event templates
    EVENT_TEMPLATES = {
        "process_creation": {
            "EventID": 4688,
            "fields": ["ProcessName", "CommandLine", "ParentProcessName", "User"],
            "suspicious_patterns": [
                ("powershell.exe", "-enc", "encoded_command"),
                ("cmd.exe", "/c", "whoami"),
                ("wmic.exe", "process", "call create"),
                ("certutil.exe", "-urlcache", "-split"),
                ("mshta.exe", "vbscript:", "execute"),
            ],
        },
        "network_connection": {
            "EventID": 5156,
            "fields": ["SourceIp", "DestIp", "DestPort", "Protocol"],
            "suspicious_patterns": [
                ("any", "any", 4444, "TCP"),  # Common C2 port
                ("any", "any", 8080, "TCP"),
                ("any", "any", 443, "TCP"),  # HTTPS for covert C2
            ],
        },
        "authentication": {
            "EventID": 4625,
            "fields": ["TargetUser", "LogonType", "SourceIp", "FailureReason"],
            "suspicious_patterns": [
                ("admin", 10, "external", "bad_password"),
                ("administrator", 3, "any", "bad_password"),
            ],
        },
    }
    
    SEVERITY_LABELS = ["info", "low", "medium", "high", "critical"]
    
    MITRE_TECHNIQUES = [
        ("T1059.001", "PowerShell", "execution"),
        ("T1059.003", "Windows Command Shell", "execution"),
        ("T1053.005", "Scheduled Task", "persistence"),
        ("T1055", "Process Injection", "defense_evasion"),
        ("T1003.001", "LSASS Memory", "credential_access"),
        ("T1021.001", "Remote Desktop Protocol", "lateral_movement"),
        ("T1071.001", "Web Protocols", "command_control"),
        ("T1105", "Ingress Tool Transfer", "command_control"),
        ("T1027", "Obfuscated Files", "defense_evasion"),
        ("T1070.004", "File Deletion", "defense_evasion"),
    ]
    
    def generate(self, num_samples: int) -> List[Dict[str, Any]]:
        """Generate detection training samples."""
        import random
        
        samples = []
        
        for _ in range(num_samples):
            # Randomly select event type
            event_type = random.choice(list(self.EVENT_TEMPLATES.keys()))
            template = self.EVENT_TEMPLATES[event_type]
            
            # Decide if suspicious
            is_suspicious = random.random() < 0.4
            
            # Generate event
            event = self._generate_event(template, is_suspicious)
            
            # Generate labels
            if is_suspicious:
                severity_idx = random.randint(2, 4)  # medium to critical
                confidence = random.uniform(0.6, 0.95)
                techniques = random.sample(self.MITRE_TECHNIQUES, k=random.randint(1, 3))
            else:
                severity_idx = random.randint(0, 1)  # info to low
                confidence = random.uniform(0.05, 0.3)
                techniques = []
            
            # Generate input/output text
            input_text = self._format_event_input(event)
            output_text = self._format_detection_output(
                is_suspicious, self.SEVERITY_LABELS[severity_idx],
                confidence, techniques, event
            )
            
            samples.append({
                "input": input_text,
                "output": output_text,
                "severity_label": severity_idx,
                "confidence_label": confidence,
                "technique_labels": [1 if t in techniques else 0 for t in self.MITRE_TECHNIQUES],
                "classification_label": 1 if is_suspicious else 0,
                "event": event,
            })
        
        return samples
    
    def _generate_event(self, template: Dict, is_suspicious: bool) -> Dict[str, Any]:
        """Generate a synthetic event."""
        import random
        
        event = {"EventID": template["EventID"]}
        
        if is_suspicious and template["suspicious_patterns"]:
            pattern = random.choice(template["suspicious_patterns"])
            # Fill in suspicious values
            for i, field in enumerate(template["fields"]):
                if i < len(pattern):
                    event[field] = pattern[i] if pattern[i] != "any" else self._random_value(field)
                else:
                    event[field] = self._random_value(field)
        else:
            # Normal values
            for field in template["fields"]:
                event[field] = self._random_value(field, benign=True)
        
        return event
    
    def _random_value(self, field: str, benign: bool = False) -> str:
        """Generate random value for field."""
        import random
        
        if field == "ProcessName":
            if benign:
                return random.choice(["svchost.exe", "explorer.exe", "chrome.exe", "notepad.exe"])
            return random.choice(["powershell.exe", "cmd.exe", "wmic.exe", "certutil.exe"])
        elif field == "CommandLine":
            if benign:
                return f"C:\\Windows\\System32\\{random.choice(['svchost.exe', 'explorer.exe'])}"
            return f"powershell.exe -enc {self._random_base64()}"
        elif field in ["SourceIp", "DestIp"]:
            return f"{random.randint(1,254)}.{random.randint(1,254)}.{random.randint(1,254)}.{random.randint(1,254)}"
        elif field == "DestPort":
            if benign:
                return random.choice([80, 443, 53])
            return random.choice([4444, 8080, 1337, 31337])
        elif field == "User" or field == "TargetUser":
            return random.choice(["SYSTEM", "admin", "user1", "Administrator"])
        elif field == "ParentProcessName":
            return random.choice(["explorer.exe", "services.exe", "cmd.exe"])
        else:
            return f"value_{random.randint(1000, 9999)}"
    
    def _random_base64(self) -> str:
        """Generate random base64-like string."""
        import random
        import string
        chars = string.ascii_letters + string.digits + "+/"
        return "".join(random.choice(chars) for _ in range(32)) + "=="
    
    def _format_event_input(self, event: Dict) -> str:
        """Format event as input text."""
        parts = ["<EVENT>"]
        for k, v in event.items():
            parts.append(f"{k.lower()}={v}")
        parts.append("</EVENT>")
        parts.append("\nAnalyze this security event for threats:")
        return " ".join(parts)
    
    def _format_detection_output(
        self, is_alert: bool, severity: str, 
        confidence: float, techniques: List, event: Dict
    ) -> str:
        """Format detection output text."""
        if not is_alert:
            return f"<ALERT>is_alert=false severity={severity} confidence={confidence:.2f}</ALERT>\nNo malicious activity detected. Normal system activity."
        
        technique_str = ", ".join([t[0] for t in techniques])
        description = f"Suspicious {event.get('ProcessName', 'activity')} detected"
        
        return f"<ALERT>is_alert=true severity={severity} confidence={confidence:.2f} techniques=[{technique_str}]</ALERT>\n{description}"


def create_detection_slm(
    vocab_size: int = 32000,
    pretrained_path: Optional[str] = None,
) -> Tuple[DetectionSLM, DetectionTokenizer]:
    """Factory function to create Detection SLM with tokenizer."""
    
    # Create tokenizer
    tokenizer_config = TokenizerConfig(
        vocab_size=vocab_size,
        agent_type="detection",
    )
    tokenizer = DetectionTokenizer(tokenizer_config)
    
    # Create model config
    model_config = DetectionSLMConfig(
        vocab_size=tokenizer.vocab_size,
        agent_type="detection",
    )
    
    # Create or load model
    if pretrained_path:
        model = DetectionSLM.from_pretrained(pretrained_path)
    else:
        model = DetectionSLM(model_config)
    
    return model, tokenizer


# Training script
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train Detection Agent SLM")
    parser.add_argument("--output_dir", default="./detection_slm_output")
    parser.add_argument("--num_samples", type=int, default=10000)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()
    
    print("Creating Detection SLM...")
    model, tokenizer = create_detection_slm()
    
    print(f"Model parameters: {model.get_num_params():,}")
    
    print("Generating training data...")
    generator = DetectionDataGenerator()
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
        agent_type="detection",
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
