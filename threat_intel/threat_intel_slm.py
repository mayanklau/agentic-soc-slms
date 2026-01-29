"""
Threat Intelligence Agent SLM
=============================
Specialized Small Language Model for threat intelligence analysis and IOC correlation.

Capabilities:
- IOC enrichment and correlation
- Threat actor attribution
- Campaign identification
- TTP mapping to MITRE ATT&CK
- Intelligence report generation
- Confidence scoring for intel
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
class ThreatIntelSLMConfig(SLMConfig):
    """Configuration for Threat Intelligence Agent SLM."""
    
    agent_type: str = "threat_intel"
    
    # TI-specific architecture
    use_classification_head: bool = True
    num_security_labels: int = 64  # IOC types, malware families
    
    # Attribution heads
    use_actor_head: bool = True
    num_threat_actors: int = 128
    
    # Campaign detection
    use_campaign_head: bool = True
    num_campaigns: int = 64
    
    # Confidence scoring
    use_confidence_head: bool = True
    
    # TTP extraction
    use_ttp_head: bool = True
    num_tactics: int = 14  # MITRE tactics
    num_techniques: int = 256
    
    # IOC relationship modeling
    use_relation_head: bool = True
    num_relation_types: int = 16
    
    # Model size
    hidden_size: int = 768
    num_hidden_layers: int = 10
    num_attention_heads: int = 12
    intermediate_size: int = 3072
    max_position_embeddings: int = 4096  # Longer for intel reports


class ThreatIntelTokenizer(SecurityTokenizerBase):
    """Tokenizer specialized for threat intelligence."""
    
    THREAT_INTEL_VOCAB = [
        # IOC types
        "ioc_ip", "ioc_domain", "ioc_url", "ioc_hash", "ioc_email",
        "ioc_file", "ioc_registry", "ioc_mutex", "ioc_certificate",
        
        # Malware types
        "ransomware", "trojan", "rat", "backdoor", "rootkit",
        "wiper", "loader", "dropper", "downloader", "botnet",
        "cryptominer", "infostealer", "keylogger", "webshell",
        
        # Threat actor types
        "apt_group", "criminal_group", "hacktivist", "insider",
        "nation_state", "cybercriminal", "unknown_actor",
        
        # Known APT groups (subset)
        "apt28", "apt29", "apt41", "lazarus", "carbanak",
        "fin7", "cobalt_group", "turla", "sandworm", "kimsuky",
        "muddywater", "charming_kitten", "equation_group",
        
        # Campaign indicators
        "campaign_id", "campaign_name", "campaign_start", "campaign_end",
        "targeted_sector", "targeted_region", "attack_vector",
        
        # MITRE Tactics
        "ta0001", "ta0002", "ta0003", "ta0004", "ta0005",
        "ta0006", "ta0007", "ta0008", "ta0009", "ta0010",
        "ta0011", "ta0040", "ta0042", "ta0043",
        
        # Intelligence sources
        "osint", "humint", "sigint", "techint", "vendor_intel",
        "community_intel", "internal_intel", "dark_web",
        
        # Confidence levels
        "high_confidence", "medium_confidence", "low_confidence",
        "confirmed", "probable", "possible", "suspected",
        
        # Relationship types
        "related_to", "used_by", "targets", "distributes",
        "downloads", "communicates_with", "dropped_by", "exploits",
        
        # TLP classifications
        "tlp_red", "tlp_amber", "tlp_green", "tlp_white",
        
        # STIX/TAXII fields
        "stix_indicator", "stix_malware", "stix_threat_actor",
        "stix_campaign", "stix_attack_pattern", "stix_tool",
        
        # Sectors
        "financial", "healthcare", "government", "defense",
        "technology", "energy", "telecommunications", "manufacturing",
        "retail", "education", "media", "transportation",
        
        # Regions
        "north_america", "europe", "asia_pacific", "middle_east",
        "south_america", "africa", "eastern_europe", "western_europe",
    ]
    
    def __init__(self, config: Optional[TokenizerConfig] = None):
        if config is None:
            config = TokenizerConfig(agent_type="threat_intel")
        super().__init__(config)
        
        self._add_tokens(self.THREAT_INTEL_VOCAB)
        
        special = [
            "<IOC>", "</IOC>", "<ACTOR>", "</ACTOR>",
            "<CAMPAIGN>", "</CAMPAIGN>", "<TTP>", "</TTP>",
            "<RELATION>", "</RELATION>", "<INTEL>", "</INTEL>",
            "<MALWARE>", "</MALWARE>", "<REPORT>", "</REPORT>",
        ]
        self._add_tokens(special)
    
    def encode_ioc(self, ioc_type: str, ioc_value: str, context: Optional[Dict] = None) -> Dict[str, Any]:
        """Encode an IOC for analysis."""
        parts = [f"<IOC>type={ioc_type} value={ioc_value}"]
        
        if context:
            if "source" in context:
                parts.append(f"source={context['source']}")
            if "first_seen" in context:
                parts.append(f"first_seen={context['first_seen']}")
            if "tags" in context:
                parts.append(f"tags={','.join(context['tags'])}")
        
        parts.append("</IOC>")
        parts.append("\nAnalyze this IOC and provide threat intelligence:")
        
        return self.encode(" ".join(parts), return_security_type_ids=True)


class ActorAttributionHead(nn.Module):
    """Multi-label head for threat actor attribution."""
    
    def __init__(self, config: ThreatIntelSLMConfig):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, config.num_threat_actors)
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = hidden_states[:, 0]
        x = self.dropout(x)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        return self.classifier(x)


class CampaignDetectionHead(nn.Module):
    """Campaign identification and clustering head."""
    
    def __init__(self, config: ThreatIntelSLMConfig):
        super().__init__()
        self.projection = nn.Linear(config.hidden_size, config.hidden_size // 2)
        self.classifier = nn.Linear(config.hidden_size // 2, config.num_campaigns)
        self.embedding_head = nn.Linear(config.hidden_size // 2, 128)  # For clustering
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
    
    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = hidden_states[:, 0]
        x = F.gelu(self.projection(x))
        x = self.dropout(x)
        
        classification = self.classifier(x)
        embedding = self.embedding_head(x)
        
        return classification, F.normalize(embedding, dim=-1)


class TTPExtractionHead(nn.Module):
    """Extract MITRE ATT&CK TTPs."""
    
    def __init__(self, config: ThreatIntelSLMConfig):
        super().__init__()
        self.tactic_classifier = nn.Linear(config.hidden_size, config.num_tactics)
        self.technique_classifier = nn.Linear(config.hidden_size, config.num_techniques)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
    
    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = hidden_states[:, 0]
        x = self.dropout(x)
        
        tactic_logits = self.tactic_classifier(x)
        technique_logits = self.technique_classifier(x)
        
        return tactic_logits, technique_logits


class RelationExtractionHead(nn.Module):
    """Extract relationships between IOCs and entities."""
    
    def __init__(self, config: ThreatIntelSLMConfig):
        super().__init__()
        self.bilinear = nn.Bilinear(config.hidden_size, config.hidden_size, config.num_relation_types)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
    
    def forward(self, hidden_states: torch.Tensor, entity_positions: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Simple implementation: use CLS and mean pooled for relation
        cls_repr = hidden_states[:, 0]
        pooled = hidden_states.mean(dim=1)
        
        cls_repr = self.dropout(cls_repr)
        pooled = self.dropout(pooled)
        
        relation_logits = self.bilinear(cls_repr, pooled)
        return relation_logits


class ThreatIntelSLM(BaseSecuritySLM):
    """
    Threat Intelligence Agent Small Language Model.
    
    Specialized for:
    - IOC enrichment and correlation
    - Threat actor attribution
    - Campaign identification
    - TTP extraction (MITRE ATT&CK)
    - Intelligence confidence scoring
    - Relationship extraction
    """
    
    def __init__(self, config: ThreatIntelSLMConfig):
        super().__init__(config)
        self.config = config
        
        # TI-specific heads
        if config.use_actor_head:
            self.actor_head = ActorAttributionHead(config)
        
        if config.use_campaign_head:
            self.campaign_head = CampaignDetectionHead(config)
        
        if config.use_ttp_head:
            self.ttp_head = TTPExtractionHead(config)
        
        if config.use_relation_head:
            self.relation_head = RelationExtractionHead(config)
        
        if config.use_confidence_head:
            self.confidence_dense = nn.Linear(config.hidden_size, config.hidden_size // 2)
            self.confidence_out = nn.Linear(config.hidden_size // 2, 1)
        
        self.apply(self._init_weights)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        security_type_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        actor_labels: Optional[torch.Tensor] = None,
        campaign_labels: Optional[torch.Tensor] = None,
        tactic_labels: Optional[torch.Tensor] = None,
        technique_labels: Optional[torch.Tensor] = None,
        relation_labels: Optional[torch.Tensor] = None,
        confidence_labels: Optional[torch.Tensor] = None,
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
        
        # Actor attribution
        if self.config.use_actor_head:
            actor_logits = self.actor_head(hidden_states)
            outputs["actor_logits"] = actor_logits
            
            if actor_labels is not None:
                actor_loss = F.binary_cross_entropy_with_logits(actor_logits, actor_labels.float())
                outputs["actor_loss"] = actor_loss
                outputs["loss"] = outputs.get("loss", torch.tensor(0.0)) + 0.3 * actor_loss
        
        # Campaign detection
        if self.config.use_campaign_head:
            campaign_logits, campaign_embedding = self.campaign_head(hidden_states)
            outputs["campaign_logits"] = campaign_logits
            outputs["campaign_embedding"] = campaign_embedding
            
            if campaign_labels is not None:
                campaign_loss = F.cross_entropy(campaign_logits, campaign_labels)
                outputs["campaign_loss"] = campaign_loss
                outputs["loss"] = outputs.get("loss", torch.tensor(0.0)) + 0.25 * campaign_loss
        
        # TTP extraction
        if self.config.use_ttp_head:
            tactic_logits, technique_logits = self.ttp_head(hidden_states)
            outputs["tactic_logits"] = tactic_logits
            outputs["technique_logits"] = technique_logits
            
            if tactic_labels is not None:
                tactic_loss = F.binary_cross_entropy_with_logits(tactic_logits, tactic_labels.float())
                outputs["tactic_loss"] = tactic_loss
                outputs["loss"] = outputs.get("loss", torch.tensor(0.0)) + 0.2 * tactic_loss
            
            if technique_labels is not None:
                technique_loss = F.binary_cross_entropy_with_logits(technique_logits, technique_labels.float())
                outputs["technique_loss"] = technique_loss
                outputs["loss"] = outputs.get("loss", torch.tensor(0.0)) + 0.2 * technique_loss
        
        # Relation extraction
        if self.config.use_relation_head:
            relation_logits = self.relation_head(hidden_states)
            outputs["relation_logits"] = relation_logits
            
            if relation_labels is not None:
                relation_loss = F.cross_entropy(relation_logits, relation_labels)
                outputs["relation_loss"] = relation_loss
                outputs["loss"] = outputs.get("loss", torch.tensor(0.0)) + 0.15 * relation_loss
        
        # Confidence scoring
        if self.config.use_confidence_head:
            conf_hidden = F.gelu(self.confidence_dense(hidden_states[:, 0]))
            confidence = torch.sigmoid(self.confidence_out(conf_hidden))
            outputs["confidence"] = confidence
            
            if confidence_labels is not None:
                conf_loss = F.mse_loss(confidence.squeeze(), confidence_labels.float())
                outputs["confidence_loss"] = conf_loss
                outputs["loss"] = outputs.get("loss", torch.tensor(0.0)) + 0.1 * conf_loss
        
        return outputs
    
    def analyze_ioc(
        self,
        ioc_type: str,
        ioc_value: str,
        tokenizer: ThreatIntelTokenizer,
        context: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """
        Analyze an IOC and return threat intelligence.
        
        Returns:
        - attributed_actors: List of potential threat actors
        - campaigns: List of related campaigns
        - tactics: List of MITRE tactics
        - techniques: List of MITRE techniques
        - confidence: Overall confidence score
        - relationships: Extracted relationships
        - summary: Generated intel summary
        """
        self.eval()
        
        encoded = tokenizer.encode_ioc(ioc_type, ioc_value, context)
        input_ids = torch.tensor([encoded["input_ids"]], device=next(self.parameters()).device)
        attention_mask = torch.tensor([encoded["attention_mask"]], device=input_ids.device)
        
        with torch.no_grad():
            outputs = self.forward(input_ids=input_ids, attention_mask=attention_mask)
        
        result = {
            "ioc_type": ioc_type,
            "ioc_value": ioc_value,
        }
        
        # Threat actors
        if "actor_logits" in outputs:
            actor_probs = torch.sigmoid(outputs["actor_logits"])
            top_actors = (actor_probs > 0.3).squeeze().nonzero().flatten().tolist()
            result["attributed_actors"] = self._map_actor_ids(top_actors)
        
        # Campaigns
        if "campaign_logits" in outputs:
            campaign_idx = outputs["campaign_logits"].argmax(dim=-1).item()
            campaign_conf = F.softmax(outputs["campaign_logits"], dim=-1).max().item()
            result["campaign"] = {"id": campaign_idx, "confidence": campaign_conf}
            result["campaign_embedding"] = outputs["campaign_embedding"][0].tolist()
        
        # TTPs
        if "tactic_logits" in outputs:
            tactic_probs = torch.sigmoid(outputs["tactic_logits"])
            tactics = (tactic_probs > 0.3).squeeze().nonzero().flatten().tolist()
            result["tactics"] = [f"TA{1000 + t:04d}" for t in tactics]
        
        if "technique_logits" in outputs:
            technique_probs = torch.sigmoid(outputs["technique_logits"])
            techniques = (technique_probs > 0.3).squeeze().nonzero().flatten().tolist()
            result["techniques"] = [f"T{1000 + t}" for t in techniques]
        
        # Confidence
        if "confidence" in outputs:
            result["confidence"] = outputs["confidence"].item()
        
        # Relations
        if "relation_logits" in outputs:
            rel_idx = outputs["relation_logits"].argmax(dim=-1).item()
            rel_types = ["related_to", "used_by", "targets", "distributes", "downloads", 
                        "communicates_with", "dropped_by", "exploits", "variant_of",
                        "similar_to", "attributed_to", "part_of", "indicates", 
                        "mitigates", "located_at", "unknown"]
            result["primary_relation"] = rel_types[min(rel_idx, len(rel_types)-1)]
        
        # Generate summary
        result["summary"] = self._generate_intel_summary(result)
        
        return result
    
    def _map_actor_ids(self, actor_ids: List[int]) -> List[Dict[str, Any]]:
        """Map actor IDs to known threat actors."""
        known_actors = [
            "APT28", "APT29", "APT41", "Lazarus", "Carbanak",
            "FIN7", "Cobalt Group", "Turla", "Sandworm", "Kimsuky",
            "MuddyWater", "Charming Kitten", "Equation Group", "DarkHotel",
            "Winnti", "OceanLotus", "Silence", "TA505", "Emotet Gang",
        ]
        return [{"id": aid, "name": known_actors[aid % len(known_actors)]} for aid in actor_ids[:5]]
    
    def _generate_intel_summary(self, result: Dict) -> str:
        """Generate human-readable intel summary."""
        parts = []
        
        if result.get("attributed_actors"):
            actors = ", ".join([a["name"] for a in result["attributed_actors"][:3]])
            parts.append(f"Potentially attributed to: {actors}")
        
        if result.get("tactics"):
            parts.append(f"Associated tactics: {', '.join(result['tactics'][:5])}")
        
        if result.get("techniques"):
            parts.append(f"Associated techniques: {', '.join(result['techniques'][:5])}")
        
        if result.get("confidence"):
            conf_level = "high" if result["confidence"] > 0.7 else "medium" if result["confidence"] > 0.4 else "low"
            parts.append(f"Confidence: {conf_level} ({result['confidence']:.2f})")
        
        return " | ".join(parts) if parts else "Insufficient intelligence data"


class ThreatIntelDataGenerator(SyntheticDataGenerator):
    """Generate synthetic threat intelligence training data."""
    
    IOC_TEMPLATES = [
        {"type": "ip", "malicious_prob": 0.6, "actor_likelihood": 0.4},
        {"type": "domain", "malicious_prob": 0.5, "actor_likelihood": 0.5},
        {"type": "hash", "malicious_prob": 0.7, "actor_likelihood": 0.6},
        {"type": "url", "malicious_prob": 0.65, "actor_likelihood": 0.3},
        {"type": "email", "malicious_prob": 0.4, "actor_likelihood": 0.2},
    ]
    
    THREAT_ACTORS = [
        {"name": "APT28", "ttps": [0, 1, 5, 10], "sectors": ["government", "defense"]},
        {"name": "APT29", "ttps": [0, 2, 6, 11], "sectors": ["government", "technology"]},
        {"name": "Lazarus", "ttps": [1, 3, 7, 12], "sectors": ["financial", "technology"]},
        {"name": "FIN7", "ttps": [0, 4, 8, 13], "sectors": ["retail", "hospitality"]},
        {"name": "Carbanak", "ttps": [2, 4, 9, 14], "sectors": ["financial"]},
    ]
    
    def generate(self, num_samples: int) -> List[Dict[str, Any]]:
        """Generate threat intel training samples."""
        import random
        
        samples = []
        
        for _ in range(num_samples):
            template = random.choice(self.IOC_TEMPLATES)
            
            # Generate IOC
            ioc_value = self._generate_ioc_value(template["type"])
            is_malicious = random.random() < template["malicious_prob"]
            
            # Attribution
            actor_labels = [0] * len(self.THREAT_ACTORS)
            tactics = []
            techniques = []
            
            if is_malicious and random.random() < template["actor_likelihood"]:
                actor_idx = random.randint(0, len(self.THREAT_ACTORS) - 1)
                actor_labels[actor_idx] = 1
                actor = self.THREAT_ACTORS[actor_idx]
                tactics = actor["ttps"][:2]
                techniques = [t * 10 + random.randint(0, 9) for t in actor["ttps"]]
            
            # Confidence
            confidence = random.uniform(0.7, 0.95) if is_malicious else random.uniform(0.1, 0.4)
            
            # Generate text
            input_text = f"<IOC>type={template['type']} value={ioc_value}</IOC>\nAnalyze this IOC:"
            output_text = self._format_output(is_malicious, actor_labels, tactics, techniques, confidence)
            
            samples.append({
                "input": input_text,
                "output": output_text,
                "actor_labels": actor_labels,
                "tactic_labels": [1 if i in tactics else 0 for i in range(14)],
                "technique_labels": [1 if i in techniques else 0 for i in range(256)],
                "confidence_label": confidence,
                "classification_label": 1 if is_malicious else 0,
            })
        
        return samples
    
    def _generate_ioc_value(self, ioc_type: str) -> str:
        """Generate synthetic IOC value."""
        import random
        import string
        
        if ioc_type == "ip":
            return f"{random.randint(1,254)}.{random.randint(1,254)}.{random.randint(1,254)}.{random.randint(1,254)}"
        elif ioc_type == "domain":
            chars = string.ascii_lowercase
            return f"{''.join(random.choice(chars) for _ in range(8))}.{random.choice(['com', 'net', 'org', 'ru', 'cn'])}"
        elif ioc_type == "hash":
            return ''.join(random.choice(string.hexdigits.lower()) for _ in range(64))
        elif ioc_type == "url":
            domain = self._generate_ioc_value("domain")
            path = ''.join(random.choice(string.ascii_lowercase) for _ in range(6))
            return f"http://{domain}/{path}"
        elif ioc_type == "email":
            user = ''.join(random.choice(string.ascii_lowercase) for _ in range(6))
            domain = self._generate_ioc_value("domain")
            return f"{user}@{domain}"
        return "unknown"
    
    def _format_output(self, is_malicious: bool, actors: List, tactics: List, techniques: List, confidence: float) -> str:
        """Format intel output."""
        if not is_malicious:
            return f"<INTEL>malicious=false confidence={confidence:.2f}</INTEL>\nNo threat intelligence found for this indicator."
        
        actor_str = ",".join([self.THREAT_ACTORS[i]["name"] for i, v in enumerate(actors) if v])
        tactic_str = ",".join([f"TA{1000+t:04d}" for t in tactics])
        tech_str = ",".join([f"T{1000+t}" for t in techniques[:5]])
        
        return f"<INTEL>malicious=true actors=[{actor_str}] tactics=[{tactic_str}] techniques=[{tech_str}] confidence={confidence:.2f}</INTEL>"


def create_threat_intel_slm(
    vocab_size: int = 32000,
    pretrained_path: Optional[str] = None,
) -> Tuple[ThreatIntelSLM, ThreatIntelTokenizer]:
    """Factory function to create Threat Intel SLM with tokenizer."""
    
    tokenizer_config = TokenizerConfig(vocab_size=vocab_size, agent_type="threat_intel")
    tokenizer = ThreatIntelTokenizer(tokenizer_config)
    
    model_config = ThreatIntelSLMConfig(vocab_size=tokenizer.vocab_size)
    
    if pretrained_path:
        model = ThreatIntelSLM.from_pretrained(pretrained_path)
    else:
        model = ThreatIntelSLM(model_config)
    
    return model, tokenizer


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train Threat Intel Agent SLM")
    parser.add_argument("--output_dir", default="./threat_intel_slm_output")
    parser.add_argument("--num_samples", type=int, default=10000)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()
    
    print("Creating Threat Intel SLM...")
    model, tokenizer = create_threat_intel_slm()
    print(f"Model parameters: {model.get_num_params():,}")
    
    print("Generating training data...")
    generator = ThreatIntelDataGenerator()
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
        agent_type="threat_intel",
    )
    
    trainer = BaseTrainer(
        model=model, tokenizer=tokenizer, config=config,
        train_dataset=train_dataset, eval_dataset=eval_dataset,
    )
    
    history = trainer.train()
    print(f"Training complete. Final loss: {history['train_loss'][-1]:.4f}")
