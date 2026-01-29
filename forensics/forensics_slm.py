"""
Forensics Agent SLM - Evidence Collection, Chain of Custody, Artifact Analysis

This SLM specializes in:
- Digital forensics artifact identification and analysis
- Evidence collection procedure guidance
- Chain of custody management
- Memory and disk artifact parsing
- Timeline reconstruction from forensic artifacts
- Malware artifact identification
- Registry and file system analysis
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
import json
import random
from datetime import datetime, timedelta
import hashlib
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shared.base_model import BaseSecuritySLM, SLMConfig
from shared.tokenizer_base import SecurityTokenizerBase, TokenizerConfig
from shared.training_base import BaseTrainer, TrainingConfig, SyntheticDataGenerator


# =============================================================================
# Forensics-Specific Configuration
# =============================================================================

@dataclass
class ForensicsConfig(SLMConfig):
    """Configuration for Forensics SLM"""
    hidden_size: int = 640
    num_layers: int = 9
    num_attention_heads: int = 10
    intermediate_size: int = 2560
    max_position_embeddings: int = 4096  # Longer context for detailed artifacts
    
    # Forensics-specific
    num_artifact_types: int = 64  # Types of forensic artifacts
    num_evidence_categories: int = 32  # Evidence classification
    num_analysis_types: int = 24  # Types of analysis
    num_os_types: int = 8  # Operating system types
    max_timeline_events: int = 256  # Timeline reconstruction
    
    # Evidence handling
    integrity_embedding_dim: int = 64  # For hash verification
    custody_stages: int = 8  # Chain of custody stages
    
    def __post_init__(self):
        super().__post_init__()
        self.model_type = "forensics_slm"


# =============================================================================
# Forensics-Specific Attention Heads
# =============================================================================

class ArtifactClassificationHead(nn.Module):
    """Classifies forensic artifact types"""
    
    def __init__(self, config: ForensicsConfig):
        super().__init__()
        self.config = config
        
        # Artifact type categories
        self.artifact_categories = [
            "file_system", "registry", "memory", "network", "process",
            "user_activity", "system_logs", "browser", "email", "database",
            "encryption", "malware", "persistence", "execution", "credential",
            "timeline"
        ]
        
        self.category_classifier = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.LayerNorm(config.hidden_size),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(config.hidden_size, len(self.artifact_categories))
        )
        
        # Specific artifact type within category
        self.artifact_type_classifier = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.GELU(),
            nn.Linear(config.hidden_size // 2, config.num_artifact_types)
        )
        
        # Forensic value assessment (how useful for investigation)
        self.forensic_value = nn.Sequential(
            nn.Linear(config.hidden_size, 128),
            nn.GELU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        # Pool to get artifact representation
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        else:
            pooled = hidden_states.mean(dim=1)
        
        return {
            "category_logits": self.category_classifier(pooled),
            "artifact_type_logits": self.artifact_type_classifier(pooled),
            "forensic_value": self.forensic_value(pooled).squeeze(-1)
        }


class ChainOfCustodyHead(nn.Module):
    """Manages evidence chain of custody tracking"""
    
    def __init__(self, config: ForensicsConfig):
        super().__init__()
        self.config = config
        
        # Custody stages
        self.custody_stages = [
            "identification", "collection", "preservation", "packaging",
            "transport", "storage", "analysis", "presentation"
        ]
        
        # Stage classification
        self.stage_classifier = nn.Sequential(
            nn.Linear(config.hidden_size, 256),
            nn.GELU(),
            nn.Linear(256, len(self.custody_stages))
        )
        
        # Integrity verification
        self.integrity_verifier = nn.Sequential(
            nn.Linear(config.hidden_size, config.integrity_embedding_dim),
            nn.GELU(),
            nn.Linear(config.integrity_embedding_dim, 3)  # verified, suspect, unknown
        )
        
        # Handler verification (who touched the evidence)
        self.handler_embedding = nn.Linear(config.hidden_size, 128)
        
        # Timestamp validation
        self.timestamp_validator = nn.Sequential(
            nn.Linear(config.hidden_size, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        # Documentation completeness
        self.documentation_score = nn.Sequential(
            nn.Linear(config.hidden_size, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        else:
            pooled = hidden_states.mean(dim=1)
        
        return {
            "custody_stage_logits": self.stage_classifier(pooled),
            "integrity_status": self.integrity_verifier(pooled),
            "handler_embedding": self.handler_embedding(pooled),
            "timestamp_valid": self.timestamp_validator(pooled).squeeze(-1),
            "documentation_complete": self.documentation_score(pooled).squeeze(-1)
        }


class ArtifactAnalysisHead(nn.Module):
    """Analyzes forensic artifacts for evidence extraction"""
    
    def __init__(self, config: ForensicsConfig):
        super().__init__()
        self.config = config
        
        # Analysis types
        self.analysis_types = [
            "static_file", "dynamic_behavior", "memory_forensics",
            "registry_analysis", "log_analysis", "network_forensics",
            "timeline_reconstruction", "malware_analysis", "data_recovery",
            "encryption_analysis", "steganography", "anti_forensics_detection"
        ]
        
        # Analysis type classifier
        self.analysis_classifier = nn.Sequential(
            nn.Linear(config.hidden_size, 256),
            nn.GELU(),
            nn.Linear(256, len(self.analysis_types))
        )
        
        # Evidence extraction confidence
        self.extraction_confidence = nn.Sequential(
            nn.Linear(config.hidden_size, 128),
            nn.GELU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
        # Indicator extraction (multi-label)
        self.indicator_extractor = nn.Sequential(
            nn.Linear(config.hidden_size, 256),
            nn.GELU(),
            nn.Linear(256, 32)  # 32 indicator types
        )
        
        # OS-specific analysis
        self.os_classifier = nn.Sequential(
            nn.Linear(config.hidden_size, 64),
            nn.GELU(),
            nn.Linear(64, config.num_os_types)
        )
        
        # Relevance to case
        self.case_relevance = nn.Sequential(
            nn.Linear(config.hidden_size, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        else:
            pooled = hidden_states.mean(dim=1)
        
        return {
            "analysis_type_logits": self.analysis_classifier(pooled),
            "extraction_confidence": self.extraction_confidence(pooled).squeeze(-1),
            "indicator_logits": self.indicator_extractor(pooled),
            "os_logits": self.os_classifier(pooled),
            "case_relevance": self.case_relevance(pooled).squeeze(-1)
        }


class TimelineReconstructionHead(nn.Module):
    """Reconstructs event timelines from forensic artifacts"""
    
    def __init__(self, config: ForensicsConfig):
        super().__init__()
        self.config = config
        
        # Event type classification
        self.event_classifier = nn.Sequential(
            nn.Linear(config.hidden_size, 256),
            nn.GELU(),
            nn.Linear(256, 32)  # 32 event types
        )
        
        # Temporal ordering
        self.temporal_encoder = nn.Sequential(
            nn.Linear(config.hidden_size, 128),
            nn.GELU(),
            nn.Linear(128, 64)
        )
        
        # Event significance
        self.significance_scorer = nn.Sequential(
            nn.Linear(config.hidden_size, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        # Causality detection (does this event cause another)
        self.causality_detector = nn.Sequential(
            nn.Linear(config.hidden_size * 2, 128),
            nn.GELU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
        # Gap detection (missing events)
        self.gap_detector = nn.Sequential(
            nn.Linear(config.hidden_size, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        else:
            pooled = hidden_states.mean(dim=1)
        
        # Per-token event classification for sequence
        event_logits = self.event_classifier(hidden_states)
        
        return {
            "event_type_logits": event_logits,
            "temporal_embedding": self.temporal_encoder(pooled),
            "event_significance": self.significance_scorer(hidden_states).squeeze(-1),
            "gap_probability": self.gap_detector(pooled).squeeze(-1)
        }


# =============================================================================
# Forensics Tokenizer
# =============================================================================

class ForensicsTokenizer(SecurityTokenizerBase):
    """Tokenizer specialized for digital forensics"""
    
    def __init__(self, config: Optional[TokenizerConfig] = None):
        super().__init__(config)
        self._add_forensics_vocabulary()
    
    def _add_forensics_vocabulary(self):
        """Add forensics-specific tokens"""
        
        forensics_vocab = {
            # Artifact types
            "[ARTIFACT_MFT]": len(self.vocab),
            "[ARTIFACT_REGISTRY]": len(self.vocab) + 1,
            "[ARTIFACT_PREFETCH]": len(self.vocab) + 2,
            "[ARTIFACT_SHIMCACHE]": len(self.vocab) + 3,
            "[ARTIFACT_AMCACHE]": len(self.vocab) + 4,
            "[ARTIFACT_USERASSIST]": len(self.vocab) + 5,
            "[ARTIFACT_SHELLBAG]": len(self.vocab) + 6,
            "[ARTIFACT_JUMPLIST]": len(self.vocab) + 7,
            "[ARTIFACT_LNK]": len(self.vocab) + 8,
            "[ARTIFACT_EVTX]": len(self.vocab) + 9,
            "[ARTIFACT_MEMORY_DUMP]": len(self.vocab) + 10,
            "[ARTIFACT_PCAP]": len(self.vocab) + 11,
            "[ARTIFACT_BROWSER_HISTORY]": len(self.vocab) + 12,
            "[ARTIFACT_BROWSER_CACHE]": len(self.vocab) + 13,
            "[ARTIFACT_PAGEFILE]": len(self.vocab) + 14,
            "[ARTIFACT_HIBERFIL]": len(self.vocab) + 15,
            "[ARTIFACT_NTFS_JOURNAL]": len(self.vocab) + 16,
            "[ARTIFACT_VOLUME_SHADOW]": len(self.vocab) + 17,
            "[ARTIFACT_RECYCLE_BIN]": len(self.vocab) + 18,
            "[ARTIFACT_SCHEDULED_TASK]": len(self.vocab) + 19,
            
            # Evidence handling
            "[CUSTODY_IDENTIFIED]": len(self.vocab) + 20,
            "[CUSTODY_COLLECTED]": len(self.vocab) + 21,
            "[CUSTODY_PRESERVED]": len(self.vocab) + 22,
            "[CUSTODY_ANALYZED]": len(self.vocab) + 23,
            "[CUSTODY_DOCUMENTED]": len(self.vocab) + 24,
            "[INTEGRITY_VERIFIED]": len(self.vocab) + 25,
            "[INTEGRITY_SUSPECT]": len(self.vocab) + 26,
            "[HASH_MATCH]": len(self.vocab) + 27,
            "[HASH_MISMATCH]": len(self.vocab) + 28,
            
            # Analysis types
            "[ANALYSIS_STATIC]": len(self.vocab) + 29,
            "[ANALYSIS_DYNAMIC]": len(self.vocab) + 30,
            "[ANALYSIS_MEMORY]": len(self.vocab) + 31,
            "[ANALYSIS_NETWORK]": len(self.vocab) + 32,
            "[ANALYSIS_TIMELINE]": len(self.vocab) + 33,
            "[ANALYSIS_MALWARE]": len(self.vocab) + 34,
            "[ANALYSIS_RECOVERY]": len(self.vocab) + 35,
            
            # Operating systems
            "[OS_WINDOWS]": len(self.vocab) + 36,
            "[OS_LINUX]": len(self.vocab) + 37,
            "[OS_MACOS]": len(self.vocab) + 38,
            "[OS_ANDROID]": len(self.vocab) + 39,
            "[OS_IOS]": len(self.vocab) + 40,
            
            # File systems
            "[FS_NTFS]": len(self.vocab) + 41,
            "[FS_EXT4]": len(self.vocab) + 42,
            "[FS_APFS]": len(self.vocab) + 43,
            "[FS_FAT32]": len(self.vocab) + 44,
            "[FS_EXFAT]": len(self.vocab) + 45,
            
            # Memory artifacts
            "[MEM_PROCESS_LIST]": len(self.vocab) + 46,
            "[MEM_DLL_LIST]": len(self.vocab) + 47,
            "[MEM_HANDLE_TABLE]": len(self.vocab) + 48,
            "[MEM_NETWORK_CONN]": len(self.vocab) + 49,
            "[MEM_REGISTRY_HIVE]": len(self.vocab) + 50,
            "[MEM_VAD_TREE]": len(self.vocab) + 51,
            "[MEM_MALFIND]": len(self.vocab) + 52,
            "[MEM_SSDT]": len(self.vocab) + 53,
            "[MEM_CALLBACKS]": len(self.vocab) + 54,
            
            # Registry locations
            "[REG_RUN]": len(self.vocab) + 55,
            "[REG_RUNONCE]": len(self.vocab) + 56,
            "[REG_SERVICES]": len(self.vocab) + 57,
            "[REG_USERINIT]": len(self.vocab) + 58,
            "[REG_APPINIT]": len(self.vocab) + 59,
            "[REG_WINLOGON]": len(self.vocab) + 60,
            "[REG_SHELL]": len(self.vocab) + 61,
            "[REG_TASKS]": len(self.vocab) + 62,
            
            # Timeline events
            "[TIMELINE_CREATION]": len(self.vocab) + 63,
            "[TIMELINE_MODIFICATION]": len(self.vocab) + 64,
            "[TIMELINE_ACCESS]": len(self.vocab) + 65,
            "[TIMELINE_DELETION]": len(self.vocab) + 66,
            "[TIMELINE_EXECUTION]": len(self.vocab) + 67,
            "[TIMELINE_LOGIN]": len(self.vocab) + 68,
            "[TIMELINE_NETWORK]": len(self.vocab) + 69,
            
            # Anti-forensics indicators
            "[ANTIFORENSICS_TIMESTOMP]": len(self.vocab) + 70,
            "[ANTIFORENSICS_WIPED]": len(self.vocab) + 71,
            "[ANTIFORENSICS_ENCRYPTED]": len(self.vocab) + 72,
            "[ANTIFORENSICS_STEGANOGRAPHY]": len(self.vocab) + 73,
            "[ANTIFORENSICS_LOG_CLEARED]": len(self.vocab) + 74,
            "[ANTIFORENSICS_ARTIFACT_DELETED]": len(self.vocab) + 75,
            
            # Evidence significance
            "[EVIDENCE_CRITICAL]": len(self.vocab) + 76,
            "[EVIDENCE_HIGH]": len(self.vocab) + 77,
            "[EVIDENCE_MEDIUM]": len(self.vocab) + 78,
            "[EVIDENCE_LOW]": len(self.vocab) + 79,
            "[EVIDENCE_INFORMATIONAL]": len(self.vocab) + 80,
            
            # Forensic tools
            "[TOOL_VOLATILITY]": len(self.vocab) + 81,
            "[TOOL_AUTOPSY]": len(self.vocab) + 82,
            "[TOOL_FTK]": len(self.vocab) + 83,
            "[TOOL_ENCASE]": len(self.vocab) + 84,
            "[TOOL_SLEUTHKIT]": len(self.vocab) + 85,
            "[TOOL_PLASO]": len(self.vocab) + 86,
            "[TOOL_REGRIPPER]": len(self.vocab) + 87,
        }
        
        self.vocab.update(forensics_vocab)
        self.reverse_vocab = {v: k for k, v in self.vocab.items()}


# =============================================================================
# Forensics SLM Model
# =============================================================================

class ForensicsSLM(BaseSecuritySLM):
    """SLM specialized for digital forensics operations"""
    
    def __init__(self, config: ForensicsConfig):
        super().__init__(config)
        self.config = config
        
        # Forensics-specific heads
        self.artifact_head = ArtifactClassificationHead(config)
        self.custody_head = ChainOfCustodyHead(config)
        self.analysis_head = ArtifactAnalysisHead(config)
        self.timeline_head = TimelineReconstructionHead(config)
        
        # Artifact type mappings
        self.artifact_types = [
            "mft_entry", "registry_key", "prefetch_file", "shimcache_entry",
            "amcache_entry", "userassist_entry", "shellbag", "jumplist",
            "lnk_file", "event_log", "memory_dump", "pcap_capture",
            "browser_history", "browser_cache", "pagefile", "hiberfil",
            "usn_journal", "volume_shadow", "recycle_bin", "scheduled_task",
            "dll_file", "executable", "script_file", "document",
            "archive", "email", "database", "image_file",
            "video_file", "audio_file", "encrypted_container", "memory_image",
            "process_dump", "network_capture", "registry_hive", "log_file",
            "config_file", "certificate", "key_file", "browser_artifact",
            "cloud_artifact", "mobile_artifact", "iot_artifact", "vm_artifact",
            "container_artifact", "backup_file", "swap_file", "temp_file",
            "deleted_file", "carved_file", "slack_space", "alternate_stream",
            "timestamp_artifact", "metadata_artifact", "hash_artifact", "signature_artifact",
            "infection_artifact", "persistence_artifact", "lateral_artifact", "exfil_artifact",
            "staging_artifact", "c2_artifact", "impact_artifact", "cleanup_artifact"
        ]
        
        self.os_types = [
            "windows_10", "windows_11", "windows_server",
            "linux_ubuntu", "linux_centos", "linux_other",
            "macos", "other"
        ]
        
        self.indicator_types = [
            "file_hash", "file_path", "file_name", "file_size",
            "timestamp_created", "timestamp_modified", "timestamp_accessed",
            "registry_key", "registry_value", "process_name", "process_path",
            "pid", "ppid", "command_line", "user_sid", "user_name",
            "ip_address", "domain_name", "url", "port_number",
            "mac_address", "email_address", "mutex_name", "service_name",
            "scheduled_task", "dll_name", "api_call", "certificate_hash",
            "digital_signature", "pe_section", "import_hash", "string_artifact"
        ]
        
        self.init_weights()
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        artifact_labels: Optional[torch.Tensor] = None,
        custody_labels: Optional[Dict[str, torch.Tensor]] = None,
        analysis_labels: Optional[Dict[str, torch.Tensor]] = None,
        return_dict: bool = True
    ) -> Dict[str, torch.Tensor]:
        # Get base model outputs
        outputs = super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            return_dict=True
        )
        
        hidden_states = outputs.get("hidden_states", outputs.get("last_hidden_state"))
        
        # Get forensics-specific outputs
        artifact_outputs = self.artifact_head(hidden_states, attention_mask)
        custody_outputs = self.custody_head(hidden_states, attention_mask)
        analysis_outputs = self.analysis_head(hidden_states, attention_mask)
        timeline_outputs = self.timeline_head(hidden_states, attention_mask)
        
        outputs.update({
            "artifact_outputs": artifact_outputs,
            "custody_outputs": custody_outputs,
            "analysis_outputs": analysis_outputs,
            "timeline_outputs": timeline_outputs
        })
        
        # Calculate forensics-specific losses
        total_aux_loss = 0.0
        
        if artifact_labels is not None:
            artifact_loss = F.cross_entropy(
                artifact_outputs["artifact_type_logits"],
                artifact_labels
            )
            total_aux_loss += 0.3 * artifact_loss
            outputs["artifact_loss"] = artifact_loss
        
        if custody_labels is not None:
            if "stage" in custody_labels:
                custody_loss = F.cross_entropy(
                    custody_outputs["custody_stage_logits"],
                    custody_labels["stage"]
                )
                total_aux_loss += 0.2 * custody_loss
                outputs["custody_loss"] = custody_loss
            
            if "integrity" in custody_labels:
                integrity_loss = F.cross_entropy(
                    custody_outputs["integrity_status"],
                    custody_labels["integrity"]
                )
                total_aux_loss += 0.2 * integrity_loss
                outputs["integrity_loss"] = integrity_loss
        
        if analysis_labels is not None:
            if "type" in analysis_labels:
                analysis_loss = F.cross_entropy(
                    analysis_outputs["analysis_type_logits"],
                    analysis_labels["type"]
                )
                total_aux_loss += 0.2 * analysis_loss
                outputs["analysis_loss"] = analysis_loss
            
            if "indicators" in analysis_labels:
                indicator_loss = F.binary_cross_entropy_with_logits(
                    analysis_outputs["indicator_logits"],
                    analysis_labels["indicators"]
                )
                total_aux_loss += 0.1 * indicator_loss
                outputs["indicator_loss"] = indicator_loss
        
        if total_aux_loss > 0:
            outputs["loss"] = outputs.get("loss", 0.0) + total_aux_loss
        
        return outputs
    
    def analyze_artifact(
        self,
        artifact_data: str,
        artifact_type: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Analyze a forensic artifact"""
        
        # Build analysis prompt
        prompt = f"[ANALYSIS_START] {artifact_data}"
        if artifact_type:
            prompt = f"[ARTIFACT_{artifact_type.upper()}] " + prompt
        
        # Tokenize
        tokenizer = ForensicsTokenizer()
        encoding = tokenizer.encode(prompt, max_length=self.config.max_position_embeddings)
        
        input_ids = torch.tensor([encoding["input_ids"]])
        attention_mask = torch.tensor([encoding["attention_mask"]])
        
        # Forward pass
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask)
        
        artifact_outputs = outputs["artifact_outputs"]
        analysis_outputs = outputs["analysis_outputs"]
        timeline_outputs = outputs["timeline_outputs"]
        
        # Get artifact classification
        category_probs = F.softmax(artifact_outputs["category_logits"], dim=-1)
        category_idx = category_probs.argmax(dim=-1).item()
        category = self.artifact_head.artifact_categories[category_idx]
        
        artifact_probs = F.softmax(artifact_outputs["artifact_type_logits"], dim=-1)
        artifact_idx = artifact_probs.argmax(dim=-1).item()
        detected_type = self.artifact_types[artifact_idx] if artifact_idx < len(self.artifact_types) else "unknown"
        
        # Get analysis recommendations
        analysis_probs = F.softmax(analysis_outputs["analysis_type_logits"], dim=-1)
        top_analyses = torch.topk(analysis_probs, k=3, dim=-1)
        recommended_analyses = [
            self.analysis_head.analysis_types[idx.item()]
            for idx in top_analyses.indices[0]
        ]
        
        # Get detected indicators
        indicator_probs = torch.sigmoid(analysis_outputs["indicator_logits"])
        detected_indicators = [
            self.indicator_types[i]
            for i, prob in enumerate(indicator_probs[0])
            if prob > 0.5 and i < len(self.indicator_types)
        ]
        
        # Get OS classification
        os_probs = F.softmax(analysis_outputs["os_logits"], dim=-1)
        os_idx = os_probs.argmax(dim=-1).item()
        detected_os = self.os_types[os_idx] if os_idx < len(self.os_types) else "unknown"
        
        return {
            "artifact_category": category,
            "artifact_type": detected_type,
            "forensic_value": artifact_outputs["forensic_value"].item(),
            "recommended_analyses": recommended_analyses,
            "detected_indicators": detected_indicators,
            "operating_system": detected_os,
            "extraction_confidence": analysis_outputs["extraction_confidence"].item(),
            "case_relevance": analysis_outputs["case_relevance"].item(),
            "gap_detected": timeline_outputs["gap_probability"].item() > 0.5
        }
    
    def verify_chain_of_custody(
        self,
        evidence_record: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Verify chain of custody for evidence"""
        
        # Build custody verification prompt
        prompt = f"[CUSTODY_VERIFY] evidence_id: {evidence_record.get('id', 'unknown')} "
        prompt += f"hash: {evidence_record.get('hash', 'none')} "
        prompt += f"collected_by: {evidence_record.get('collected_by', 'unknown')} "
        prompt += f"timestamp: {evidence_record.get('timestamp', 'unknown')} "
        prompt += f"location: {evidence_record.get('location', 'unknown')}"
        
        # Tokenize
        tokenizer = ForensicsTokenizer()
        encoding = tokenizer.encode(prompt, max_length=self.config.max_position_embeddings)
        
        input_ids = torch.tensor([encoding["input_ids"]])
        attention_mask = torch.tensor([encoding["attention_mask"]])
        
        # Forward pass
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask)
        
        custody_outputs = outputs["custody_outputs"]
        
        # Get custody stage
        stage_probs = F.softmax(custody_outputs["custody_stage_logits"], dim=-1)
        stage_idx = stage_probs.argmax(dim=-1).item()
        current_stage = self.custody_head.custody_stages[stage_idx]
        
        # Get integrity status
        integrity_probs = F.softmax(custody_outputs["integrity_status"], dim=-1)
        integrity_idx = integrity_probs.argmax(dim=-1).item()
        integrity_status = ["verified", "suspect", "unknown"][integrity_idx]
        
        return {
            "current_stage": current_stage,
            "integrity_status": integrity_status,
            "timestamp_valid": custody_outputs["timestamp_valid"].item() > 0.5,
            "documentation_complete": custody_outputs["documentation_complete"].item(),
            "issues": self._identify_custody_issues(
                evidence_record,
                current_stage,
                integrity_status,
                custody_outputs
            )
        }
    
    def _identify_custody_issues(
        self,
        record: Dict[str, Any],
        stage: str,
        integrity: str,
        outputs: Dict[str, torch.Tensor]
    ) -> List[str]:
        """Identify potential chain of custody issues"""
        issues = []
        
        if integrity == "suspect":
            issues.append("Evidence integrity could not be fully verified")
        
        if outputs["documentation_complete"].item() < 0.7:
            issues.append("Documentation may be incomplete")
        
        if not outputs["timestamp_valid"].item() > 0.5:
            issues.append("Timestamp validation failed")
        
        if "hash" not in record or not record["hash"]:
            issues.append("No hash value recorded for evidence")
        
        if "collected_by" not in record or not record["collected_by"]:
            issues.append("Collector identity not recorded")
        
        return issues
    
    def reconstruct_timeline(
        self,
        artifacts: List[Dict[str, Any]],
        case_context: Optional[str] = None
    ) -> Dict[str, Any]:
        """Reconstruct timeline from multiple artifacts"""
        
        timeline_events = []
        
        for artifact in artifacts:
            # Build timeline prompt for each artifact
            prompt = f"[TIMELINE_EXTRACT] "
            prompt += f"artifact_type: {artifact.get('type', 'unknown')} "
            prompt += f"timestamp: {artifact.get('timestamp', 'unknown')} "
            prompt += f"data: {artifact.get('data', '')[:500]}"  # Truncate data
            
            # Tokenize
            tokenizer = ForensicsTokenizer()
            encoding = tokenizer.encode(prompt, max_length=self.config.max_position_embeddings)
            
            input_ids = torch.tensor([encoding["input_ids"]])
            attention_mask = torch.tensor([encoding["attention_mask"]])
            
            # Forward pass
            with torch.no_grad():
                outputs = self.forward(input_ids, attention_mask)
            
            timeline_outputs = outputs["timeline_outputs"]
            
            # Get event significance
            significance = timeline_outputs["event_significance"].mean().item()
            
            timeline_events.append({
                "artifact": artifact.get("type", "unknown"),
                "timestamp": artifact.get("timestamp"),
                "significance": significance,
                "temporal_embedding": timeline_outputs["temporal_embedding"][0].tolist(),
                "gap_before": timeline_outputs["gap_probability"].item() > 0.5
            })
        
        # Sort by timestamp
        timeline_events.sort(key=lambda x: x.get("timestamp", ""))
        
        # Identify gaps
        gaps = []
        for i, event in enumerate(timeline_events):
            if event.get("gap_before"):
                gaps.append({
                    "position": i,
                    "before_event": event["artifact"],
                    "timestamp": event.get("timestamp")
                })
        
        return {
            "events": timeline_events,
            "total_events": len(timeline_events),
            "significant_events": [e for e in timeline_events if e["significance"] > 0.7],
            "gaps_detected": gaps,
            "timeline_complete": len(gaps) == 0
        }


# =============================================================================
# Forensics Data Generator
# =============================================================================

class ForensicsDataGenerator(SyntheticDataGenerator):
    """Generates synthetic forensics training data"""
    
    def __init__(self, seed: int = 42):
        super().__init__(seed)
        
        # Artifact templates
        self.artifact_templates = {
            "prefetch": {
                "template": "PREFETCH: {executable} - Run count: {run_count}, Last run: {timestamp}, Path: {path}",
                "fields": {
                    "executable": ["cmd.exe", "powershell.exe", "mimikatz.exe", "notepad.exe", "chrome.exe", "psexec.exe"],
                    "run_count": lambda: random.randint(1, 100),
                    "path": ["C:\\Windows\\System32\\", "C:\\Users\\Admin\\Downloads\\", "C:\\Temp\\"]
                }
            },
            "registry": {
                "template": "REGISTRY: Key: {key}, Value: {value}, Data: {data}, Modified: {timestamp}",
                "fields": {
                    "key": [
                        "HKLM\\SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\Run",
                        "HKLM\\SYSTEM\\CurrentControlSet\\Services",
                        "HKCU\\SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\RunOnce"
                    ],
                    "value": ["SecurityService", "UpdateHelper", "WindowsDefender", "malware_persistence"],
                    "data": ["C:\\Windows\\System32\\svchost.exe", "C:\\Temp\\evil.exe", "powershell -enc"]
                }
            },
            "event_log": {
                "template": "EVENT: Source: {source}, EventID: {event_id}, Level: {level}, Message: {message}, Timestamp: {timestamp}",
                "fields": {
                    "source": ["Security", "System", "Application", "Sysmon"],
                    "event_id": [4624, 4625, 4688, 4698, 1, 3, 7, 11, 13],
                    "level": ["Information", "Warning", "Error", "Critical"],
                    "message": [
                        "An account was successfully logged on",
                        "An account failed to log on",
                        "A new process has been created",
                        "A scheduled task was created"
                    ]
                }
            },
            "memory": {
                "template": "MEMORY: Process: {process}, PID: {pid}, PPID: {ppid}, CommandLine: {cmdline}, Handles: {handles}, DLLs: {dlls}",
                "fields": {
                    "process": ["svchost.exe", "lsass.exe", "explorer.exe", "malware.exe", "powershell.exe"],
                    "pid": lambda: random.randint(100, 9999),
                    "ppid": lambda: random.randint(100, 9999),
                    "cmdline": [
                        "svchost.exe -k netsvcs",
                        "powershell.exe -enc JABjAGwAaQBlAG4AdA",
                        "C:\\Temp\\payload.exe --silent"
                    ],
                    "handles": lambda: random.randint(10, 500),
                    "dlls": lambda: random.randint(20, 100)
                }
            },
            "network": {
                "template": "NETWORK: Protocol: {protocol}, LocalAddr: {local_ip}:{local_port}, RemoteAddr: {remote_ip}:{remote_port}, State: {state}, Process: {process}",
                "fields": {
                    "protocol": ["TCP", "UDP"],
                    "local_ip": ["192.168.1.100", "10.0.0.50", "172.16.0.25"],
                    "local_port": lambda: random.randint(1024, 65535),
                    "remote_ip": ["45.33.32.156", "192.168.1.1", "8.8.8.8", "185.220.100.240"],
                    "remote_port": [80, 443, 8080, 4444, 22, 3389],
                    "state": ["ESTABLISHED", "LISTENING", "TIME_WAIT", "CLOSE_WAIT"],
                    "process": ["chrome.exe", "svchost.exe", "malware.exe"]
                }
            },
            "mft": {
                "template": "MFT: Filename: {filename}, Path: {path}, Size: {size}, Created: {created}, Modified: {modified}, Accessed: {accessed}, Deleted: {deleted}",
                "fields": {
                    "filename": ["evil.exe", "document.docx", "passwords.txt", "data.zip", "config.ini"],
                    "path": ["C:\\Users\\Admin\\Downloads\\", "C:\\Temp\\", "C:\\Windows\\Temp\\"],
                    "size": lambda: random.randint(1024, 10485760),
                    "deleted": lambda: random.choice(["Yes", "No"])
                }
            }
        }
        
        # Chain of custody templates
        self.custody_templates = [
            "Evidence collected by {collector} on {date} at {location}. Hash: {hash}. Stored in {storage}.",
            "Transfer of custody from {from_handler} to {to_handler} on {date}. Evidence: {evidence_id}.",
            "Evidence analyzed by {analyst} using {tool}. Results documented in case {case_id}."
        ]
        
        # Anti-forensics indicators
        self.antiforensics_indicators = [
            "Timestamps modified to earlier date",
            "Event logs cleared",
            "Prefetch files deleted",
            "USN Journal cleared",
            "Volume shadow copies deleted",
            "Browser history wiped",
            "Secure deletion tool artifacts found"
        ]
    
    def generate_artifact_sample(self) -> Dict[str, Any]:
        """Generate a forensic artifact sample"""
        artifact_type = random.choice(list(self.artifact_templates.keys()))
        template_info = self.artifact_templates[artifact_type]
        
        # Generate field values
        fields = {}
        for field_name, field_values in template_info["fields"].items():
            if callable(field_values):
                fields[field_name] = field_values()
            else:
                fields[field_name] = random.choice(field_values)
        
        # Add timestamp
        base_time = datetime.now() - timedelta(days=random.randint(0, 30))
        fields["timestamp"] = base_time.strftime("%Y-%m-%d %H:%M:%S")
        fields["created"] = (base_time - timedelta(days=random.randint(1, 10))).strftime("%Y-%m-%d %H:%M:%S")
        fields["modified"] = base_time.strftime("%Y-%m-%d %H:%M:%S")
        fields["accessed"] = base_time.strftime("%Y-%m-%d %H:%M:%S")
        
        # Generate artifact text
        artifact_text = template_info["template"].format(**fields)
        
        # Determine if suspicious
        suspicious_indicators = ["mimikatz", "evil", "malware", "payload", "enc", "4444", "185.220"]
        is_suspicious = any(ind in artifact_text.lower() for ind in suspicious_indicators)
        
        return {
            "artifact_type": artifact_type,
            "artifact_text": artifact_text,
            "timestamp": fields.get("timestamp"),
            "is_suspicious": is_suspicious,
            "forensic_value": 0.8 if is_suspicious else random.uniform(0.2, 0.5)
        }
    
    def generate_custody_sample(self) -> Dict[str, Any]:
        """Generate a chain of custody sample"""
        collectors = ["John Smith", "Jane Doe", "Forensic Team A", "IR Analyst"]
        locations = ["Server Room A", "Workstation WS-001", "Cloud Instance i-abc123"]
        storage = ["Evidence Locker 1", "Secure Storage Room", "Digital Evidence Server"]
        tools = ["EnCase", "FTK", "Autopsy", "Volatility"]
        
        template = random.choice(self.custody_templates)
        
        # Generate sample
        base_date = datetime.now() - timedelta(days=random.randint(1, 30))
        evidence_id = f"EVD-{random.randint(1000, 9999)}"
        case_id = f"CASE-{random.randint(100, 999)}"
        
        sample_text = template.format(
            collector=random.choice(collectors),
            date=base_date.strftime("%Y-%m-%d %H:%M"),
            location=random.choice(locations),
            hash=hashlib.sha256(str(random.random()).encode()).hexdigest()[:32],
            storage=random.choice(storage),
            from_handler=random.choice(collectors),
            to_handler=random.choice(collectors),
            evidence_id=evidence_id,
            analyst=random.choice(collectors),
            tool=random.choice(tools),
            case_id=case_id
        )
        
        return {
            "custody_text": sample_text,
            "evidence_id": evidence_id,
            "case_id": case_id,
            "is_complete": random.random() > 0.3,
            "integrity_verified": random.random() > 0.2
        }
    
    def generate_batch(self, batch_size: int = 32) -> List[Dict[str, Any]]:
        """Generate a batch of training samples"""
        samples = []
        
        for _ in range(batch_size):
            sample_type = random.choice(["artifact", "custody", "mixed"])
            
            if sample_type == "artifact":
                sample = self.generate_artifact_sample()
                sample["input_text"] = f"[ARTIFACT_ANALYSIS] {sample['artifact_text']}"
                sample["label"] = sample["artifact_type"]
            elif sample_type == "custody":
                sample = self.generate_custody_sample()
                sample["input_text"] = f"[CUSTODY_VERIFY] {sample['custody_text']}"
                sample["label"] = "custody_verified" if sample["is_complete"] else "custody_incomplete"
            else:
                # Mixed: artifact + custody context
                artifact = self.generate_artifact_sample()
                custody = self.generate_custody_sample()
                sample = {
                    "input_text": f"[FORENSIC_CASE] Artifact: {artifact['artifact_text']} | Custody: {custody['custody_text']}",
                    "artifact_type": artifact["artifact_type"],
                    "is_suspicious": artifact["is_suspicious"],
                    "custody_complete": custody["is_complete"],
                    "label": "suspicious" if artifact["is_suspicious"] else "benign"
                }
            
            samples.append(sample)
        
        return samples


# =============================================================================
# Factory Functions
# =============================================================================

def create_forensics_slm(
    pretrained_path: Optional[str] = None,
    config: Optional[ForensicsConfig] = None
) -> ForensicsSLM:
    """Create a Forensics SLM instance"""
    if config is None:
        config = ForensicsConfig()
    
    model = ForensicsSLM(config)
    
    if pretrained_path:
        model.load_pretrained(pretrained_path)
    
    return model


def create_forensics_tokenizer() -> ForensicsTokenizer:
    """Create a Forensics tokenizer instance"""
    return ForensicsTokenizer()


# =============================================================================
# Training Script
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train Forensics SLM")
    parser.add_argument("--output_dir", type=str, default="./forensics_model")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--samples", type=int, default=10000)
    
    args = parser.parse_args()
    
    print("Initializing Forensics SLM training...")
    
    # Create model and tokenizer
    config = ForensicsConfig()
    model = ForensicsSLM(config)
    tokenizer = ForensicsTokenizer()
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Generate training data
    print(f"Generating {args.samples} training samples...")
    generator = ForensicsDataGenerator()
    
    train_data = []
    for _ in range(args.samples // 32):
        train_data.extend(generator.generate_batch(32))
    
    print(f"Generated {len(train_data)} samples")
    
    # Setup training
    training_config = TrainingConfig(
        output_dir=args.output_dir,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        warmup_ratio=0.1,
        weight_decay=0.01,
        fp16=True
    )
    
    trainer = BaseTrainer(
        model=model,
        config=training_config,
        train_data=train_data,
        tokenizer=tokenizer
    )
    
    print("Starting training...")
    trainer.train()
    
    print(f"Training complete. Model saved to {args.output_dir}")
