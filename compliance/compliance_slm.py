"""
Compliance Agent SLM - Policy Validation, Regulatory Mapping, Audit Trail Generation

This SLM specializes in:
- Security policy compliance checking
- Regulatory framework mapping (NIST, ISO, PCI-DSS, HIPAA, GDPR, SOC2)
- Audit trail generation and validation
- Control effectiveness assessment
- Gap analysis and remediation recommendations
- Compliance report generation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
import json
import random
from datetime import datetime, timedelta
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shared.base_model import BaseSecuritySLM, SLMConfig
from shared.tokenizer_base import SecurityTokenizerBase, TokenizerConfig
from shared.training_base import BaseTrainer, TrainingConfig, SyntheticDataGenerator


# =============================================================================
# Compliance-Specific Configuration
# =============================================================================

@dataclass
class ComplianceConfig(SLMConfig):
    """Configuration for Compliance SLM"""
    hidden_size: int = 576
    num_layers: int = 8
    num_attention_heads: int = 8
    intermediate_size: int = 2304
    max_position_embeddings: int = 3072
    
    # Compliance-specific
    num_frameworks: int = 16  # Number of compliance frameworks
    num_control_categories: int = 32  # Control categories
    num_policy_types: int = 24  # Types of security policies
    num_audit_events: int = 64  # Types of auditable events
    
    # Assessment parameters
    maturity_levels: int = 5  # CMM-style maturity levels
    risk_categories: int = 8  # Risk categorization
    
    def __post_init__(self):
        super().__post_init__()
        self.model_type = "compliance_slm"


# =============================================================================
# Compliance-Specific Attention Heads
# =============================================================================

class FrameworkMappingHead(nn.Module):
    """Maps security controls to compliance frameworks"""
    
    def __init__(self, config: ComplianceConfig):
        super().__init__()
        self.config = config
        
        # Compliance frameworks
        self.frameworks = [
            "NIST_CSF", "NIST_800_53", "ISO_27001", "ISO_27002",
            "PCI_DSS", "HIPAA", "GDPR", "SOC2",
            "CIS_Controls", "COBIT", "FFIEC", "FedRAMP",
            "CMMC", "NERC_CIP", "SOX", "CCPA"
        ]
        
        # Framework classifier (multi-label - control may map to multiple)
        self.framework_classifier = nn.Sequential(
            nn.Linear(config.hidden_size, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, len(self.frameworks))
        )
        
        # Control ID extraction embedding
        self.control_embedding = nn.Sequential(
            nn.Linear(config.hidden_size, 256),
            nn.GELU(),
            nn.Linear(256, 128)  # Embedding for control identification
        )
        
        # Mapping confidence
        self.mapping_confidence = nn.Sequential(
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
            "framework_logits": self.framework_classifier(pooled),
            "control_embedding": self.control_embedding(pooled),
            "mapping_confidence": self.mapping_confidence(pooled).squeeze(-1)
        }


class PolicyValidationHead(nn.Module):
    """Validates security policies against requirements"""
    
    def __init__(self, config: ComplianceConfig):
        super().__init__()
        self.config = config
        
        # Policy categories
        self.policy_types = [
            "access_control", "data_protection", "incident_response",
            "business_continuity", "risk_management", "asset_management",
            "network_security", "endpoint_security", "cloud_security",
            "identity_management", "encryption", "logging_monitoring",
            "change_management", "vendor_management", "physical_security",
            "awareness_training", "secure_development", "vulnerability_management",
            "configuration_management", "backup_recovery", "mobile_security",
            "iot_security", "privacy", "acceptable_use"
        ]
        
        # Policy type classifier
        self.policy_classifier = nn.Sequential(
            nn.Linear(config.hidden_size, 256),
            nn.GELU(),
            nn.Linear(256, len(self.policy_types))
        )
        
        # Compliance status
        self.compliance_status = nn.Sequential(
            nn.Linear(config.hidden_size, 128),
            nn.GELU(),
            nn.Linear(128, 4)  # compliant, partial, non_compliant, not_applicable
        )
        
        # Policy completeness score
        self.completeness_score = nn.Sequential(
            nn.Linear(config.hidden_size, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        # Gap identification (multi-label)
        self.gap_detector = nn.Sequential(
            nn.Linear(config.hidden_size, 128),
            nn.GELU(),
            nn.Linear(128, 16)  # 16 common gap types
        )
        
        # Policy maturity level
        self.maturity_classifier = nn.Sequential(
            nn.Linear(config.hidden_size, 64),
            nn.GELU(),
            nn.Linear(64, config.maturity_levels)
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
            "policy_type_logits": self.policy_classifier(pooled),
            "compliance_status_logits": self.compliance_status(pooled),
            "completeness_score": self.completeness_score(pooled).squeeze(-1),
            "gap_logits": self.gap_detector(pooled),
            "maturity_logits": self.maturity_classifier(pooled)
        }


class AuditTrailHead(nn.Module):
    """Generates and validates audit trails"""
    
    def __init__(self, config: ComplianceConfig):
        super().__init__()
        self.config = config
        
        # Audit event types
        self.audit_events = [
            "user_login", "user_logout", "password_change", "privilege_escalation",
            "data_access", "data_modification", "data_deletion", "data_export",
            "config_change", "policy_change", "rule_change", "system_start",
            "system_stop", "backup_operation", "restore_operation", "patch_install",
            "account_creation", "account_deletion", "account_modification", "group_change",
            "permission_change", "role_assignment", "network_change", "firewall_change",
            "encryption_operation", "key_management", "certificate_operation", "mfa_event",
            "failed_auth", "lockout", "alert_generated", "incident_created"
        ]
        
        # Event type classifier
        self.event_classifier = nn.Sequential(
            nn.Linear(config.hidden_size, 256),
            nn.GELU(),
            nn.Linear(256, len(self.audit_events))
        )
        
        # Audit completeness
        self.audit_completeness = nn.Sequential(
            nn.Linear(config.hidden_size, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        # Anomaly detection in audit trail
        self.anomaly_detector = nn.Sequential(
            nn.Linear(config.hidden_size, 128),
            nn.GELU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
        # Integrity verification
        self.integrity_checker = nn.Sequential(
            nn.Linear(config.hidden_size, 64),
            nn.GELU(),
            nn.Linear(64, 3)  # intact, tampered, unknown
        )
        
        # Retention compliance
        self.retention_checker = nn.Sequential(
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
        
        # Per-token event classification
        event_logits = self.event_classifier(hidden_states)
        
        return {
            "event_type_logits": event_logits,
            "audit_completeness": self.audit_completeness(pooled).squeeze(-1),
            "anomaly_score": self.anomaly_detector(pooled).squeeze(-1),
            "integrity_status": self.integrity_checker(pooled),
            "retention_compliant": self.retention_checker(pooled).squeeze(-1)
        }


class ControlAssessmentHead(nn.Module):
    """Assesses control effectiveness and implementation"""
    
    def __init__(self, config: ComplianceConfig):
        super().__init__()
        self.config = config
        
        # Control categories
        self.control_categories = [
            "preventive", "detective", "corrective", "deterrent",
            "compensating", "administrative", "technical", "physical",
            "directive", "recovery", "access", "authentication",
            "authorization", "accountability", "audit", "monitoring",
            "encryption", "network", "endpoint", "application",
            "data", "identity", "incident", "continuity",
            "vendor", "awareness", "configuration", "vulnerability",
            "patch", "change", "development", "operations"
        ]
        
        # Control type classifier
        self.control_classifier = nn.Sequential(
            nn.Linear(config.hidden_size, 256),
            nn.GELU(),
            nn.Linear(256, len(self.control_categories))
        )
        
        # Implementation status
        self.implementation_status = nn.Sequential(
            nn.Linear(config.hidden_size, 128),
            nn.GELU(),
            nn.Linear(128, 5)  # not_implemented, planned, partial, implemented, optimized
        )
        
        # Effectiveness score
        self.effectiveness_score = nn.Sequential(
            nn.Linear(config.hidden_size, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        # Risk reduction assessment
        self.risk_reduction = nn.Sequential(
            nn.Linear(config.hidden_size, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        # Testing status
        self.testing_status = nn.Sequential(
            nn.Linear(config.hidden_size, 64),
            nn.GELU(),
            nn.Linear(64, 4)  # untested, failed, passed, needs_retest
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
            "control_category_logits": self.control_classifier(pooled),
            "implementation_status_logits": self.implementation_status(pooled),
            "effectiveness_score": self.effectiveness_score(pooled).squeeze(-1),
            "risk_reduction": self.risk_reduction(pooled).squeeze(-1),
            "testing_status_logits": self.testing_status(pooled)
        }


# =============================================================================
# Compliance Tokenizer
# =============================================================================

class ComplianceTokenizer(SecurityTokenizerBase):
    """Tokenizer specialized for compliance operations"""
    
    def __init__(self, config: Optional[TokenizerConfig] = None):
        super().__init__(config)
        self._add_compliance_vocabulary()
    
    def _add_compliance_vocabulary(self):
        """Add compliance-specific tokens"""
        
        compliance_vocab = {
            # Frameworks
            "[FRAMEWORK_NIST_CSF]": len(self.vocab),
            "[FRAMEWORK_NIST_800_53]": len(self.vocab) + 1,
            "[FRAMEWORK_ISO_27001]": len(self.vocab) + 2,
            "[FRAMEWORK_PCI_DSS]": len(self.vocab) + 3,
            "[FRAMEWORK_HIPAA]": len(self.vocab) + 4,
            "[FRAMEWORK_GDPR]": len(self.vocab) + 5,
            "[FRAMEWORK_SOC2]": len(self.vocab) + 6,
            "[FRAMEWORK_CIS]": len(self.vocab) + 7,
            "[FRAMEWORK_CMMC]": len(self.vocab) + 8,
            "[FRAMEWORK_FEDRAMP]": len(self.vocab) + 9,
            
            # NIST CSF Functions
            "[NIST_IDENTIFY]": len(self.vocab) + 10,
            "[NIST_PROTECT]": len(self.vocab) + 11,
            "[NIST_DETECT]": len(self.vocab) + 12,
            "[NIST_RESPOND]": len(self.vocab) + 13,
            "[NIST_RECOVER]": len(self.vocab) + 14,
            "[NIST_GOVERN]": len(self.vocab) + 15,
            
            # Compliance status
            "[STATUS_COMPLIANT]": len(self.vocab) + 16,
            "[STATUS_PARTIAL]": len(self.vocab) + 17,
            "[STATUS_NON_COMPLIANT]": len(self.vocab) + 18,
            "[STATUS_NOT_APPLICABLE]": len(self.vocab) + 19,
            "[STATUS_IN_PROGRESS]": len(self.vocab) + 20,
            
            # Control types
            "[CONTROL_PREVENTIVE]": len(self.vocab) + 21,
            "[CONTROL_DETECTIVE]": len(self.vocab) + 22,
            "[CONTROL_CORRECTIVE]": len(self.vocab) + 23,
            "[CONTROL_COMPENSATING]": len(self.vocab) + 24,
            "[CONTROL_ADMINISTRATIVE]": len(self.vocab) + 25,
            "[CONTROL_TECHNICAL]": len(self.vocab) + 26,
            "[CONTROL_PHYSICAL]": len(self.vocab) + 27,
            
            # Maturity levels
            "[MATURITY_INITIAL]": len(self.vocab) + 28,
            "[MATURITY_DEVELOPING]": len(self.vocab) + 29,
            "[MATURITY_DEFINED]": len(self.vocab) + 30,
            "[MATURITY_MANAGED]": len(self.vocab) + 31,
            "[MATURITY_OPTIMIZED]": len(self.vocab) + 32,
            
            # Audit events
            "[AUDIT_LOGIN]": len(self.vocab) + 33,
            "[AUDIT_LOGOUT]": len(self.vocab) + 34,
            "[AUDIT_ACCESS]": len(self.vocab) + 35,
            "[AUDIT_CHANGE]": len(self.vocab) + 36,
            "[AUDIT_DELETE]": len(self.vocab) + 37,
            "[AUDIT_CREATE]": len(self.vocab) + 38,
            "[AUDIT_EXPORT]": len(self.vocab) + 39,
            "[AUDIT_ADMIN]": len(self.vocab) + 40,
            
            # Policy types
            "[POLICY_ACCESS]": len(self.vocab) + 41,
            "[POLICY_DATA]": len(self.vocab) + 42,
            "[POLICY_INCIDENT]": len(self.vocab) + 43,
            "[POLICY_CONTINUITY]": len(self.vocab) + 44,
            "[POLICY_SECURITY]": len(self.vocab) + 45,
            "[POLICY_PRIVACY]": len(self.vocab) + 46,
            "[POLICY_ACCEPTABLE_USE]": len(self.vocab) + 47,
            
            # Risk levels
            "[RISK_CRITICAL]": len(self.vocab) + 48,
            "[RISK_HIGH]": len(self.vocab) + 49,
            "[RISK_MEDIUM]": len(self.vocab) + 50,
            "[RISK_LOW]": len(self.vocab) + 51,
            "[RISK_INFORMATIONAL]": len(self.vocab) + 52,
            
            # Gap types
            "[GAP_MISSING_CONTROL]": len(self.vocab) + 53,
            "[GAP_PARTIAL_IMPLEMENTATION]": len(self.vocab) + 54,
            "[GAP_OUTDATED_POLICY]": len(self.vocab) + 55,
            "[GAP_INSUFFICIENT_TESTING]": len(self.vocab) + 56,
            "[GAP_DOCUMENTATION]": len(self.vocab) + 57,
            "[GAP_TRAINING]": len(self.vocab) + 58,
            "[GAP_MONITORING]": len(self.vocab) + 59,
            
            # Evidence types
            "[EVIDENCE_DOCUMENT]": len(self.vocab) + 60,
            "[EVIDENCE_SCREENSHOT]": len(self.vocab) + 61,
            "[EVIDENCE_LOG]": len(self.vocab) + 62,
            "[EVIDENCE_CONFIG]": len(self.vocab) + 63,
            "[EVIDENCE_INTERVIEW]": len(self.vocab) + 64,
            "[EVIDENCE_TEST_RESULT]": len(self.vocab) + 65,
            
            # Assessment types
            "[ASSESSMENT_INTERNAL]": len(self.vocab) + 66,
            "[ASSESSMENT_EXTERNAL]": len(self.vocab) + 67,
            "[ASSESSMENT_SELF]": len(self.vocab) + 68,
            "[ASSESSMENT_AUDIT]": len(self.vocab) + 69,
            "[ASSESSMENT_PENTEST]": len(self.vocab) + 70,
        }
        
        self.vocab.update(compliance_vocab)
        self.reverse_vocab = {v: k for k, v in self.vocab.items()}


# =============================================================================
# Compliance SLM Model
# =============================================================================

class ComplianceSLM(BaseSecuritySLM):
    """SLM specialized for compliance operations"""
    
    def __init__(self, config: ComplianceConfig):
        super().__init__(config)
        self.config = config
        
        # Compliance-specific heads
        self.framework_head = FrameworkMappingHead(config)
        self.policy_head = PolicyValidationHead(config)
        self.audit_head = AuditTrailHead(config)
        self.control_head = ControlAssessmentHead(config)
        
        # Framework mappings
        self.frameworks = self.framework_head.frameworks
        self.policy_types = self.policy_head.policy_types
        self.audit_events = self.audit_head.audit_events
        self.control_categories = self.control_head.control_categories
        
        # Maturity levels
        self.maturity_levels = [
            "initial", "developing", "defined", "managed", "optimized"
        ]
        
        # Compliance status
        self.compliance_statuses = [
            "compliant", "partial", "non_compliant", "not_applicable"
        ]
        
        # Implementation status
        self.implementation_statuses = [
            "not_implemented", "planned", "partial", "implemented", "optimized"
        ]
        
        # Gap types
        self.gap_types = [
            "missing_control", "partial_implementation", "outdated_policy",
            "insufficient_testing", "documentation_gap", "training_gap",
            "monitoring_gap", "process_gap", "technology_gap", "resource_gap",
            "ownership_gap", "measurement_gap", "integration_gap", "awareness_gap",
            "update_gap", "validation_gap"
        ]
        
        self.init_weights()
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        framework_labels: Optional[torch.Tensor] = None,
        compliance_labels: Optional[torch.Tensor] = None,
        control_labels: Optional[Dict[str, torch.Tensor]] = None,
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
        
        # Get compliance-specific outputs
        framework_outputs = self.framework_head(hidden_states, attention_mask)
        policy_outputs = self.policy_head(hidden_states, attention_mask)
        audit_outputs = self.audit_head(hidden_states, attention_mask)
        control_outputs = self.control_head(hidden_states, attention_mask)
        
        outputs.update({
            "framework_outputs": framework_outputs,
            "policy_outputs": policy_outputs,
            "audit_outputs": audit_outputs,
            "control_outputs": control_outputs
        })
        
        # Calculate compliance-specific losses
        total_aux_loss = 0.0
        
        if framework_labels is not None:
            framework_loss = F.binary_cross_entropy_with_logits(
                framework_outputs["framework_logits"],
                framework_labels.float()
            )
            total_aux_loss += 0.25 * framework_loss
            outputs["framework_loss"] = framework_loss
        
        if compliance_labels is not None:
            compliance_loss = F.cross_entropy(
                policy_outputs["compliance_status_logits"],
                compliance_labels
            )
            total_aux_loss += 0.25 * compliance_loss
            outputs["compliance_loss"] = compliance_loss
        
        if control_labels is not None:
            if "category" in control_labels:
                control_loss = F.binary_cross_entropy_with_logits(
                    control_outputs["control_category_logits"],
                    control_labels["category"].float()
                )
                total_aux_loss += 0.25 * control_loss
                outputs["control_loss"] = control_loss
            
            if "implementation" in control_labels:
                impl_loss = F.cross_entropy(
                    control_outputs["implementation_status_logits"],
                    control_labels["implementation"]
                )
                total_aux_loss += 0.25 * impl_loss
                outputs["implementation_loss"] = impl_loss
        
        if total_aux_loss > 0:
            outputs["loss"] = outputs.get("loss", 0.0) + total_aux_loss
        
        return outputs
    
    def validate_policy(
        self,
        policy_text: str,
        framework: Optional[str] = None
    ) -> Dict[str, Any]:
        """Validate a security policy against compliance requirements"""
        
        # Build validation prompt
        prompt = f"[POLICY_VALIDATE] {policy_text}"
        if framework:
            prompt = f"[FRAMEWORK_{framework.upper()}] " + prompt
        
        # Tokenize
        tokenizer = ComplianceTokenizer()
        encoding = tokenizer.encode(prompt, max_length=self.config.max_position_embeddings)
        
        input_ids = torch.tensor([encoding["input_ids"]])
        attention_mask = torch.tensor([encoding["attention_mask"]])
        
        # Forward pass
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask)
        
        policy_outputs = outputs["policy_outputs"]
        framework_outputs = outputs["framework_outputs"]
        
        # Get policy type
        policy_probs = F.softmax(policy_outputs["policy_type_logits"], dim=-1)
        policy_idx = policy_probs.argmax(dim=-1).item()
        detected_type = self.policy_types[policy_idx] if policy_idx < len(self.policy_types) else "unknown"
        
        # Get compliance status
        status_probs = F.softmax(policy_outputs["compliance_status_logits"], dim=-1)
        status_idx = status_probs.argmax(dim=-1).item()
        compliance_status = self.compliance_statuses[status_idx]
        
        # Get maturity level
        maturity_probs = F.softmax(policy_outputs["maturity_logits"], dim=-1)
        maturity_idx = maturity_probs.argmax(dim=-1).item()
        maturity_level = self.maturity_levels[maturity_idx]
        
        # Get gaps
        gap_probs = torch.sigmoid(policy_outputs["gap_logits"])
        detected_gaps = [
            self.gap_types[i]
            for i, prob in enumerate(gap_probs[0])
            if prob > 0.5 and i < len(self.gap_types)
        ]
        
        # Get applicable frameworks
        framework_probs = torch.sigmoid(framework_outputs["framework_logits"])
        applicable_frameworks = [
            self.frameworks[i]
            for i, prob in enumerate(framework_probs[0])
            if prob > 0.5 and i < len(self.frameworks)
        ]
        
        return {
            "policy_type": detected_type,
            "compliance_status": compliance_status,
            "completeness_score": policy_outputs["completeness_score"].item(),
            "maturity_level": maturity_level,
            "detected_gaps": detected_gaps,
            "applicable_frameworks": applicable_frameworks,
            "mapping_confidence": framework_outputs["mapping_confidence"].item(),
            "recommendations": self._generate_recommendations(
                compliance_status, detected_gaps, maturity_level
            )
        }
    
    def _generate_recommendations(
        self,
        status: str,
        gaps: List[str],
        maturity: str
    ) -> List[str]:
        """Generate compliance recommendations based on assessment"""
        recommendations = []
        
        if status == "non_compliant":
            recommendations.append("Immediate remediation required to address compliance gaps")
        elif status == "partial":
            recommendations.append("Complete implementation of partially addressed controls")
        
        gap_recommendations = {
            "missing_control": "Implement missing security controls as identified",
            "partial_implementation": "Complete partial control implementations",
            "outdated_policy": "Review and update policy documentation",
            "insufficient_testing": "Conduct comprehensive control testing",
            "documentation_gap": "Enhance documentation for audit readiness",
            "training_gap": "Implement security awareness training program",
            "monitoring_gap": "Deploy continuous monitoring capabilities",
            "process_gap": "Define and document security processes"
        }
        
        for gap in gaps:
            if gap in gap_recommendations:
                recommendations.append(gap_recommendations[gap])
        
        maturity_recommendations = {
            "initial": "Establish basic security policies and procedures",
            "developing": "Standardize and document security processes",
            "defined": "Implement metrics and continuous improvement",
            "managed": "Focus on optimization and automation"
        }
        
        if maturity in maturity_recommendations:
            recommendations.append(maturity_recommendations[maturity])
        
        return recommendations[:5]  # Return top 5 recommendations
    
    def assess_control(
        self,
        control_description: str,
        control_evidence: Optional[str] = None
    ) -> Dict[str, Any]:
        """Assess a security control's effectiveness"""
        
        # Build assessment prompt
        prompt = f"[CONTROL_ASSESS] {control_description}"
        if control_evidence:
            prompt += f" [EVIDENCE] {control_evidence}"
        
        # Tokenize
        tokenizer = ComplianceTokenizer()
        encoding = tokenizer.encode(prompt, max_length=self.config.max_position_embeddings)
        
        input_ids = torch.tensor([encoding["input_ids"]])
        attention_mask = torch.tensor([encoding["attention_mask"]])
        
        # Forward pass
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask)
        
        control_outputs = outputs["control_outputs"]
        
        # Get control categories (multi-label)
        category_probs = torch.sigmoid(control_outputs["control_category_logits"])
        control_categories = [
            self.control_categories[i]
            for i, prob in enumerate(category_probs[0])
            if prob > 0.5 and i < len(self.control_categories)
        ]
        
        # Get implementation status
        impl_probs = F.softmax(control_outputs["implementation_status_logits"], dim=-1)
        impl_idx = impl_probs.argmax(dim=-1).item()
        implementation_status = self.implementation_statuses[impl_idx]
        
        # Get testing status
        testing_probs = F.softmax(control_outputs["testing_status_logits"], dim=-1)
        testing_idx = testing_probs.argmax(dim=-1).item()
        testing_statuses = ["untested", "failed", "passed", "needs_retest"]
        testing_status = testing_statuses[testing_idx]
        
        return {
            "control_categories": control_categories,
            "implementation_status": implementation_status,
            "effectiveness_score": control_outputs["effectiveness_score"].item(),
            "risk_reduction": control_outputs["risk_reduction"].item(),
            "testing_status": testing_status,
            "overall_rating": self._calculate_control_rating(
                control_outputs["effectiveness_score"].item(),
                implementation_status,
                testing_status
            )
        }
    
    def _calculate_control_rating(
        self,
        effectiveness: float,
        implementation: str,
        testing: str
    ) -> str:
        """Calculate overall control rating"""
        score = effectiveness
        
        # Adjust for implementation status
        impl_multipliers = {
            "not_implemented": 0.0,
            "planned": 0.2,
            "partial": 0.6,
            "implemented": 0.9,
            "optimized": 1.0
        }
        score *= impl_multipliers.get(implementation, 0.5)
        
        # Adjust for testing status
        test_multipliers = {
            "untested": 0.7,
            "failed": 0.3,
            "passed": 1.0,
            "needs_retest": 0.8
        }
        score *= test_multipliers.get(testing, 0.5)
        
        if score >= 0.8:
            return "excellent"
        elif score >= 0.6:
            return "good"
        elif score >= 0.4:
            return "adequate"
        elif score >= 0.2:
            return "needs_improvement"
        else:
            return "inadequate"
    
    def map_to_framework(
        self,
        control_text: str,
        target_framework: str
    ) -> Dict[str, Any]:
        """Map a control to a specific compliance framework"""
        
        # Build mapping prompt
        prompt = f"[FRAMEWORK_{target_framework.upper()}] [MAP_CONTROL] {control_text}"
        
        # Tokenize
        tokenizer = ComplianceTokenizer()
        encoding = tokenizer.encode(prompt, max_length=self.config.max_position_embeddings)
        
        input_ids = torch.tensor([encoding["input_ids"]])
        attention_mask = torch.tensor([encoding["attention_mask"]])
        
        # Forward pass
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask)
        
        framework_outputs = outputs["framework_outputs"]
        control_outputs = outputs["control_outputs"]
        
        # Get framework mapping probability
        framework_probs = torch.sigmoid(framework_outputs["framework_logits"])
        
        # Find target framework index
        target_idx = None
        for i, fw in enumerate(self.frameworks):
            if fw.upper() == target_framework.upper():
                target_idx = i
                break
        
        mapping_probability = 0.0
        if target_idx is not None:
            mapping_probability = framework_probs[0][target_idx].item()
        
        return {
            "target_framework": target_framework,
            "mapping_probability": mapping_probability,
            "control_embedding": framework_outputs["control_embedding"][0].tolist(),
            "mapping_confidence": framework_outputs["mapping_confidence"].item(),
            "related_frameworks": [
                self.frameworks[i]
                for i, prob in enumerate(framework_probs[0])
                if prob > 0.3 and i < len(self.frameworks)
            ]
        }
    
    def validate_audit_trail(
        self,
        audit_entries: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Validate an audit trail for completeness and integrity"""
        
        results = {
            "total_entries": len(audit_entries),
            "event_types_found": [],
            "completeness_scores": [],
            "anomalies": [],
            "integrity_issues": []
        }
        
        for i, entry in enumerate(audit_entries):
            # Build audit prompt
            prompt = f"[AUDIT_VALIDATE] timestamp: {entry.get('timestamp', 'unknown')} "
            prompt += f"event: {entry.get('event_type', 'unknown')} "
            prompt += f"user: {entry.get('user', 'unknown')} "
            prompt += f"action: {entry.get('action', 'unknown')} "
            prompt += f"result: {entry.get('result', 'unknown')}"
            
            # Tokenize
            tokenizer = ComplianceTokenizer()
            encoding = tokenizer.encode(prompt, max_length=self.config.max_position_embeddings)
            
            input_ids = torch.tensor([encoding["input_ids"]])
            attention_mask = torch.tensor([encoding["attention_mask"]])
            
            # Forward pass
            with torch.no_grad():
                outputs = self.forward(input_ids, attention_mask)
            
            audit_outputs = outputs["audit_outputs"]
            
            # Get event type
            event_probs = F.softmax(audit_outputs["event_type_logits"].mean(dim=1), dim=-1)
            event_idx = event_probs.argmax(dim=-1).item()
            if event_idx < len(self.audit_events):
                results["event_types_found"].append(self.audit_events[event_idx])
            
            # Check completeness
            results["completeness_scores"].append(
                audit_outputs["audit_completeness"].item()
            )
            
            # Check for anomalies
            if audit_outputs["anomaly_score"].item() > 0.7:
                results["anomalies"].append({
                    "entry_index": i,
                    "score": audit_outputs["anomaly_score"].item(),
                    "entry": entry
                })
            
            # Check integrity
            integrity_probs = F.softmax(audit_outputs["integrity_status"], dim=-1)
            integrity_idx = integrity_probs.argmax(dim=-1).item()
            if integrity_idx == 1:  # tampered
                results["integrity_issues"].append({
                    "entry_index": i,
                    "issue": "potential_tampering",
                    "entry": entry
                })
        
        # Calculate overall metrics
        results["unique_event_types"] = list(set(results["event_types_found"]))
        results["average_completeness"] = sum(results["completeness_scores"]) / len(results["completeness_scores"]) if results["completeness_scores"] else 0
        results["anomaly_rate"] = len(results["anomalies"]) / len(audit_entries) if audit_entries else 0
        results["integrity_valid"] = len(results["integrity_issues"]) == 0
        
        return results


# =============================================================================
# Compliance Data Generator
# =============================================================================

class ComplianceDataGenerator(SyntheticDataGenerator):
    """Generates synthetic compliance training data"""
    
    def __init__(self, seed: int = 42):
        super().__init__(seed)
        
        # Policy templates
        self.policy_templates = [
            {
                "type": "access_control",
                "template": "Access Control Policy: All users must {requirement}. Access reviews conducted {frequency}. {additional}",
                "requirements": [
                    "authenticate using multi-factor authentication",
                    "use unique credentials for system access",
                    "have access based on job role and least privilege",
                    "complete access request forms approved by management"
                ],
                "frequency": ["quarterly", "annually", "monthly", "bi-annually"],
                "additional": [
                    "Privileged access requires additional approval.",
                    "Guest access is prohibited.",
                    "Remote access requires VPN.",
                    ""
                ]
            },
            {
                "type": "data_protection",
                "template": "Data Protection Policy: {classification} data must be {protection}. {encryption}. {retention}",
                "classification": ["Confidential", "Internal", "Public", "Restricted", "PII"],
                "protection": [
                    "encrypted at rest and in transit",
                    "stored only on approved systems",
                    "accessed only by authorized personnel",
                    "handled according to data handling procedures"
                ],
                "encryption": [
                    "AES-256 encryption required",
                    "TLS 1.2+ for transmission",
                    "Key management follows industry standards",
                    ""
                ],
                "retention": [
                    "Retention period: 7 years",
                    "Data deleted after business need expires",
                    "Backup retention: 90 days",
                    ""
                ]
            },
            {
                "type": "incident_response",
                "template": "Incident Response Policy: Security incidents must be {response}. {notification}. {documentation}",
                "response": [
                    "reported within 1 hour of detection",
                    "escalated according to severity matrix",
                    "investigated by the security team",
                    "contained and eradicated promptly"
                ],
                "notification": [
                    "Management notified within 4 hours",
                    "Affected parties notified per regulations",
                    "Legal team consulted for breaches",
                    ""
                ],
                "documentation": [
                    "All incidents documented in ticketing system",
                    "Post-incident review conducted",
                    "Lessons learned incorporated",
                    ""
                ]
            }
        ]
        
        # Control templates
        self.control_templates = [
            {
                "category": "technical",
                "template": "Control: {control_name}. Implementation: {implementation}. Testing: {testing}",
                "controls": [
                    ("Firewall Configuration", "Network firewalls configured with deny-by-default rules"),
                    ("Endpoint Protection", "Antivirus deployed on all endpoints with daily updates"),
                    ("SIEM Monitoring", "Security events collected and analyzed in real-time"),
                    ("Vulnerability Scanning", "Weekly automated scans of all systems"),
                    ("Encryption", "Full disk encryption on all laptops and mobile devices")
                ],
                "testing": [
                    "Tested quarterly with documented results",
                    "Continuous monitoring in place",
                    "Annual penetration testing",
                    "Automated testing via CI/CD pipeline"
                ]
            },
            {
                "category": "administrative",
                "template": "Control: {control_name}. Process: {process}. Verification: {verification}",
                "controls": [
                    ("Security Training", "Annual security awareness training for all employees"),
                    ("Background Checks", "Pre-employment screening for all staff"),
                    ("Policy Review", "Annual review and update of security policies"),
                    ("Risk Assessment", "Annual risk assessment with quarterly reviews"),
                    ("Vendor Management", "Third-party security assessments before engagement")
                ],
                "verification": [
                    "Training completion tracked in LMS",
                    "HR maintains screening records",
                    "Policy versions tracked in document management",
                    "Risk register maintained and reviewed",
                    "Vendor assessments documented"
                ]
            }
        ]
        
        # Audit event templates
        self.audit_templates = [
            "{timestamp} | User: {user} | Event: {event_type} | Action: {action} | Result: {result} | Source IP: {ip}",
        ]
        
        self.event_types = [
            ("user_login", "Authentication", ["success", "failure"]),
            ("data_access", "File Access", ["allowed", "denied"]),
            ("config_change", "Configuration Modification", ["completed", "failed"]),
            ("privilege_escalation", "Permission Change", ["granted", "revoked"]),
            ("data_export", "Data Export", ["approved", "blocked"])
        ]
    
    def generate_policy_sample(self) -> Dict[str, Any]:
        """Generate a policy validation sample"""
        template_info = random.choice(self.policy_templates)
        policy_type = template_info["type"]
        
        # Build policy text
        fields = {}
        for key, values in template_info.items():
            if key not in ["type", "template"]:
                fields[key] = random.choice(values)
        
        policy_text = template_info["template"].format(**fields)
        
        # Determine compliance status
        completeness = random.uniform(0.5, 1.0)
        if completeness > 0.9:
            status = "compliant"
        elif completeness > 0.7:
            status = "partial"
        elif completeness > 0.5:
            status = "non_compliant"
        else:
            status = "non_compliant"
        
        return {
            "policy_text": policy_text,
            "policy_type": policy_type,
            "compliance_status": status,
            "completeness": completeness,
            "input_text": f"[POLICY_VALIDATE] {policy_text}",
            "label": status
        }
    
    def generate_control_sample(self) -> Dict[str, Any]:
        """Generate a control assessment sample"""
        template_info = random.choice(self.control_templates)
        category = template_info["category"]
        
        control_name, implementation = random.choice(template_info["controls"])
        
        fields = {
            "control_name": control_name,
            "implementation": implementation
        }
        
        if "testing" in template_info:
            fields["testing"] = random.choice(template_info["testing"])
        if "process" in template_info:
            fields["process"] = implementation
        if "verification" in template_info:
            fields["verification"] = random.choice(template_info["verification"])
        
        control_text = template_info["template"].format(**fields)
        
        # Determine implementation status
        effectiveness = random.uniform(0.3, 1.0)
        if effectiveness > 0.9:
            impl_status = "optimized"
        elif effectiveness > 0.7:
            impl_status = "implemented"
        elif effectiveness > 0.5:
            impl_status = "partial"
        elif effectiveness > 0.3:
            impl_status = "planned"
        else:
            impl_status = "not_implemented"
        
        return {
            "control_text": control_text,
            "control_category": category,
            "implementation_status": impl_status,
            "effectiveness": effectiveness,
            "input_text": f"[CONTROL_ASSESS] {control_text}",
            "label": impl_status
        }
    
    def generate_audit_sample(self) -> Dict[str, Any]:
        """Generate an audit trail sample"""
        event_type, action_type, results = random.choice(self.event_types)
        
        base_time = datetime.now() - timedelta(
            days=random.randint(0, 30),
            hours=random.randint(0, 23),
            minutes=random.randint(0, 59)
        )
        
        users = ["john.doe", "jane.smith", "admin", "service_account", "guest"]
        ips = ["192.168.1.100", "10.0.0.50", "172.16.0.25", "203.0.113.45"]
        
        audit_text = self.audit_templates[0].format(
            timestamp=base_time.strftime("%Y-%m-%d %H:%M:%S"),
            user=random.choice(users),
            event_type=event_type,
            action=action_type,
            result=random.choice(results),
            ip=random.choice(ips)
        )
        
        # Determine if anomalous
        is_anomaly = random.random() < 0.1
        
        return {
            "audit_text": audit_text,
            "event_type": event_type,
            "is_anomaly": is_anomaly,
            "input_text": f"[AUDIT_VALIDATE] {audit_text}",
            "label": "anomaly" if is_anomaly else "normal"
        }
    
    def generate_batch(self, batch_size: int = 32) -> List[Dict[str, Any]]:
        """Generate a batch of training samples"""
        samples = []
        
        for _ in range(batch_size):
            sample_type = random.choice(["policy", "control", "audit"])
            
            if sample_type == "policy":
                samples.append(self.generate_policy_sample())
            elif sample_type == "control":
                samples.append(self.generate_control_sample())
            else:
                samples.append(self.generate_audit_sample())
        
        return samples


# =============================================================================
# Factory Functions
# =============================================================================

def create_compliance_slm(
    pretrained_path: Optional[str] = None,
    config: Optional[ComplianceConfig] = None
) -> ComplianceSLM:
    """Create a Compliance SLM instance"""
    if config is None:
        config = ComplianceConfig()
    
    model = ComplianceSLM(config)
    
    if pretrained_path:
        model.load_pretrained(pretrained_path)
    
    return model


def create_compliance_tokenizer() -> ComplianceTokenizer:
    """Create a Compliance tokenizer instance"""
    return ComplianceTokenizer()


# =============================================================================
# Training Script
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train Compliance SLM")
    parser.add_argument("--output_dir", type=str, default="./compliance_model")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--samples", type=int, default=10000)
    
    args = parser.parse_args()
    
    print("Initializing Compliance SLM training...")
    
    # Create model and tokenizer
    config = ComplianceConfig()
    model = ComplianceSLM(config)
    tokenizer = ComplianceTokenizer()
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Generate training data
    print(f"Generating {args.samples} training samples...")
    generator = ComplianceDataGenerator()
    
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
