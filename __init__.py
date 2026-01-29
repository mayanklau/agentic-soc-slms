"""
Agentic SOC Small Language Models (SLMs)
========================================

Custom-trained transformer models optimized for Security Operations Center tasks.

9 Specialized Agents:
- Detection: Threat detection, MITRE ATT&CK classification, alert generation
- Triage: Alert prioritization, risk scoring, false positive detection  
- Threat Intel: IOC enrichment, threat actor attribution, TTP mapping
- Investigation: Query generation, timeline building, evidence correlation
- Response: Playbook execution, action recommendation, rollback planning
- Hunting: Hypothesis generation, query crafting, anomaly detection
- Forensics: Evidence collection, chain of custody, artifact analysis
- Compliance: Policy validation, regulatory mapping, audit trails
- Orchestrator: Multi-agent coordination, workflow management

Total Parameters: ~610M across all agents
"""

__version__ = "1.0.0"
__author__ = "Agentic SOC Team"

# Shared infrastructure
from .shared import (
    BaseSecuritySLM,
    SecurityTokenizerBase,
    BaseTrainer,
    InferenceEngine,
)

# Agent SLMs
from .detection import DetectionSLM, DetectionTokenizer, create_detection_slm
from .triage import TriageSLM, TriageTokenizer, create_triage_slm
from .threat_intel import ThreatIntelSLM, ThreatIntelTokenizer, create_threat_intel_slm
from .investigation import InvestigationSLM, InvestigationTokenizer, create_investigation_slm
from .response import ResponseSLM, ResponseTokenizer, create_response_slm
from .hunting import HuntingSLM, HuntingTokenizer, create_hunting_slm
from .forensics import ForensicsSLM, ForensicsTokenizer, create_forensics_slm
from .compliance import ComplianceSLM, ComplianceTokenizer, create_compliance_slm
from .orchestrator import OrchestratorSLM, OrchestratorTokenizer, create_orchestrator_slm

# Agent registry for dynamic loading
AGENT_REGISTRY = {
    "detection": {
        "slm_class": DetectionSLM,
        "tokenizer_class": DetectionTokenizer,
        "factory": create_detection_slm,
        "params": "~50M",
        "description": "Threat detection, MITRE ATT&CK classification",
    },
    "triage": {
        "slm_class": TriageSLM,
        "tokenizer_class": TriageTokenizer,
        "factory": create_triage_slm,
        "params": "~50M",
        "description": "Alert prioritization, risk scoring",
    },
    "threat_intel": {
        "slm_class": ThreatIntelSLM,
        "tokenizer_class": ThreatIntelTokenizer,
        "factory": create_threat_intel_slm,
        "params": "~90M",
        "description": "IOC enrichment, threat actor attribution",
    },
    "investigation": {
        "slm_class": InvestigationSLM,
        "tokenizer_class": InvestigationTokenizer,
        "factory": create_investigation_slm,
        "params": "~65M",
        "description": "Query generation, timeline building",
    },
    "response": {
        "slm_class": ResponseSLM,
        "tokenizer_class": ResponseTokenizer,
        "factory": create_response_slm,
        "params": "~70M",
        "description": "Playbook execution, action recommendation",
    },
    "hunting": {
        "slm_class": HuntingSLM,
        "tokenizer_class": HuntingTokenizer,
        "factory": create_hunting_slm,
        "params": "~75M",
        "description": "Hypothesis generation, query crafting",
    },
    "forensics": {
        "slm_class": ForensicsSLM,
        "tokenizer_class": ForensicsTokenizer,
        "factory": create_forensics_slm,
        "params": "~70M",
        "description": "Evidence collection, artifact analysis",
    },
    "compliance": {
        "slm_class": ComplianceSLM,
        "tokenizer_class": ComplianceTokenizer,
        "factory": create_compliance_slm,
        "params": "~55M",
        "description": "Policy validation, regulatory mapping",
    },
    "orchestrator": {
        "slm_class": OrchestratorSLM,
        "tokenizer_class": OrchestratorTokenizer,
        "factory": create_orchestrator_slm,
        "params": "~85M",
        "description": "Multi-agent coordination, workflow management",
    },
}

__all__ = [
    # Version
    "__version__",
    # Shared
    "BaseSecuritySLM",
    "SecurityTokenizerBase", 
    "BaseTrainer",
    "InferenceEngine",
    # Detection
    "DetectionSLM",
    "DetectionTokenizer",
    "create_detection_slm",
    # Triage
    "TriageSLM",
    "TriageTokenizer",
    "create_triage_slm",
    # Threat Intel
    "ThreatIntelSLM",
    "ThreatIntelTokenizer",
    "create_threat_intel_slm",
    # Investigation
    "InvestigationSLM",
    "InvestigationTokenizer",
    "create_investigation_slm",
    # Response
    "ResponseSLM",
    "ResponseTokenizer",
    "create_response_slm",
    # Hunting
    "HuntingSLM",
    "HuntingTokenizer",
    "create_hunting_slm",
    # Forensics
    "ForensicsSLM",
    "ForensicsTokenizer",
    "create_forensics_slm",
    # Compliance
    "ComplianceSLM",
    "ComplianceTokenizer",
    "create_compliance_slm",
    # Orchestrator
    "OrchestratorSLM",
    "OrchestratorTokenizer",
    "create_orchestrator_slm",
    # Registry
    "AGENT_REGISTRY",
]
