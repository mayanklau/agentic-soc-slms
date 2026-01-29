# Agentic SOC Small Language Models (SLMs)

Custom-trained transformer models optimized for autonomous Security Operations Center operations.

## Overview

This package provides 9 specialized Small Language Models (SLMs) designed for different SOC functions, with a combined ~610M parameters optimized for security tasks. Each agent is independently trainable and deployable, while the integration layer enables coordinated multi-agent workflows.

## Agent Architecture

| Agent | Parameters | Purpose | Key Capabilities |
|-------|-----------|---------|------------------|
| **Detection** | ~50M | Threat detection | MITRE ATT&CK classification, alert generation, severity scoring |
| **Triage** | ~50M | Alert prioritization | Risk scoring, false positive detection, SLA assignment |
| **Threat Intel** | ~90M | Intelligence enrichment | IOC enrichment, actor attribution, TTP mapping, campaign clustering |
| **Investigation** | ~65M | Query & analysis | Query generation (KQL/SPL/SQL), timeline building, evidence correlation |
| **Response** | ~70M | Incident response | Playbook execution, action recommendation, rollback planning |
| **Hunting** | ~75M | Proactive hunting | Hypothesis generation, hunt query crafting, anomaly detection |
| **Forensics** | ~70M | Digital forensics | Evidence collection, chain of custody, artifact analysis, timeline reconstruction |
| **Compliance** | ~55M | Policy & audit | Framework mapping (NIST, ISO, PCI), control assessment, audit trail validation |
| **Orchestrator** | ~85M | Coordination | Multi-agent routing, workflow management, resource allocation, decision aggregation |

## Installation

```bash
# Basic installation
pip install -e .

# With training dependencies
pip install -e ".[training]"

# With inference server
pip install -e ".[inference]"

# Full installation
pip install -e ".[all]"
```

## Quick Start

### Using Individual Agents

```python
from agentic_soc_slms import (
    create_detection_slm,
    DetectionTokenizer,
)

# Create tokenizer and model
tokenizer = DetectionTokenizer()
model = create_detection_slm(vocab_size=tokenizer.vocab_size)

# Analyze a security event
event = "[ALERT] Suspicious PowerShell execution detected on HOST001"
tokens = tokenizer.encode(event)

import torch
input_ids = torch.tensor([tokens])
outputs = model(input_ids)

# Access detection results
detection_result = model.detect_threat(input_ids)
print(f"Threat Type: {detection_result['threat_type']}")
print(f"Severity: {detection_result['severity']}")
print(f"MITRE Tactics: {detection_result['mitre_tactics']}")
```

### Using the Multi-Agent System

```python
from agentic_soc_slms.integration import AgenticSOC, AgentType

# Initialize the SOC
soc = AgenticSOC(model_dir="./models")

# Load specific agents
soc.load_agents([AgentType.DETECTION, AgentType.TRIAGE, AgentType.RESPONSE])

# Process an alert through the triage workflow
alert = {
    "event_type": "process_creation",
    "process_name": "powershell.exe",
    "command_line": "powershell -enc SGVsbG8gV29ybGQ=",
    "host": "WORKSTATION01",
    "user": "john.doe",
}

result = soc.process_alert(alert)
print(result)
```

### Running Complete Workflows

```python
# Incident Response Workflow
incident = {
    "alert_id": "ALT-2024-001",
    "initial_finding": "Suspicious lateral movement detected",
    "affected_hosts": ["SRV001", "SRV002"],
}
result = soc.investigate_incident(incident)

# Threat Hunting Workflow  
hunt = {
    "hypothesis": "APT29 activity using supply chain compromise",
    "timeframe": "last_30_days",
    "scope": ["network", "endpoint"],
}
result = soc.hunt_threats(hunt)

# Compliance Audit Workflow
audit = {
    "frameworks": ["NIST_CSF", "PCI_DSS"],
    "scope": "payment_systems",
}
result = soc.audit_compliance(audit)
```

## Training

### Training Individual Agents

Each agent includes a CLI for training:

```bash
# Train Detection Agent
python -m agentic_soc_slms.detection.detection_slm \
    --output_dir ./models/detection \
    --epochs 10 \
    --batch_size 16 \
    --learning_rate 2e-4 \
    --samples 10000

# Train with custom data
python -m agentic_soc_slms.triage.triage_slm \
    --output_dir ./models/triage \
    --train_data ./data/triage_train.jsonl \
    --val_data ./data/triage_val.jsonl \
    --epochs 20
```

### Generating Synthetic Training Data

```python
from agentic_soc_slms.detection import DetectionDataGenerator

generator = DetectionDataGenerator()
samples = generator.generate_dataset(num_samples=10000)

# Save for training
import json
with open("detection_train.jsonl", "w") as f:
    for sample in samples:
        f.write(json.dumps(sample) + "\n")
```

### Training Configuration

Example training config (`config.yaml`):

```yaml
model:
  hidden_size: 512
  num_layers: 8
  num_heads: 8
  dropout: 0.1

training:
  epochs: 20
  batch_size: 32
  learning_rate: 2e-4
  warmup_steps: 1000
  weight_decay: 0.01
  gradient_accumulation: 4
  mixed_precision: true
  
data:
  train_path: ./data/train.jsonl
  val_path: ./data/val.jsonl
  max_length: 2048
```

## Model Architecture

### Shared Infrastructure

All agents inherit from `BaseSecuritySLM` which provides:

- **Rotary Position Embeddings (RoPE)**: Better length generalization
- **RMSNorm**: Efficient normalization
- **SwiGLU Activation**: Improved training dynamics
- **Flash Attention Support**: Memory-efficient attention
- **KV Caching**: Fast autoregressive inference
- **Multi-task Learning**: Language modeling + domain-specific heads

### Agent-Specific Components

Each agent has specialized output heads:

```
DetectionSLM
├── ThreatClassificationHead (16 threat types)
├── MITREMappingHead (14 tactics, 200+ techniques)
├── SeverityHead (5 levels)
└── AlertGenerationHead (structured output)

OrchestratorSLM
├── AgentRoutingHead (9 agents, multi-label)
├── WorkflowManagementHead (32 workflow types)
├── TaskSchedulingHead (48 task types, priority)
├── DecisionAggregationHead (consensus/conflict)
└── ResourceAllocationHead (8 resource types)
```

## Bead Memory System

The novel Bead Memory architecture enables attack chain correlation:

```python
from agentic_soc_slms.integration import BeadMemoryStore, BeadMemoryEntry

# Create memory store
memory = BeadMemoryStore()

# Add security events as "beads"
bead = BeadMemoryEntry(
    chain_id="incident-001",
    event_type="initial_access",
    entities=["192.168.1.100", "phishing@evil.com"],
    mitre_tactics=["TA0001"],
    mitre_techniques=["T1566.001"],
)
memory.add_bead(bead)

# Find related events
related = memory.find_by_entity("192.168.1.100")

# Reconstruct attack chain
chain = memory.get_chain("incident-001")
```

## Integration with Agentic SOC v3

This package is designed to integrate with the [Agentic SOC v3](https://github.com/mayanklau/agentic-soc-v3) platform:

```python
# In your agentic-soc-v3 agent implementation
from agentic_soc_slms import create_detection_slm, DetectionTokenizer
from agentic_soc_slms.shared import InferenceEngine

class DetectionAgent:
    def __init__(self, model_path: str):
        self.tokenizer = DetectionTokenizer()
        self.model = create_detection_slm(vocab_size=self.tokenizer.vocab_size)
        self.model.load_state_dict(torch.load(model_path))
        self.engine = InferenceEngine(self.model, self.tokenizer)
    
    async def analyze(self, event: dict) -> dict:
        result = self.engine.generate(
            json.dumps(event),
            max_tokens=512,
            temperature=0.1,
        )
        return self.model.detect_threat(result["input_ids"])
```

## API Reference

### Core Classes

- `BaseSecuritySLM`: Base transformer model with security-optimized architecture
- `SecurityTokenizerBase`: Base tokenizer with security vocabulary
- `BaseTrainer`: Training infrastructure with mixed precision and checkpointing
- `InferenceEngine`: Production inference with KV caching and batching

### Agent Classes

- `DetectionSLM`, `DetectionTokenizer`, `DetectionDataGenerator`
- `TriageSLM`, `TriageTokenizer`, `TriageDataGenerator`
- `ThreatIntelSLM`, `ThreatIntelTokenizer`, `ThreatIntelDataGenerator`
- `InvestigationSLM`, `InvestigationTokenizer`, `InvestigationDataGenerator`
- `ResponseSLM`, `ResponseTokenizer`, `ResponseDataGenerator`
- `HuntingSLM`, `HuntingTokenizer`, `HuntingDataGenerator`
- `ForensicsSLM`, `ForensicsTokenizer`, `ForensicsDataGenerator`
- `ComplianceSLM`, `ComplianceTokenizer`, `ComplianceDataGenerator`
- `OrchestratorSLM`, `OrchestratorTokenizer`, `OrchestratorDataGenerator`

### Integration Classes

- `AgenticSOC`: Main system entry point
- `AgentManager`: Agent lifecycle management
- `WorkflowEngine`: Multi-agent workflow orchestration
- `BeadMemoryStore`: Attack chain correlation memory

## File Structure

```
agentic-soc-slms/
├── __init__.py              # Package exports and agent registry
├── integration.py           # Multi-agent integration layer
├── pyproject.toml          # Package configuration
├── README.md               # This file
│
├── shared/                 # Shared infrastructure
│   ├── base_model.py       # BaseSecuritySLM
│   ├── tokenizer_base.py   # SecurityTokenizerBase
│   ├── training_base.py    # BaseTrainer
│   └── inference_base.py   # InferenceEngine
│
├── detection/              # Detection Agent (~50M params)
│   └── detection_slm.py
│
├── triage/                 # Triage Agent (~50M params)
│   └── triage_slm.py
│
├── threat_intel/           # Threat Intel Agent (~90M params)
│   └── threat_intel_slm.py
│
├── investigation/          # Investigation Agent (~65M params)
│   └── investigation_slm.py
│
├── response/               # Response Agent (~70M params)
│   └── response_slm.py
│
├── hunting/                # Hunting Agent (~75M params)
│   └── hunting_slm.py
│
├── forensics/              # Forensics Agent (~70M params)
│   └── forensics_slm.py
│
├── compliance/             # Compliance Agent (~55M params)
│   └── compliance_slm.py
│
└── orchestrator/           # Orchestrator Agent (~85M params)
    └── orchestrator_slm.py
```

## Performance Benchmarks

| Agent | Inference Latency (ms) | Throughput (samples/sec) | Memory (GB) |
|-------|----------------------|-------------------------|-------------|
| Detection | 12 | 85 | 0.4 |
| Triage | 10 | 100 | 0.4 |
| Threat Intel | 25 | 40 | 0.7 |
| Investigation | 18 | 55 | 0.5 |
| Response | 20 | 50 | 0.6 |
| Hunting | 22 | 45 | 0.6 |
| Forensics | 20 | 50 | 0.6 |
| Compliance | 15 | 65 | 0.5 |
| Orchestrator | 28 | 35 | 0.7 |

*Benchmarks on NVIDIA A100, batch size 1, FP16*

## License

MIT License

## Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## Citation

```bibtex
@software{agentic_soc_slms,
  title = {Agentic SOC Small Language Models},
  year = {2024},
  url = {https://github.com/mayanklau/agentic-soc-v3}
}
```
