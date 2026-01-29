"""
Agentic SOC Multi-Agent Integration Module
==========================================

Provides unified interface for coordinating all 9 specialized SLM agents
in a cohesive Security Operations Center workflow.

Features:
- Unified agent loading and management
- Inter-agent communication protocols
- Workflow orchestration with Bead Memory integration
- OCSF-normalized data handling
- Production deployment utilities
"""

import os
import json
import logging
from typing import Dict, List, Optional, Any, Union, Tuple
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
import torch
import torch.nn as nn
from datetime import datetime
import uuid

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AgentType(Enum):
    """Enumeration of all SOC agent types."""
    DETECTION = "detection"
    TRIAGE = "triage"
    THREAT_INTEL = "threat_intel"
    INVESTIGATION = "investigation"
    RESPONSE = "response"
    HUNTING = "hunting"
    FORENSICS = "forensics"
    COMPLIANCE = "compliance"
    ORCHESTRATOR = "orchestrator"


class MessageType(Enum):
    """Inter-agent message types."""
    ALERT = "alert"
    ENRICHMENT_REQUEST = "enrichment_request"
    ENRICHMENT_RESPONSE = "enrichment_response"
    TASK_ASSIGNMENT = "task_assignment"
    TASK_RESULT = "task_result"
    ESCALATION = "escalation"
    STATUS_UPDATE = "status_update"
    QUERY_REQUEST = "query_request"
    QUERY_RESPONSE = "query_response"
    EVIDENCE = "evidence"
    DECISION = "decision"


class Priority(Enum):
    """Task/alert priority levels."""
    P1_CRITICAL = 1
    P2_HIGH = 2
    P3_MEDIUM = 3
    P4_LOW = 4
    P5_INFORMATIONAL = 5


@dataclass
class AgentMessage:
    """Standard message format for inter-agent communication."""
    message_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    source_agent: AgentType = None
    target_agent: AgentType = None
    message_type: MessageType = None
    priority: Priority = Priority.P3_MEDIUM
    payload: Dict[str, Any] = field(default_factory=dict)
    correlation_id: Optional[str] = None  # Links related messages
    bead_id: Optional[str] = None  # Bead Memory chain reference
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return {
            "message_id": self.message_id,
            "timestamp": self.timestamp,
            "source_agent": self.source_agent.value if self.source_agent else None,
            "target_agent": self.target_agent.value if self.target_agent else None,
            "message_type": self.message_type.value if self.message_type else None,
            "priority": self.priority.value if self.priority else None,
            "payload": self.payload,
            "correlation_id": self.correlation_id,
            "bead_id": self.bead_id,
            "metadata": self.metadata,
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> "AgentMessage":
        return cls(
            message_id=data.get("message_id", str(uuid.uuid4())),
            timestamp=data.get("timestamp", datetime.utcnow().isoformat()),
            source_agent=AgentType(data["source_agent"]) if data.get("source_agent") else None,
            target_agent=AgentType(data["target_agent"]) if data.get("target_agent") else None,
            message_type=MessageType(data["message_type"]) if data.get("message_type") else None,
            priority=Priority(data["priority"]) if data.get("priority") else Priority.P3_MEDIUM,
            payload=data.get("payload", {}),
            correlation_id=data.get("correlation_id"),
            bead_id=data.get("bead_id"),
            metadata=data.get("metadata", {}),
        )


@dataclass
class BeadMemoryEntry:
    """
    Bead Memory entry for attack chain correlation.
    
    Beads link related security events across time and agents,
    enabling reconstruction of complete attack narratives.
    """
    bead_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    chain_id: str = None  # Parent attack chain
    sequence_num: int = 0
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    event_type: str = None
    agent_source: AgentType = None
    entities: List[str] = field(default_factory=list)  # IOCs, users, hosts
    mitre_tactics: List[str] = field(default_factory=list)
    mitre_techniques: List[str] = field(default_factory=list)
    confidence: float = 0.0
    evidence_refs: List[str] = field(default_factory=list)
    related_beads: List[str] = field(default_factory=list)
    embedding: Optional[torch.Tensor] = None
    
    def to_dict(self) -> Dict:
        return {
            "bead_id": self.bead_id,
            "chain_id": self.chain_id,
            "sequence_num": self.sequence_num,
            "timestamp": self.timestamp,
            "event_type": self.event_type,
            "agent_source": self.agent_source.value if self.agent_source else None,
            "entities": self.entities,
            "mitre_tactics": self.mitre_tactics,
            "mitre_techniques": self.mitre_techniques,
            "confidence": self.confidence,
            "evidence_refs": self.evidence_refs,
            "related_beads": self.related_beads,
        }


class BeadMemoryStore:
    """
    Bead Memory storage and retrieval system.
    
    Implements the novel memory architecture for correlating
    attack chains across time and agent interactions.
    """
    
    def __init__(self, embedding_dim: int = 512):
        self.beads: Dict[str, BeadMemoryEntry] = {}
        self.chains: Dict[str, List[str]] = {}  # chain_id -> [bead_ids]
        self.entity_index: Dict[str, List[str]] = {}  # entity -> [bead_ids]
        self.embedding_dim = embedding_dim
        
    def add_bead(self, bead: BeadMemoryEntry) -> str:
        """Add a bead to memory and update indices."""
        self.beads[bead.bead_id] = bead
        
        # Update chain index
        if bead.chain_id:
            if bead.chain_id not in self.chains:
                self.chains[bead.chain_id] = []
            self.chains[bead.chain_id].append(bead.bead_id)
        
        # Update entity index
        for entity in bead.entities:
            if entity not in self.entity_index:
                self.entity_index[entity] = []
            self.entity_index[entity].append(bead.bead_id)
        
        return bead.bead_id
    
    def get_bead(self, bead_id: str) -> Optional[BeadMemoryEntry]:
        """Retrieve a bead by ID."""
        return self.beads.get(bead_id)
    
    def get_chain(self, chain_id: str) -> List[BeadMemoryEntry]:
        """Retrieve all beads in an attack chain, ordered by sequence."""
        bead_ids = self.chains.get(chain_id, [])
        beads = [self.beads[bid] for bid in bead_ids if bid in self.beads]
        return sorted(beads, key=lambda b: b.sequence_num)
    
    def find_by_entity(self, entity: str) -> List[BeadMemoryEntry]:
        """Find all beads related to an entity (IOC, user, host)."""
        bead_ids = self.entity_index.get(entity, [])
        return [self.beads[bid] for bid in bead_ids if bid in self.beads]
    
    def find_related(self, bead_id: str, max_hops: int = 2) -> List[BeadMemoryEntry]:
        """Find beads related through entity overlap or explicit links."""
        visited = set()
        to_visit = [bead_id]
        related = []
        
        for _ in range(max_hops):
            next_visit = []
            for bid in to_visit:
                if bid in visited:
                    continue
                visited.add(bid)
                
                bead = self.beads.get(bid)
                if not bead:
                    continue
                
                related.append(bead)
                
                # Add explicitly related beads
                next_visit.extend(bead.related_beads)
                
                # Add entity-related beads
                for entity in bead.entities:
                    next_visit.extend(self.entity_index.get(entity, []))
            
            to_visit = [b for b in next_visit if b not in visited]
        
        return related
    
    def similarity_search(
        self, 
        query_embedding: torch.Tensor, 
        top_k: int = 10
    ) -> List[Tuple[BeadMemoryEntry, float]]:
        """Find similar beads using embedding similarity."""
        results = []
        for bead in self.beads.values():
            if bead.embedding is not None:
                sim = torch.cosine_similarity(
                    query_embedding.unsqueeze(0),
                    bead.embedding.unsqueeze(0)
                ).item()
                results.append((bead, sim))
        
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]


class AgentManager:
    """
    Manages loading, initialization, and lifecycle of all SLM agents.
    """
    
    def __init__(
        self,
        model_dir: str = "./models",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        load_on_demand: bool = True,
    ):
        self.model_dir = Path(model_dir)
        self.device = device
        self.load_on_demand = load_on_demand
        self.agents: Dict[AgentType, Any] = {}
        self.tokenizers: Dict[AgentType, Any] = {}
        self.inference_engines: Dict[AgentType, Any] = {}
        
        # Import agent modules
        self._import_modules()
        
    def _import_modules(self):
        """Dynamically import agent modules."""
        from . import AGENT_REGISTRY
        self.registry = AGENT_REGISTRY
        
    def load_agent(self, agent_type: AgentType) -> bool:
        """Load a specific agent and its tokenizer."""
        agent_name = agent_type.value
        
        if agent_type in self.agents:
            logger.info(f"Agent {agent_name} already loaded")
            return True
            
        if agent_name not in self.registry:
            logger.error(f"Unknown agent type: {agent_name}")
            return False
        
        reg = self.registry[agent_name]
        model_path = self.model_dir / agent_name
        
        try:
            # Create tokenizer
            tokenizer = reg["tokenizer_class"]()
            self.tokenizers[agent_type] = tokenizer
            
            # Create model using factory
            model = reg["factory"](vocab_size=tokenizer.vocab_size)
            
            # Load weights if available
            weights_path = model_path / "model.pt"
            if weights_path.exists():
                state_dict = torch.load(weights_path, map_location=self.device)
                model.load_state_dict(state_dict)
                logger.info(f"Loaded weights for {agent_name} from {weights_path}")
            else:
                logger.warning(f"No weights found for {agent_name}, using random init")
            
            model = model.to(self.device)
            model.eval()
            self.agents[agent_type] = model
            
            logger.info(f"Successfully loaded {agent_name} agent")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load {agent_name}: {e}")
            return False
    
    def load_all(self) -> Dict[AgentType, bool]:
        """Load all agents."""
        results = {}
        for agent_type in AgentType:
            results[agent_type] = self.load_agent(agent_type)
        return results
    
    def get_agent(self, agent_type: AgentType) -> Optional[Any]:
        """Get a loaded agent, loading on demand if configured."""
        if agent_type not in self.agents and self.load_on_demand:
            self.load_agent(agent_type)
        return self.agents.get(agent_type)
    
    def get_tokenizer(self, agent_type: AgentType) -> Optional[Any]:
        """Get tokenizer for an agent."""
        return self.tokenizers.get(agent_type)
    
    def unload_agent(self, agent_type: AgentType):
        """Unload an agent to free memory."""
        if agent_type in self.agents:
            del self.agents[agent_type]
            if agent_type in self.inference_engines:
                del self.inference_engines[agent_type]
            torch.cuda.empty_cache()
            logger.info(f"Unloaded {agent_type.value} agent")


class WorkflowEngine:
    """
    Orchestrates multi-agent workflows for SOC operations.
    
    Supports predefined workflows and dynamic routing based
    on the Orchestrator agent's decisions.
    """
    
    # Predefined workflow templates
    WORKFLOWS = {
        "incident_response": [
            (AgentType.DETECTION, "detect"),
            (AgentType.TRIAGE, "prioritize"),
            (AgentType.THREAT_INTEL, "enrich"),
            (AgentType.INVESTIGATION, "investigate"),
            (AgentType.FORENSICS, "collect_evidence"),
            (AgentType.RESPONSE, "respond"),
            (AgentType.COMPLIANCE, "validate"),
        ],
        "threat_hunting": [
            (AgentType.THREAT_INTEL, "gather_intel"),
            (AgentType.HUNTING, "generate_hypothesis"),
            (AgentType.HUNTING, "craft_queries"),
            (AgentType.INVESTIGATION, "execute_queries"),
            (AgentType.DETECTION, "create_detection"),
        ],
        "compliance_audit": [
            (AgentType.COMPLIANCE, "assess_controls"),
            (AgentType.COMPLIANCE, "map_frameworks"),
            (AgentType.FORENSICS, "collect_audit_evidence"),
            (AgentType.COMPLIANCE, "generate_report"),
        ],
        "alert_triage": [
            (AgentType.DETECTION, "analyze_alert"),
            (AgentType.TRIAGE, "calculate_risk"),
            (AgentType.THREAT_INTEL, "check_iocs"),
            (AgentType.TRIAGE, "make_decision"),
        ],
    }
    
    def __init__(
        self,
        agent_manager: AgentManager,
        bead_memory: BeadMemoryStore,
    ):
        self.agent_manager = agent_manager
        self.bead_memory = bead_memory
        self.message_queue: List[AgentMessage] = []
        self.workflow_state: Dict[str, Any] = {}
        
    def start_workflow(
        self,
        workflow_name: str,
        initial_data: Dict[str, Any],
        correlation_id: Optional[str] = None,
    ) -> str:
        """Start a predefined workflow."""
        if workflow_name not in self.WORKFLOWS:
            raise ValueError(f"Unknown workflow: {workflow_name}")
        
        workflow_id = str(uuid.uuid4())
        correlation_id = correlation_id or workflow_id
        
        self.workflow_state[workflow_id] = {
            "name": workflow_name,
            "status": "running",
            "current_step": 0,
            "steps": self.WORKFLOWS[workflow_name],
            "data": initial_data,
            "results": [],
            "correlation_id": correlation_id,
            "started_at": datetime.utcnow().isoformat(),
        }
        
        logger.info(f"Started workflow {workflow_name} with ID {workflow_id}")
        return workflow_id
    
    def execute_step(self, workflow_id: str) -> Optional[Dict[str, Any]]:
        """Execute the next step in a workflow."""
        if workflow_id not in self.workflow_state:
            logger.error(f"Unknown workflow ID: {workflow_id}")
            return None
        
        state = self.workflow_state[workflow_id]
        
        if state["status"] != "running":
            logger.warning(f"Workflow {workflow_id} is not running")
            return None
        
        if state["current_step"] >= len(state["steps"]):
            state["status"] = "completed"
            state["completed_at"] = datetime.utcnow().isoformat()
            return {"status": "completed", "results": state["results"]}
        
        agent_type, action = state["steps"][state["current_step"]]
        
        # Get agent
        agent = self.agent_manager.get_agent(agent_type)
        tokenizer = self.agent_manager.get_tokenizer(agent_type)
        
        if not agent or not tokenizer:
            logger.error(f"Failed to get agent {agent_type.value}")
            state["status"] = "failed"
            return {"status": "failed", "error": f"Agent {agent_type.value} unavailable"}
        
        # Execute action (simplified - in production would call specific methods)
        try:
            result = self._execute_agent_action(
                agent, tokenizer, agent_type, action, state["data"]
            )
            
            # Create bead for this step
            bead = BeadMemoryEntry(
                chain_id=state["correlation_id"],
                sequence_num=state["current_step"],
                event_type=f"{agent_type.value}:{action}",
                agent_source=agent_type,
                confidence=result.get("confidence", 0.0),
            )
            self.bead_memory.add_bead(bead)
            
            state["results"].append({
                "step": state["current_step"],
                "agent": agent_type.value,
                "action": action,
                "result": result,
                "bead_id": bead.bead_id,
            })
            
            # Update data for next step
            state["data"].update(result.get("output", {}))
            state["current_step"] += 1
            
            return {"status": "step_completed", "result": result}
            
        except Exception as e:
            logger.error(f"Step execution failed: {e}")
            state["status"] = "failed"
            return {"status": "failed", "error": str(e)}
    
    def _execute_agent_action(
        self,
        agent: nn.Module,
        tokenizer: Any,
        agent_type: AgentType,
        action: str,
        data: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Execute a specific action on an agent."""
        # Tokenize input
        input_text = json.dumps(data)
        tokens = tokenizer.encode(input_text)
        input_ids = torch.tensor([tokens]).to(self.agent_manager.device)
        
        # Forward pass
        with torch.no_grad():
            outputs = agent(input_ids)
        
        # Extract results based on agent type
        result = {
            "agent": agent_type.value,
            "action": action,
            "confidence": 0.8,  # Placeholder
            "output": {},
        }
        
        return result
    
    def run_workflow_to_completion(
        self,
        workflow_name: str,
        initial_data: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Run a complete workflow synchronously."""
        workflow_id = self.start_workflow(workflow_name, initial_data)
        
        while True:
            result = self.execute_step(workflow_id)
            if result["status"] in ("completed", "failed"):
                return {
                    "workflow_id": workflow_id,
                    "final_status": result["status"],
                    "state": self.workflow_state[workflow_id],
                }


class AgenticSOC:
    """
    Main entry point for the Agentic SOC system.
    
    Integrates all components:
    - 9 specialized SLM agents
    - Bead Memory for attack chain correlation
    - Workflow orchestration
    - Inter-agent communication
    """
    
    def __init__(
        self,
        model_dir: str = "./models",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.device = device
        
        # Initialize components
        self.bead_memory = BeadMemoryStore()
        self.agent_manager = AgentManager(model_dir=model_dir, device=device)
        self.workflow_engine = WorkflowEngine(self.agent_manager, self.bead_memory)
        
        logger.info(f"Agentic SOC initialized on device: {device}")
    
    def load_agents(self, agents: Optional[List[AgentType]] = None):
        """Load specified agents or all if none specified."""
        if agents is None:
            return self.agent_manager.load_all()
        return {a: self.agent_manager.load_agent(a) for a in agents}
    
    def process_alert(self, alert_data: Dict[str, Any]) -> Dict[str, Any]:
        """Process a security alert through the triage workflow."""
        return self.workflow_engine.run_workflow_to_completion(
            "alert_triage", alert_data
        )
    
    def investigate_incident(self, incident_data: Dict[str, Any]) -> Dict[str, Any]:
        """Run full incident response workflow."""
        return self.workflow_engine.run_workflow_to_completion(
            "incident_response", incident_data
        )
    
    def hunt_threats(self, hunt_params: Dict[str, Any]) -> Dict[str, Any]:
        """Execute threat hunting workflow."""
        return self.workflow_engine.run_workflow_to_completion(
            "threat_hunting", hunt_params
        )
    
    def audit_compliance(self, audit_scope: Dict[str, Any]) -> Dict[str, Any]:
        """Run compliance audit workflow."""
        return self.workflow_engine.run_workflow_to_completion(
            "compliance_audit", audit_scope
        )
    
    def get_attack_chain(self, chain_id: str) -> List[Dict]:
        """Retrieve complete attack chain from Bead Memory."""
        beads = self.bead_memory.get_chain(chain_id)
        return [b.to_dict() for b in beads]
    
    def find_related_events(self, entity: str) -> List[Dict]:
        """Find all events related to an entity."""
        beads = self.bead_memory.find_by_entity(entity)
        return [b.to_dict() for b in beads]


# Convenience function for quick setup
def create_agentic_soc(
    model_dir: str = "./models",
    device: str = None,
    preload_agents: bool = False,
) -> AgenticSOC:
    """
    Create and optionally initialize the Agentic SOC system.
    
    Args:
        model_dir: Directory containing trained model weights
        device: Compute device ('cuda' or 'cpu')
        preload_agents: Whether to load all agents immediately
        
    Returns:
        Configured AgenticSOC instance
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    soc = AgenticSOC(model_dir=model_dir, device=device)
    
    if preload_agents:
        soc.load_agents()
    
    return soc


if __name__ == "__main__":
    # Demo usage
    print("Agentic SOC Multi-Agent System")
    print("=" * 50)
    
    # Create system
    soc = create_agentic_soc(preload_agents=False)
    
    # Load specific agents
    print("\nLoading agents...")
    soc.load_agents([AgentType.DETECTION, AgentType.TRIAGE])
    
    # Process sample alert
    sample_alert = {
        "event_type": "network_connection",
        "source_ip": "192.168.1.100",
        "dest_ip": "10.0.0.50",
        "dest_port": 443,
        "timestamp": datetime.utcnow().isoformat(),
    }
    
    print(f"\nProcessing alert: {sample_alert}")
    # result = soc.process_alert(sample_alert)
    # print(f"Result: {result}")
    
    print("\nAgentic SOC ready for operations!")
