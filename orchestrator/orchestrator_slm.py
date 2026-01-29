"""
Orchestrator Agent SLM - Multi-Agent Coordination, Workflow Management, Resource Allocation

This SLM specializes in:
- Coordinating activities across multiple security agents
- Workflow orchestration and task routing
- Resource allocation and load balancing
- Priority management and scheduling
- Inter-agent communication handling
- Decision aggregation from multiple agents
- Escalation and handoff management
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
import json
import random
from datetime import datetime, timedelta
from collections import defaultdict
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shared.base_model import BaseSecuritySLM, SLMConfig
from shared.tokenizer_base import SecurityTokenizerBase, TokenizerConfig
from shared.training_base import BaseTrainer, TrainingConfig, SyntheticDataGenerator


# =============================================================================
# Orchestrator-Specific Configuration
# =============================================================================

@dataclass
class OrchestratorConfig(SLMConfig):
    """Configuration for Orchestrator SLM"""
    hidden_size: int = 704
    num_layers: int = 10
    num_attention_heads: int = 11
    intermediate_size: int = 2816
    max_position_embeddings: int = 4096  # Longer context for multi-agent state
    
    # Orchestration-specific
    num_agents: int = 9  # Number of agents to coordinate
    num_workflow_types: int = 32  # Types of workflows
    num_task_types: int = 48  # Types of tasks
    num_priority_levels: int = 5  # P1-P5
    
    # Coordination parameters
    max_parallel_tasks: int = 16  # Maximum parallel tasks
    agent_state_dim: int = 128  # Dimension for agent state encoding
    workflow_embedding_dim: int = 256  # Workflow representation
    
    def __post_init__(self):
        super().__post_init__()
        self.model_type = "orchestrator_slm"


# =============================================================================
# Orchestrator-Specific Attention Heads
# =============================================================================

class AgentRoutingHead(nn.Module):
    """Routes tasks to appropriate agents"""
    
    def __init__(self, config: OrchestratorConfig):
        super().__init__()
        self.config = config
        
        # Agent definitions
        self.agents = [
            "detection", "triage", "threat_intel", "investigation",
            "response", "hunting", "forensics", "compliance", "orchestrator"
        ]
        
        # Multi-label agent routing (task may need multiple agents)
        self.agent_router = nn.Sequential(
            nn.Linear(config.hidden_size, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, len(self.agents))
        )
        
        # Primary agent selection
        self.primary_agent = nn.Sequential(
            nn.Linear(config.hidden_size, 128),
            nn.GELU(),
            nn.Linear(128, len(self.agents))
        )
        
        # Routing confidence
        self.routing_confidence = nn.Sequential(
            nn.Linear(config.hidden_size, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        # Agent capability matching
        self.capability_matcher = nn.Sequential(
            nn.Linear(config.hidden_size, config.agent_state_dim),
            nn.GELU()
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
            "agent_logits": self.agent_router(pooled),
            "primary_agent_logits": self.primary_agent(pooled),
            "routing_confidence": self.routing_confidence(pooled).squeeze(-1),
            "capability_embedding": self.capability_matcher(pooled)
        }


class WorkflowManagementHead(nn.Module):
    """Manages workflow orchestration"""
    
    def __init__(self, config: OrchestratorConfig):
        super().__init__()
        self.config = config
        
        # Workflow types
        self.workflow_types = [
            "incident_response", "threat_hunting", "vulnerability_assessment",
            "compliance_audit", "forensic_investigation", "malware_analysis",
            "threat_intel_enrichment", "alert_triage", "containment",
            "eradication", "recovery", "post_incident_review",
            "continuous_monitoring", "risk_assessment", "policy_validation",
            "security_awareness", "penetration_test", "red_team_exercise",
            "tabletop_exercise", "disaster_recovery", "business_continuity",
            "vendor_assessment", "access_review", "configuration_audit",
            "log_analysis", "network_forensics", "endpoint_investigation",
            "cloud_security_review", "identity_audit", "encryption_audit",
            "backup_verification", "patch_management"
        ]
        
        # Workflow type classifier
        self.workflow_classifier = nn.Sequential(
            nn.Linear(config.hidden_size, 256),
            nn.GELU(),
            nn.Linear(256, len(self.workflow_types))
        )
        
        # Workflow state (in_progress, blocked, completed, failed)
        self.workflow_state = nn.Sequential(
            nn.Linear(config.hidden_size, 64),
            nn.GELU(),
            nn.Linear(64, 4)
        )
        
        # Workflow progress estimation
        self.progress_estimator = nn.Sequential(
            nn.Linear(config.hidden_size, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        # Next step prediction
        self.next_step_predictor = nn.Sequential(
            nn.Linear(config.hidden_size, 256),
            nn.GELU(),
            nn.Linear(256, config.num_task_types)
        )
        
        # Workflow embedding for similarity/clustering
        self.workflow_encoder = nn.Sequential(
            nn.Linear(config.hidden_size, config.workflow_embedding_dim),
            nn.LayerNorm(config.workflow_embedding_dim)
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
            "workflow_type_logits": self.workflow_classifier(pooled),
            "workflow_state_logits": self.workflow_state(pooled),
            "progress": self.progress_estimator(pooled).squeeze(-1),
            "next_step_logits": self.next_step_predictor(pooled),
            "workflow_embedding": self.workflow_encoder(pooled)
        }


class TaskSchedulingHead(nn.Module):
    """Schedules and prioritizes tasks"""
    
    def __init__(self, config: OrchestratorConfig):
        super().__init__()
        self.config = config
        
        # Task types
        self.task_types = [
            "alert_analysis", "threat_detection", "indicator_enrichment",
            "evidence_collection", "timeline_building", "containment_action",
            "remediation_action", "policy_check", "compliance_validation",
            "report_generation", "stakeholder_notification", "escalation",
            "handoff", "documentation", "metrics_collection", "status_update",
            "resource_request", "approval_request", "review_request",
            "investigation_query", "hunting_query", "forensic_analysis",
            "malware_analysis", "network_analysis", "log_analysis",
            "user_interview", "system_isolation", "account_lockout",
            "password_reset", "patch_deployment", "config_change",
            "backup_restore", "service_restart", "firewall_update",
            "ioc_blocking", "signature_update", "rule_deployment",
            "training_task", "awareness_task", "audit_task",
            "verification_task", "validation_task", "testing_task",
            "monitoring_task", "alerting_task", "notification_task",
            "communication_task", "coordination_task", "planning_task"
        ]
        
        # Task type classifier
        self.task_classifier = nn.Sequential(
            nn.Linear(config.hidden_size, 256),
            nn.GELU(),
            nn.Linear(256, len(self.task_types))
        )
        
        # Priority classifier (P1-P5)
        self.priority_classifier = nn.Sequential(
            nn.Linear(config.hidden_size, 64),
            nn.GELU(),
            nn.Linear(64, config.num_priority_levels)
        )
        
        # Urgency score (continuous 0-1)
        self.urgency_scorer = nn.Sequential(
            nn.Linear(config.hidden_size, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        # Estimated duration
        self.duration_estimator = nn.Sequential(
            nn.Linear(config.hidden_size, 64),
            nn.GELU(),
            nn.Linear(64, 8)  # Duration buckets: <5min, <15min, <30min, <1hr, <2hr, <4hr, <8hr, >8hr
        )
        
        # Resource requirements
        self.resource_estimator = nn.Sequential(
            nn.Linear(config.hidden_size, 64),
            nn.GELU(),
            nn.Linear(64, 4)  # Low, medium, high, critical resource needs
        )
        
        # Dependency detection
        self.dependency_detector = nn.Sequential(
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
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        else:
            pooled = hidden_states.mean(dim=1)
        
        return {
            "task_type_logits": self.task_classifier(pooled),
            "priority_logits": self.priority_classifier(pooled),
            "urgency_score": self.urgency_scorer(pooled).squeeze(-1),
            "duration_logits": self.duration_estimator(pooled),
            "resource_logits": self.resource_estimator(pooled),
            "has_dependencies": self.dependency_detector(pooled).squeeze(-1)
        }


class DecisionAggregationHead(nn.Module):
    """Aggregates decisions from multiple agents"""
    
    def __init__(self, config: OrchestratorConfig):
        super().__init__()
        self.config = config
        
        # Agent weight learning
        self.agent_weights = nn.Sequential(
            nn.Linear(config.hidden_size, config.num_agents),
            nn.Softmax(dim=-1)
        )
        
        # Consensus detection
        self.consensus_detector = nn.Sequential(
            nn.Linear(config.hidden_size, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        # Conflict detection
        self.conflict_detector = nn.Sequential(
            nn.Linear(config.hidden_size, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        # Confidence aggregation
        self.confidence_aggregator = nn.Sequential(
            nn.Linear(config.hidden_size, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        # Decision fusion
        self.decision_fusion = nn.Sequential(
            nn.Linear(config.hidden_size, 256),
            nn.GELU(),
            nn.Linear(256, 128)
        )
        
        # Escalation predictor
        self.escalation_predictor = nn.Sequential(
            nn.Linear(config.hidden_size, 64),
            nn.GELU(),
            nn.Linear(64, 3)  # no_escalation, escalate_analyst, escalate_management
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
            "agent_weights": self.agent_weights(pooled),
            "consensus_score": self.consensus_detector(pooled).squeeze(-1),
            "conflict_score": self.conflict_detector(pooled).squeeze(-1),
            "aggregated_confidence": self.confidence_aggregator(pooled).squeeze(-1),
            "fused_decision": self.decision_fusion(pooled),
            "escalation_logits": self.escalation_predictor(pooled)
        }


class ResourceAllocationHead(nn.Module):
    """Allocates resources across agents and tasks"""
    
    def __init__(self, config: OrchestratorConfig):
        super().__init__()
        self.config = config
        
        # Resource types
        self.resource_types = [
            "compute", "memory", "network", "storage",
            "api_calls", "analyst_time", "tool_access", "data_access"
        ]
        
        # Resource requirement estimator per type
        self.resource_estimator = nn.Sequential(
            nn.Linear(config.hidden_size, 128),
            nn.GELU(),
            nn.Linear(128, len(self.resource_types))
        )
        
        # Load balancing recommendation
        self.load_balancer = nn.Sequential(
            nn.Linear(config.hidden_size, 128),
            nn.GELU(),
            nn.Linear(128, config.num_agents)
        )
        
        # Capacity check
        self.capacity_checker = nn.Sequential(
            nn.Linear(config.hidden_size, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        # Queue position estimator
        self.queue_estimator = nn.Sequential(
            nn.Linear(config.hidden_size, 64),
            nn.GELU(),
            nn.Linear(64, 10)  # Position buckets: 1-10+
        )
        
        # Scaling recommendation
        self.scaling_recommender = nn.Sequential(
            nn.Linear(config.hidden_size, 64),
            nn.GELU(),
            nn.Linear(64, 3)  # scale_down, maintain, scale_up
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
            "resource_requirements": torch.sigmoid(self.resource_estimator(pooled)),
            "agent_load_distribution": F.softmax(self.load_balancer(pooled), dim=-1),
            "sufficient_capacity": self.capacity_checker(pooled).squeeze(-1),
            "queue_position_logits": self.queue_estimator(pooled),
            "scaling_recommendation_logits": self.scaling_recommender(pooled)
        }


# =============================================================================
# Orchestrator Tokenizer
# =============================================================================

class OrchestratorTokenizer(SecurityTokenizerBase):
    """Tokenizer specialized for orchestration operations"""
    
    def __init__(self, config: Optional[TokenizerConfig] = None):
        super().__init__(config)
        self._add_orchestrator_vocabulary()
    
    def _add_orchestrator_vocabulary(self):
        """Add orchestrator-specific tokens"""
        
        orchestrator_vocab = {
            # Agents
            "[AGENT_DETECTION]": len(self.vocab),
            "[AGENT_TRIAGE]": len(self.vocab) + 1,
            "[AGENT_THREAT_INTEL]": len(self.vocab) + 2,
            "[AGENT_INVESTIGATION]": len(self.vocab) + 3,
            "[AGENT_RESPONSE]": len(self.vocab) + 4,
            "[AGENT_HUNTING]": len(self.vocab) + 5,
            "[AGENT_FORENSICS]": len(self.vocab) + 6,
            "[AGENT_COMPLIANCE]": len(self.vocab) + 7,
            "[AGENT_ORCHESTRATOR]": len(self.vocab) + 8,
            
            # Workflow states
            "[WORKFLOW_START]": len(self.vocab) + 9,
            "[WORKFLOW_IN_PROGRESS]": len(self.vocab) + 10,
            "[WORKFLOW_BLOCKED]": len(self.vocab) + 11,
            "[WORKFLOW_COMPLETED]": len(self.vocab) + 12,
            "[WORKFLOW_FAILED]": len(self.vocab) + 13,
            "[WORKFLOW_PAUSED]": len(self.vocab) + 14,
            "[WORKFLOW_CANCELLED]": len(self.vocab) + 15,
            
            # Task states
            "[TASK_QUEUED]": len(self.vocab) + 16,
            "[TASK_ASSIGNED]": len(self.vocab) + 17,
            "[TASK_RUNNING]": len(self.vocab) + 18,
            "[TASK_COMPLETED]": len(self.vocab) + 19,
            "[TASK_FAILED]": len(self.vocab) + 20,
            "[TASK_TIMEOUT]": len(self.vocab) + 21,
            "[TASK_RETRY]": len(self.vocab) + 22,
            
            # Priorities
            "[PRIORITY_P1]": len(self.vocab) + 23,
            "[PRIORITY_P2]": len(self.vocab) + 24,
            "[PRIORITY_P3]": len(self.vocab) + 25,
            "[PRIORITY_P4]": len(self.vocab) + 26,
            "[PRIORITY_P5]": len(self.vocab) + 27,
            
            # Coordination actions
            "[ROUTE_TASK]": len(self.vocab) + 28,
            "[ASSIGN_TASK]": len(self.vocab) + 29,
            "[ESCALATE]": len(self.vocab) + 30,
            "[HANDOFF]": len(self.vocab) + 31,
            "[NOTIFY]": len(self.vocab) + 32,
            "[WAIT_FOR]": len(self.vocab) + 33,
            "[PARALLEL]": len(self.vocab) + 34,
            "[SEQUENTIAL]": len(self.vocab) + 35,
            "[AGGREGATE]": len(self.vocab) + 36,
            "[DECIDE]": len(self.vocab) + 37,
            
            # Resource states
            "[RESOURCE_AVAILABLE]": len(self.vocab) + 38,
            "[RESOURCE_BUSY]": len(self.vocab) + 39,
            "[RESOURCE_EXHAUSTED]": len(self.vocab) + 40,
            "[RESOURCE_SCALING]": len(self.vocab) + 41,
            
            # Agent communication
            "[MSG_REQUEST]": len(self.vocab) + 42,
            "[MSG_RESPONSE]": len(self.vocab) + 43,
            "[MSG_STATUS]": len(self.vocab) + 44,
            "[MSG_ERROR]": len(self.vocab) + 45,
            "[MSG_RESULT]": len(self.vocab) + 46,
            
            # Decision types
            "[CONSENSUS]": len(self.vocab) + 47,
            "[CONFLICT]": len(self.vocab) + 48,
            "[OVERRIDE]": len(self.vocab) + 49,
            "[DEFER]": len(self.vocab) + 50,
            
            # Workflow types
            "[WF_INCIDENT_RESPONSE]": len(self.vocab) + 51,
            "[WF_THREAT_HUNTING]": len(self.vocab) + 52,
            "[WF_VULNERABILITY_MGMT]": len(self.vocab) + 53,
            "[WF_COMPLIANCE_AUDIT]": len(self.vocab) + 54,
            "[WF_FORENSICS]": len(self.vocab) + 55,
            
            # SLA tokens
            "[SLA_CRITICAL]": len(self.vocab) + 56,
            "[SLA_HIGH]": len(self.vocab) + 57,
            "[SLA_MEDIUM]": len(self.vocab) + 58,
            "[SLA_LOW]": len(self.vocab) + 59,
            "[SLA_BREACH]": len(self.vocab) + 60,
        }
        
        self.vocab.update(orchestrator_vocab)
        self.reverse_vocab = {v: k for k, v in self.vocab.items()}


# =============================================================================
# Orchestrator SLM Model
# =============================================================================

class OrchestratorSLM(BaseSecuritySLM):
    """SLM specialized for multi-agent orchestration"""
    
    def __init__(self, config: OrchestratorConfig):
        super().__init__(config)
        self.config = config
        
        # Orchestration-specific heads
        self.routing_head = AgentRoutingHead(config)
        self.workflow_head = WorkflowManagementHead(config)
        self.scheduling_head = TaskSchedulingHead(config)
        self.decision_head = DecisionAggregationHead(config)
        self.resource_head = ResourceAllocationHead(config)
        
        # Mappings
        self.agents = self.routing_head.agents
        self.workflow_types = self.workflow_head.workflow_types
        self.task_types = self.scheduling_head.task_types
        
        # Workflow states
        self.workflow_states = ["in_progress", "blocked", "completed", "failed"]
        
        # Priority levels
        self.priority_levels = ["P1", "P2", "P3", "P4", "P5"]
        
        # Duration buckets
        self.duration_buckets = [
            "<5min", "<15min", "<30min", "<1hr", 
            "<2hr", "<4hr", "<8hr", ">8hr"
        ]
        
        # Escalation levels
        self.escalation_levels = [
            "no_escalation", "escalate_analyst", "escalate_management"
        ]
        
        self.init_weights()
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        agent_labels: Optional[torch.Tensor] = None,
        workflow_labels: Optional[torch.Tensor] = None,
        priority_labels: Optional[torch.Tensor] = None,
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
        
        # Get orchestration-specific outputs
        routing_outputs = self.routing_head(hidden_states, attention_mask)
        workflow_outputs = self.workflow_head(hidden_states, attention_mask)
        scheduling_outputs = self.scheduling_head(hidden_states, attention_mask)
        decision_outputs = self.decision_head(hidden_states, attention_mask)
        resource_outputs = self.resource_head(hidden_states, attention_mask)
        
        outputs.update({
            "routing_outputs": routing_outputs,
            "workflow_outputs": workflow_outputs,
            "scheduling_outputs": scheduling_outputs,
            "decision_outputs": decision_outputs,
            "resource_outputs": resource_outputs
        })
        
        # Calculate orchestration-specific losses
        total_aux_loss = 0.0
        
        if agent_labels is not None:
            agent_loss = F.binary_cross_entropy_with_logits(
                routing_outputs["agent_logits"],
                agent_labels.float()
            )
            total_aux_loss += 0.3 * agent_loss
            outputs["agent_loss"] = agent_loss
        
        if workflow_labels is not None:
            workflow_loss = F.cross_entropy(
                workflow_outputs["workflow_type_logits"],
                workflow_labels
            )
            total_aux_loss += 0.3 * workflow_loss
            outputs["workflow_loss"] = workflow_loss
        
        if priority_labels is not None:
            priority_loss = F.cross_entropy(
                scheduling_outputs["priority_logits"],
                priority_labels
            )
            total_aux_loss += 0.2 * priority_loss
            outputs["priority_loss"] = priority_loss
        
        if total_aux_loss > 0:
            outputs["loss"] = outputs.get("loss", 0.0) + total_aux_loss
        
        return outputs
    
    def route_task(
        self,
        task_description: str,
        context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Route a task to appropriate agents"""
        
        # Build routing prompt
        prompt = f"[ROUTE_TASK] {task_description}"
        if context:
            if "severity" in context:
                prompt = f"[PRIORITY_{context['severity'].upper()}] " + prompt
            if "workflow" in context:
                prompt = f"[WF_{context['workflow'].upper()}] " + prompt
        
        # Tokenize
        tokenizer = OrchestratorTokenizer()
        encoding = tokenizer.encode(prompt, max_length=self.config.max_position_embeddings)
        
        input_ids = torch.tensor([encoding["input_ids"]])
        attention_mask = torch.tensor([encoding["attention_mask"]])
        
        # Forward pass
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask)
        
        routing_outputs = outputs["routing_outputs"]
        scheduling_outputs = outputs["scheduling_outputs"]
        
        # Get target agents (multi-label)
        agent_probs = torch.sigmoid(routing_outputs["agent_logits"])
        target_agents = [
            self.agents[i]
            for i, prob in enumerate(agent_probs[0])
            if prob > 0.5 and i < len(self.agents)
        ]
        
        # Get primary agent
        primary_probs = F.softmax(routing_outputs["primary_agent_logits"], dim=-1)
        primary_idx = primary_probs.argmax(dim=-1).item()
        primary_agent = self.agents[primary_idx] if primary_idx < len(self.agents) else "orchestrator"
        
        # Get task type
        task_probs = F.softmax(scheduling_outputs["task_type_logits"], dim=-1)
        task_idx = task_probs.argmax(dim=-1).item()
        task_type = self.task_types[task_idx] if task_idx < len(self.task_types) else "unknown"
        
        # Get priority
        priority_probs = F.softmax(scheduling_outputs["priority_logits"], dim=-1)
        priority_idx = priority_probs.argmax(dim=-1).item()
        priority = self.priority_levels[priority_idx]
        
        # Get estimated duration
        duration_probs = F.softmax(scheduling_outputs["duration_logits"], dim=-1)
        duration_idx = duration_probs.argmax(dim=-1).item()
        estimated_duration = self.duration_buckets[duration_idx]
        
        return {
            "primary_agent": primary_agent,
            "target_agents": target_agents if target_agents else [primary_agent],
            "task_type": task_type,
            "priority": priority,
            "urgency_score": scheduling_outputs["urgency_score"].item(),
            "routing_confidence": routing_outputs["routing_confidence"].item(),
            "estimated_duration": estimated_duration,
            "has_dependencies": scheduling_outputs["has_dependencies"].item() > 0.5,
            "routing_strategy": self._determine_routing_strategy(
                target_agents, scheduling_outputs["has_dependencies"].item()
            )
        }
    
    def _determine_routing_strategy(
        self,
        agents: List[str],
        has_deps: float
    ) -> str:
        """Determine the routing strategy based on agents and dependencies"""
        if len(agents) == 1:
            return "direct"
        elif has_deps > 0.5:
            return "sequential"
        else:
            return "parallel"
    
    def manage_workflow(
        self,
        workflow_state: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Manage an active workflow"""
        
        # Build workflow prompt
        prompt = f"[WORKFLOW_MANAGE] type: {workflow_state.get('type', 'unknown')} "
        prompt += f"state: {workflow_state.get('state', 'unknown')} "
        prompt += f"progress: {workflow_state.get('progress', 0)}% "
        prompt += f"tasks_pending: {len(workflow_state.get('pending_tasks', []))} "
        prompt += f"tasks_completed: {len(workflow_state.get('completed_tasks', []))}"
        
        # Tokenize
        tokenizer = OrchestratorTokenizer()
        encoding = tokenizer.encode(prompt, max_length=self.config.max_position_embeddings)
        
        input_ids = torch.tensor([encoding["input_ids"]])
        attention_mask = torch.tensor([encoding["attention_mask"]])
        
        # Forward pass
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask)
        
        workflow_outputs = outputs["workflow_outputs"]
        decision_outputs = outputs["decision_outputs"]
        
        # Get workflow state prediction
        state_probs = F.softmax(workflow_outputs["workflow_state_logits"], dim=-1)
        state_idx = state_probs.argmax(dim=-1).item()
        predicted_state = self.workflow_states[state_idx]
        
        # Get next step
        next_step_probs = F.softmax(workflow_outputs["next_step_logits"], dim=-1)
        next_step_idx = next_step_probs.argmax(dim=-1).item()
        next_step = self.task_types[next_step_idx] if next_step_idx < len(self.task_types) else "unknown"
        
        # Get escalation recommendation
        escalation_probs = F.softmax(decision_outputs["escalation_logits"], dim=-1)
        escalation_idx = escalation_probs.argmax(dim=-1).item()
        escalation = self.escalation_levels[escalation_idx]
        
        return {
            "predicted_state": predicted_state,
            "estimated_progress": workflow_outputs["progress"].item(),
            "next_step": next_step,
            "consensus_level": decision_outputs["consensus_score"].item(),
            "conflict_detected": decision_outputs["conflict_score"].item() > 0.5,
            "escalation_recommendation": escalation,
            "aggregated_confidence": decision_outputs["aggregated_confidence"].item()
        }
    
    def aggregate_decisions(
        self,
        agent_decisions: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Aggregate decisions from multiple agents"""
        
        # Build aggregation prompt
        prompt = "[AGGREGATE] "
        for agent, decision in agent_decisions.items():
            prompt += f"[AGENT_{agent.upper()}]: {json.dumps(decision)} "
        
        # Tokenize
        tokenizer = OrchestratorTokenizer()
        encoding = tokenizer.encode(prompt, max_length=self.config.max_position_embeddings)
        
        input_ids = torch.tensor([encoding["input_ids"]])
        attention_mask = torch.tensor([encoding["attention_mask"]])
        
        # Forward pass
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask)
        
        decision_outputs = outputs["decision_outputs"]
        
        # Get agent weights
        agent_weights = {}
        weights = decision_outputs["agent_weights"][0]
        for i, agent in enumerate(self.agents):
            if i < len(weights):
                agent_weights[agent] = weights[i].item()
        
        # Determine consensus
        consensus = decision_outputs["consensus_score"].item()
        conflict = decision_outputs["conflict_score"].item()
        
        # Determine final recommendation
        if consensus > 0.7:
            recommendation = "proceed_with_consensus"
        elif conflict > 0.7:
            recommendation = "resolve_conflict"
        else:
            recommendation = "gather_more_input"
        
        return {
            "agent_weights": agent_weights,
            "consensus_level": consensus,
            "conflict_level": conflict,
            "aggregated_confidence": decision_outputs["aggregated_confidence"].item(),
            "recommendation": recommendation,
            "fused_decision_embedding": decision_outputs["fused_decision"][0].tolist(),
            "escalation": self.escalation_levels[
                F.softmax(decision_outputs["escalation_logits"], dim=-1).argmax(dim=-1).item()
            ]
        }
    
    def allocate_resources(
        self,
        tasks: List[Dict[str, Any]],
        current_load: Optional[Dict[str, float]] = None
    ) -> Dict[str, Any]:
        """Allocate resources for tasks"""
        
        # Build resource allocation prompt
        prompt = "[ALLOCATE_RESOURCES] "
        for i, task in enumerate(tasks[:10]):  # Limit to 10 tasks
            prompt += f"task_{i}: {task.get('type', 'unknown')}, priority: {task.get('priority', 'P3')} "
        
        if current_load:
            prompt += "[CURRENT_LOAD] "
            for agent, load in current_load.items():
                prompt += f"{agent}: {load:.1%} "
        
        # Tokenize
        tokenizer = OrchestratorTokenizer()
        encoding = tokenizer.encode(prompt, max_length=self.config.max_position_embeddings)
        
        input_ids = torch.tensor([encoding["input_ids"]])
        attention_mask = torch.tensor([encoding["attention_mask"]])
        
        # Forward pass
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask)
        
        resource_outputs = outputs["resource_outputs"]
        
        # Get resource requirements
        requirements = {}
        for i, resource_type in enumerate(self.resource_head.resource_types):
            requirements[resource_type] = resource_outputs["resource_requirements"][0][i].item()
        
        # Get load distribution
        load_distribution = {}
        load_probs = resource_outputs["agent_load_distribution"][0]
        for i, agent in enumerate(self.agents):
            if i < len(load_probs):
                load_distribution[agent] = load_probs[i].item()
        
        # Get scaling recommendation
        scaling_probs = F.softmax(resource_outputs["scaling_recommendation_logits"], dim=-1)
        scaling_idx = scaling_probs.argmax(dim=-1).item()
        scaling_options = ["scale_down", "maintain", "scale_up"]
        scaling_recommendation = scaling_options[scaling_idx]
        
        # Get queue position
        queue_probs = F.softmax(resource_outputs["queue_position_logits"], dim=-1)
        queue_idx = queue_probs.argmax(dim=-1).item()
        
        return {
            "resource_requirements": requirements,
            "agent_load_distribution": load_distribution,
            "sufficient_capacity": resource_outputs["sufficient_capacity"].item() > 0.5,
            "estimated_queue_position": queue_idx + 1,
            "scaling_recommendation": scaling_recommendation
        }


# =============================================================================
# Orchestrator Data Generator
# =============================================================================

class OrchestratorDataGenerator(SyntheticDataGenerator):
    """Generates synthetic orchestration training data"""
    
    def __init__(self, seed: int = 42):
        super().__init__(seed)
        
        # Task templates
        self.task_templates = [
            {
                "type": "alert_triage",
                "template": "Triage alert: {alert_type} from {source}. Severity: {severity}. {details}",
                "alert_types": ["malware_detected", "suspicious_login", "data_exfil", "policy_violation"],
                "sources": ["EDR", "SIEM", "IDS", "DLP", "firewall"],
                "primary_agent": "triage",
                "supporting_agents": ["detection", "threat_intel"]
            },
            {
                "type": "incident_response",
                "template": "Incident: {incident_type}. Status: {status}. Affected: {affected}. {actions_needed}",
                "incident_types": ["ransomware", "data_breach", "account_compromise", "ddos"],
                "statuses": ["detected", "contained", "investigating", "eradicated"],
                "primary_agent": "response",
                "supporting_agents": ["investigation", "forensics", "compliance"]
            },
            {
                "type": "threat_hunt",
                "template": "Hunt objective: {objective}. Hypothesis: {hypothesis}. Scope: {scope}",
                "objectives": ["detect_lateral_movement", "find_persistence", "identify_c2", "locate_data_staging"],
                "hypotheses": ["APT activity", "insider threat", "compromised credentials", "malware infection"],
                "primary_agent": "hunting",
                "supporting_agents": ["threat_intel", "detection", "forensics"]
            },
            {
                "type": "compliance_check",
                "template": "Compliance review: {framework}. Control: {control}. Due: {due_date}",
                "frameworks": ["PCI-DSS", "HIPAA", "SOC2", "GDPR", "NIST"],
                "controls": ["access_control", "encryption", "logging", "incident_response"],
                "primary_agent": "compliance",
                "supporting_agents": ["orchestrator"]
            }
        ]
        
        # Workflow templates
        self.workflow_templates = [
            {
                "type": "incident_response",
                "stages": ["detection", "triage", "containment", "investigation", "eradication", "recovery", "lessons_learned"],
                "agents_per_stage": {
                    "detection": ["detection"],
                    "triage": ["triage"],
                    "containment": ["response"],
                    "investigation": ["investigation", "forensics"],
                    "eradication": ["response"],
                    "recovery": ["response", "compliance"],
                    "lessons_learned": ["compliance", "orchestrator"]
                }
            },
            {
                "type": "threat_hunting",
                "stages": ["planning", "hypothesis", "data_collection", "analysis", "findings", "remediation"],
                "agents_per_stage": {
                    "planning": ["hunting", "orchestrator"],
                    "hypothesis": ["hunting", "threat_intel"],
                    "data_collection": ["hunting", "detection"],
                    "analysis": ["hunting", "forensics"],
                    "findings": ["hunting", "compliance"],
                    "remediation": ["response"]
                }
            }
        ]
    
    def generate_routing_sample(self) -> Dict[str, Any]:
        """Generate a task routing sample"""
        template_info = random.choice(self.task_templates)
        
        # Build task description
        fields = {}
        for key, values in template_info.items():
            if isinstance(values, list) and key not in ["primary_agent", "supporting_agents"]:
                fields[key] = random.choice(values)
        
        # Add random details
        fields["details"] = random.choice([
            "Requires immediate attention",
            "Multiple indicators found",
            "User reported suspicious activity",
            "Automated detection triggered"
        ])
        fields["severity"] = random.choice(["critical", "high", "medium", "low"])
        fields["affected"] = random.choice(["single host", "multiple hosts", "network segment", "entire organization"])
        fields["actions_needed"] = random.choice(["investigate", "contain", "remediate", "monitor"])
        fields["scope"] = random.choice(["enterprise-wide", "department", "critical systems", "user endpoints"])
        fields["due_date"] = (datetime.now() + timedelta(days=random.randint(1, 30))).strftime("%Y-%m-%d")
        
        task_description = template_info["template"].format(**fields)
        
        # Determine target agents
        target_agents = [template_info["primary_agent"]] + template_info.get("supporting_agents", [])
        
        # Determine priority
        severity_to_priority = {
            "critical": "P1", "high": "P2", "medium": "P3", "low": "P4"
        }
        priority = severity_to_priority.get(fields.get("severity", "medium"), "P3")
        
        return {
            "task_description": task_description,
            "task_type": template_info["type"],
            "primary_agent": template_info["primary_agent"],
            "target_agents": target_agents,
            "priority": priority,
            "input_text": f"[ROUTE_TASK] {task_description}",
            "label": template_info["primary_agent"]
        }
    
    def generate_workflow_sample(self) -> Dict[str, Any]:
        """Generate a workflow management sample"""
        workflow = random.choice(self.workflow_templates)
        
        # Generate workflow state
        current_stage_idx = random.randint(0, len(workflow["stages"]) - 1)
        current_stage = workflow["stages"][current_stage_idx]
        
        progress = (current_stage_idx / len(workflow["stages"])) * 100 + random.uniform(0, 15)
        progress = min(progress, 100)
        
        completed_tasks = workflow["stages"][:current_stage_idx]
        pending_tasks = workflow["stages"][current_stage_idx + 1:]
        
        state = random.choice(["in_progress", "blocked", "completed"])
        if current_stage_idx == len(workflow["stages"]) - 1:
            state = "completed"
        
        workflow_state = {
            "type": workflow["type"],
            "state": state,
            "progress": progress,
            "current_stage": current_stage,
            "completed_tasks": completed_tasks,
            "pending_tasks": pending_tasks,
            "assigned_agents": workflow["agents_per_stage"].get(current_stage, [])
        }
        
        return {
            "workflow_state": workflow_state,
            "workflow_type": workflow["type"],
            "current_stage": current_stage,
            "input_text": f"[WORKFLOW_MANAGE] {json.dumps(workflow_state)}",
            "label": state
        }
    
    def generate_decision_sample(self) -> Dict[str, Any]:
        """Generate a decision aggregation sample"""
        agents = ["detection", "triage", "threat_intel", "investigation"]
        
        # Generate agent decisions
        agent_decisions = {}
        base_confidence = random.uniform(0.5, 0.9)
        
        for agent in agents:
            # Vary confidence around base to simulate consensus/conflict
            if random.random() > 0.3:  # 70% consensus
                confidence = base_confidence + random.uniform(-0.1, 0.1)
            else:  # 30% potential conflict
                confidence = random.uniform(0.3, 0.9)
            
            agent_decisions[agent] = {
                "recommendation": random.choice(["proceed", "investigate", "block", "monitor"]),
                "confidence": max(0, min(1, confidence)),
                "severity": random.choice(["low", "medium", "high", "critical"])
            }
        
        # Determine if consensus or conflict
        confidences = [d["confidence"] for d in agent_decisions.values()]
        avg_confidence = sum(confidences) / len(confidences)
        variance = sum((c - avg_confidence) ** 2 for c in confidences) / len(confidences)
        
        is_consensus = variance < 0.05
        is_conflict = variance > 0.1
        
        return {
            "agent_decisions": agent_decisions,
            "is_consensus": is_consensus,
            "is_conflict": is_conflict,
            "input_text": f"[AGGREGATE] {json.dumps(agent_decisions)}",
            "label": "consensus" if is_consensus else ("conflict" if is_conflict else "mixed")
        }
    
    def generate_batch(self, batch_size: int = 32) -> List[Dict[str, Any]]:
        """Generate a batch of training samples"""
        samples = []
        
        for _ in range(batch_size):
            sample_type = random.choice(["routing", "workflow", "decision"])
            
            if sample_type == "routing":
                samples.append(self.generate_routing_sample())
            elif sample_type == "workflow":
                samples.append(self.generate_workflow_sample())
            else:
                samples.append(self.generate_decision_sample())
        
        return samples


# =============================================================================
# Factory Functions
# =============================================================================

def create_orchestrator_slm(
    pretrained_path: Optional[str] = None,
    config: Optional[OrchestratorConfig] = None
) -> OrchestratorSLM:
    """Create an Orchestrator SLM instance"""
    if config is None:
        config = OrchestratorConfig()
    
    model = OrchestratorSLM(config)
    
    if pretrained_path:
        model.load_pretrained(pretrained_path)
    
    return model


def create_orchestrator_tokenizer() -> OrchestratorTokenizer:
    """Create an Orchestrator tokenizer instance"""
    return OrchestratorTokenizer()


# =============================================================================
# Training Script
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train Orchestrator SLM")
    parser.add_argument("--output_dir", type=str, default="./orchestrator_model")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--samples", type=int, default=10000)
    
    args = parser.parse_args()
    
    print("Initializing Orchestrator SLM training...")
    
    # Create model and tokenizer
    config = OrchestratorConfig()
    model = OrchestratorSLM(config)
    tokenizer = OrchestratorTokenizer()
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Generate training data
    print(f"Generating {args.samples} training samples...")
    generator = OrchestratorDataGenerator()
    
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
