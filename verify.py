#!/usr/bin/env python3
"""
Verification script for Agentic SOC SLMs

Validates that all components are properly implemented and importable.
"""

import sys
import traceback
from pathlib import Path

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent))


def check_shared_infrastructure():
    """Verify shared infrastructure components."""
    print("\n[1/4] Checking shared infrastructure...")
    
    try:
        from shared.base_model import BaseSecuritySLM
        print("  ✓ BaseSecuritySLM")
    except Exception as e:
        print(f"  ✗ BaseSecuritySLM: {e}")
        return False
    
    try:
        from shared.tokenizer_base import SecurityTokenizerBase
        print("  ✓ SecurityTokenizerBase")
    except Exception as e:
        print(f"  ✗ SecurityTokenizerBase: {e}")
        return False
    
    try:
        from shared.training_base import BaseTrainer
        print("  ✓ BaseTrainer")
    except Exception as e:
        print(f"  ✗ BaseTrainer: {e}")
        return False
    
    try:
        from shared.inference_base import InferenceEngine
        print("  ✓ InferenceEngine")
    except Exception as e:
        print(f"  ✗ InferenceEngine: {e}")
        return False
    
    return True


def check_agent(name: str, module_path: str, classes: list):
    """Check a single agent's components."""
    try:
        module = __import__(module_path, fromlist=classes)
        for cls_name in classes:
            if not hasattr(module, cls_name):
                print(f"  ✗ {name}: Missing {cls_name}")
                return False
        print(f"  ✓ {name}")
        return True
    except Exception as e:
        print(f"  ✗ {name}: {e}")
        traceback.print_exc()
        return False


def check_all_agents():
    """Verify all 9 agent modules."""
    print("\n[2/4] Checking agent modules...")
    
    agents = [
        ("Detection", "detection.detection_slm", 
         ["DetectionSLM", "DetectionTokenizer", "DetectionDataGenerator", "create_detection_slm"]),
        ("Triage", "triage.triage_slm",
         ["TriageSLM", "TriageTokenizer", "TriageDataGenerator", "create_triage_slm"]),
        ("Threat Intel", "threat_intel.threat_intel_slm",
         ["ThreatIntelSLM", "ThreatIntelTokenizer", "ThreatIntelDataGenerator", "create_threat_intel_slm"]),
        ("Investigation", "investigation.investigation_slm",
         ["InvestigationSLM", "InvestigationTokenizer", "InvestigationDataGenerator", "create_investigation_slm"]),
        ("Response", "response.response_slm",
         ["ResponseSLM", "ResponseTokenizer", "ResponseDataGenerator", "create_response_slm"]),
        ("Hunting", "hunting.hunting_slm",
         ["HuntingSLM", "HuntingTokenizer", "HuntingDataGenerator", "create_hunting_slm"]),
        ("Forensics", "forensics.forensics_slm",
         ["ForensicsSLM", "ForensicsTokenizer", "ForensicsDataGenerator", "create_forensics_slm"]),
        ("Compliance", "compliance.compliance_slm",
         ["ComplianceSLM", "ComplianceTokenizer", "ComplianceDataGenerator", "create_compliance_slm"]),
        ("Orchestrator", "orchestrator.orchestrator_slm",
         ["OrchestratorSLM", "OrchestratorTokenizer", "OrchestratorDataGenerator", "create_orchestrator_slm"]),
    ]
    
    all_ok = True
    for name, module_path, classes in agents:
        if not check_agent(name, module_path, classes):
            all_ok = False
    
    return all_ok


def check_model_instantiation():
    """Test that models can be instantiated."""
    print("\n[3/4] Testing model instantiation...")
    
    try:
        import torch
    except ImportError:
        print("  ⚠ PyTorch not installed, skipping instantiation tests")
        return True
    
    agents = [
        ("Detection", "detection.detection_slm", "create_detection_slm", "DetectionTokenizer"),
        ("Triage", "triage.triage_slm", "create_triage_slm", "TriageTokenizer"),
        ("Threat Intel", "threat_intel.threat_intel_slm", "create_threat_intel_slm", "ThreatIntelTokenizer"),
        ("Investigation", "investigation.investigation_slm", "create_investigation_slm", "InvestigationTokenizer"),
        ("Response", "response.response_slm", "create_response_slm", "ResponseTokenizer"),
        ("Hunting", "hunting.hunting_slm", "create_hunting_slm", "HuntingTokenizer"),
        ("Forensics", "forensics.forensics_slm", "create_forensics_slm", "ForensicsTokenizer"),
        ("Compliance", "compliance.compliance_slm", "create_compliance_slm", "ComplianceTokenizer"),
        ("Orchestrator", "orchestrator.orchestrator_slm", "create_orchestrator_slm", "OrchestratorTokenizer"),
    ]
    
    all_ok = True
    total_params = 0
    
    for name, module_path, factory_name, tokenizer_name in agents:
        try:
            module = __import__(module_path, fromlist=[factory_name, tokenizer_name])
            factory = getattr(module, factory_name)
            tokenizer_cls = getattr(module, tokenizer_name)
            
            # Create tokenizer
            tokenizer = tokenizer_cls()
            
            # Create model
            model = factory(vocab_size=tokenizer.vocab_size)
            
            # Count parameters
            num_params = sum(p.numel() for p in model.parameters())
            total_params += num_params
            
            print(f"  ✓ {name:15} - {num_params:>12,} params - vocab: {tokenizer.vocab_size}")
            
        except Exception as e:
            print(f"  ✗ {name}: {e}")
            all_ok = False
    
    if all_ok:
        print(f"\n  Total parameters across all agents: {total_params:,} (~{total_params/1e6:.0f}M)")
    
    return all_ok


def check_integration():
    """Verify integration module."""
    print("\n[4/4] Checking integration module...")
    
    try:
        from integration import (
            AgentType,
            MessageType,
            Priority,
            AgentMessage,
            BeadMemoryEntry,
            BeadMemoryStore,
            AgentManager,
            WorkflowEngine,
            AgenticSOC,
            create_agentic_soc,
        )
        print("  ✓ All integration components importable")
        
        # Test BeadMemoryStore
        memory = BeadMemoryStore()
        bead = BeadMemoryEntry(
            chain_id="test-chain",
            event_type="test_event",
            entities=["192.168.1.1", "test.exe"],
        )
        memory.add_bead(bead)
        retrieved = memory.get_bead(bead.bead_id)
        assert retrieved is not None, "Bead retrieval failed"
        print("  ✓ BeadMemoryStore functional")
        
        # Test AgentMessage
        msg = AgentMessage(
            source_agent=AgentType.DETECTION,
            target_agent=AgentType.TRIAGE,
            message_type=MessageType.ALERT,
            payload={"test": "data"},
        )
        msg_dict = msg.to_dict()
        msg_restored = AgentMessage.from_dict(msg_dict)
        assert msg_restored.message_id == msg.message_id
        print("  ✓ AgentMessage serialization functional")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Integration check failed: {e}")
        traceback.print_exc()
        return False


def main():
    print("=" * 60)
    print("Agentic SOC SLMs - Verification Suite")
    print("=" * 60)
    
    results = []
    
    results.append(("Shared Infrastructure", check_shared_infrastructure()))
    results.append(("Agent Modules", check_all_agents()))
    results.append(("Model Instantiation", check_model_instantiation()))
    results.append(("Integration Module", check_integration()))
    
    print("\n" + "=" * 60)
    print("VERIFICATION SUMMARY")
    print("=" * 60)
    
    all_passed = True
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {status}: {name}")
        if not passed:
            all_passed = False
    
    print("=" * 60)
    
    if all_passed:
        print("All verifications PASSED! ✓")
        print("\nThe Agentic SOC SLM package is ready for use.")
        print("\nNext steps:")
        print("  1. Generate training data: python train_all.py --all --samples 1000 --epochs 1")
        print("  2. Train models: python train_all.py --all --epochs 10")
        print("  3. Use in production: from agentic_soc_slms import AgenticSOC")
        return 0
    else:
        print("Some verifications FAILED! ✗")
        print("Please check the errors above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
