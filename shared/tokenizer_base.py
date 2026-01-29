"""
Base Security Tokenizer
=======================
Foundation tokenizer for security-specific text processing.
Agent-specific tokenizers extend this with domain vocabulary.
"""

import re
import json
from typing import List, Dict, Optional, Tuple, Set
from dataclasses import dataclass, field
from collections import defaultdict
import hashlib


@dataclass
class TokenizerConfig:
    """Configuration for security tokenizers."""
    vocab_size: int = 32000
    max_length: int = 2048
    pad_token: str = "<PAD>"
    unk_token: str = "<UNK>"
    bos_token: str = "<BOS>"
    eos_token: str = "<EOS>"
    mask_token: str = "<MASK>"
    sep_token: str = "<SEP>"
    
    # Security-specific special tokens
    ioc_token: str = "<IOC>"
    alert_token: str = "<ALERT>"
    action_token: str = "<ACTION>"
    entity_token: str = "<ENTITY>"
    timestamp_token: str = "<TIME>"
    severity_token: str = "<SEV>"
    
    # Additional config
    lowercase: bool = False
    min_frequency: int = 2
    agent_type: str = "base"


class SecurityTokenizerBase:
    """
    Base tokenizer with security-aware preprocessing and vocabulary.
    
    Features:
    - IP address tokenization
    - Hash recognition (MD5, SHA1, SHA256)
    - CVE identifier handling
    - Domain/URL tokenization
    - Log format parsing
    - Command line tokenization
    """
    
    # Regex patterns for security entities
    PATTERNS = {
        "ipv4": re.compile(r'\b(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\b'),
        "ipv6": re.compile(r'\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b'),
        "md5": re.compile(r'\b[a-fA-F0-9]{32}\b'),
        "sha1": re.compile(r'\b[a-fA-F0-9]{40}\b'),
        "sha256": re.compile(r'\b[a-fA-F0-9]{64}\b'),
        "cve": re.compile(r'\bCVE-\d{4}-\d{4,7}\b', re.IGNORECASE),
        "email": re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'),
        "domain": re.compile(r'\b(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)+[a-zA-Z]{2,}\b'),
        "url": re.compile(r'https?://[^\s<>"{}|\\^`\[\]]+'),
        "mac_address": re.compile(r'\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b'),
        "file_path_windows": re.compile(r'[A-Za-z]:\\(?:[^\\\/:*?"<>|\r\n]+\\)*[^\\\/:*?"<>|\r\n]*'),
        "file_path_unix": re.compile(r'/(?:[^/\0]+/)*[^/\0]+'),
        "registry_key": re.compile(r'\b(?:HKEY_[A-Z_]+|HK[A-Z]{2})\\[^\s]+'),
        "port": re.compile(r'\b(?:port\s*[=:]?\s*)?([0-9]{1,5})\b', re.IGNORECASE),
        "timestamp_iso": re.compile(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?'),
        "base64": re.compile(r'[A-Za-z0-9+/]{20,}={0,2}'),
        "uuid": re.compile(r'\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b'),
    }
    
    # Base security vocabulary
    BASE_SECURITY_VOCAB = [
        # Attack types
        "malware", "ransomware", "phishing", "bruteforce", "ddos", "injection",
        "xss", "csrf", "sqli", "rce", "lfi", "rfi", "xxe", "ssrf", "idor",
        "privilege_escalation", "lateral_movement", "exfiltration", "c2",
        "reconnaissance", "weaponization", "delivery", "exploitation",
        "installation", "command_control", "actions_objectives",
        
        # MITRE ATT&CK tactics
        "initial_access", "execution", "persistence", "defense_evasion",
        "credential_access", "discovery", "collection", "impact",
        
        # Severity levels
        "critical", "high", "medium", "low", "informational",
        
        # Status values
        "new", "in_progress", "resolved", "escalated", "false_positive",
        "true_positive", "pending", "closed", "acknowledged",
        
        # Entity types
        "host", "user", "process", "network", "file", "registry",
        "service", "account", "group", "application", "container",
        
        # Actions
        "block", "allow", "quarantine", "isolate", "terminate", "suspend",
        "investigate", "escalate", "remediate", "contain", "eradicate",
        
        # Protocols
        "http", "https", "dns", "smtp", "ftp", "ssh", "rdp", "smb",
        "ldap", "kerberos", "ntlm", "tcp", "udp", "icmp", "tls", "ssl",
        
        # Log sources
        "windows_security", "windows_system", "sysmon", "edr", "firewall",
        "proxy", "ids", "ips", "waf", "antivirus", "dlp", "casb", "siem",
        
        # Windows event IDs
        "event_4624", "event_4625", "event_4672", "event_4688", "event_4698",
        "event_4720", "event_4732", "event_4648", "event_4768", "event_4769",
        
        # OCSF categories
        "system_activity", "findings", "network_activity", "identity_access",
        "discovery_activity", "application_activity", "device_change",
    ]
    
    def __init__(self, config: Optional[TokenizerConfig] = None):
        self.config = config or TokenizerConfig()
        
        # Initialize vocabulary
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        self.token_frequencies: Dict[str, int] = defaultdict(int)
        
        # Special tokens
        self.special_tokens = [
            self.config.pad_token,
            self.config.unk_token,
            self.config.bos_token,
            self.config.eos_token,
            self.config.mask_token,
            self.config.sep_token,
            self.config.ioc_token,
            self.config.alert_token,
            self.config.action_token,
            self.config.entity_token,
            self.config.timestamp_token,
            self.config.severity_token,
        ]
        
        # Add special tokens to vocabulary
        for i, token in enumerate(self.special_tokens):
            self.token_to_id[token] = i
            self.id_to_token[i] = token
        
        self.special_token_ids = set(range(len(self.special_tokens)))
        
        # Add base security vocabulary
        self._add_tokens(self.BASE_SECURITY_VOCAB)
        
        # IOC placeholder tokens
        self.ioc_placeholders = {
            "ipv4": "<IP_ADDR>",
            "ipv6": "<IP_ADDR>",
            "md5": "<HASH_MD5>",
            "sha1": "<HASH_SHA1>",
            "sha256": "<HASH_SHA256>",
            "cve": "<CVE_ID>",
            "email": "<EMAIL>",
            "domain": "<DOMAIN>",
            "url": "<URL>",
            "mac_address": "<MAC_ADDR>",
            "file_path_windows": "<FILE_PATH>",
            "file_path_unix": "<FILE_PATH>",
            "registry_key": "<REG_KEY>",
            "timestamp_iso": "<TIMESTAMP>",
            "uuid": "<UUID>",
        }
        self._add_tokens(list(self.ioc_placeholders.values()))
    
    def _add_tokens(self, tokens: List[str]) -> None:
        """Add tokens to vocabulary."""
        for token in tokens:
            if token not in self.token_to_id:
                idx = len(self.token_to_id)
                self.token_to_id[token] = idx
                self.id_to_token[idx] = token
    
    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)
    
    @property
    def pad_token_id(self) -> int:
        return self.token_to_id[self.config.pad_token]
    
    @property
    def unk_token_id(self) -> int:
        return self.token_to_id[self.config.unk_token]
    
    @property
    def bos_token_id(self) -> int:
        return self.token_to_id[self.config.bos_token]
    
    @property
    def eos_token_id(self) -> int:
        return self.token_to_id[self.config.eos_token]
    
    def extract_iocs(self, text: str) -> Dict[str, List[str]]:
        """Extract all IOCs from text."""
        iocs = defaultdict(list)
        for ioc_type, pattern in self.PATTERNS.items():
            matches = pattern.findall(text)
            if matches:
                iocs[ioc_type].extend(matches)
        return dict(iocs)
    
    def normalize_iocs(self, text: str, replace: bool = True) -> Tuple[str, Dict[str, List[str]]]:
        """Normalize IOCs in text with placeholders."""
        iocs = self.extract_iocs(text)
        
        if replace:
            for ioc_type, placeholder in self.ioc_placeholders.items():
                if ioc_type in self.PATTERNS:
                    text = self.PATTERNS[ioc_type].sub(placeholder, text)
        
        return text, iocs
    
    def preprocess(self, text: str) -> str:
        """Preprocess text for tokenization."""
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Handle common log formats
        text = self._normalize_log_format(text)
        
        # Lowercase if configured
        if self.config.lowercase:
            text = text.lower()
        
        return text.strip()
    
    def _normalize_log_format(self, text: str) -> str:
        """Normalize common log formats."""
        # Normalize key=value patterns
        text = re.sub(r'(\w+)=(["\']?)([^"\'\s]+)\2', r'\1=\3', text)
        
        # Normalize JSON-like structures
        text = re.sub(r'\{([^{}]+)\}', lambda m: self._flatten_json(m.group(0)), text)
        
        return text
    
    def _flatten_json(self, json_str: str) -> str:
        """Flatten JSON structure for tokenization."""
        try:
            data = json.loads(json_str)
            pairs = [f"{k}={v}" for k, v in data.items() if isinstance(v, (str, int, float, bool))]
            return " ".join(pairs)
        except:
            return json_str
    
    def tokenize(self, text: str) -> List[str]:
        """Convert text to tokens."""
        text = self.preprocess(text)
        text, _ = self.normalize_iocs(text)
        
        # Split on whitespace and punctuation while keeping security tokens intact
        tokens = []
        for word in text.split():
            if word in self.token_to_id:
                tokens.append(word)
            else:
                # Subword tokenization for unknown words
                sub_tokens = self._subword_tokenize(word)
                tokens.extend(sub_tokens)
        
        return tokens
    
    def _subword_tokenize(self, word: str) -> List[str]:
        """Simple subword tokenization for unknown words."""
        if word in self.token_to_id:
            return [word]
        
        # Try splitting on underscores, hyphens, camelCase
        parts = re.split(r'[_\-]', word)
        if len(parts) > 1:
            tokens = []
            for part in parts:
                if part:
                    tokens.extend(self._subword_tokenize(part))
            return tokens
        
        # CamelCase splitting
        parts = re.findall(r'[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\d|\W|$)|\d+', word)
        if len(parts) > 1:
            tokens = []
            for part in parts:
                if part in self.token_to_id:
                    tokens.append(part)
                else:
                    tokens.append(self.config.unk_token)
            return tokens
        
        # Character fallback for truly unknown
        return [self.config.unk_token]
    
    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        max_length: Optional[int] = None,
        padding: str = "max_length",
        truncation: bool = True,
        return_attention_mask: bool = True,
        return_security_type_ids: bool = False,
    ) -> Dict[str, List[int]]:
        """Encode text to token IDs."""
        max_length = max_length or self.config.max_length
        
        tokens = self.tokenize(text)
        
        # Add special tokens
        if add_special_tokens:
            tokens = [self.config.bos_token] + tokens + [self.config.eos_token]
        
        # Truncate
        if truncation and len(tokens) > max_length:
            tokens = tokens[:max_length - 1] + [self.config.eos_token]
        
        # Convert to IDs
        input_ids = [self.token_to_id.get(t, self.unk_token_id) for t in tokens]
        
        # Create attention mask
        attention_mask = [1] * len(input_ids)
        
        # Padding
        if padding == "max_length":
            pad_length = max_length - len(input_ids)
            if pad_length > 0:
                input_ids = input_ids + [self.pad_token_id] * pad_length
                attention_mask = attention_mask + [0] * pad_length
        
        result = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        
        if return_security_type_ids:
            result["security_type_ids"] = self._compute_security_type_ids(tokens, max_length)
        
        return result
    
    def _compute_security_type_ids(self, tokens: List[str], max_length: int) -> List[int]:
        """Compute security type IDs for tokens."""
        type_ids = []
        
        type_mapping = {
            "<IP_ADDR>": 1, "<HASH_MD5>": 2, "<HASH_SHA1>": 2, "<HASH_SHA256>": 2,
            "<CVE_ID>": 3, "<EMAIL>": 4, "<DOMAIN>": 5, "<URL>": 6,
            "<MAC_ADDR>": 7, "<FILE_PATH>": 8, "<REG_KEY>": 9, "<TIMESTAMP>": 10,
        }
        
        for token in tokens:
            type_ids.append(type_mapping.get(token, 0))
        
        # Pad
        type_ids = type_ids + [0] * (max_length - len(type_ids))
        
        return type_ids[:max_length]
    
    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        """Decode token IDs back to text."""
        tokens = []
        
        for tid in token_ids:
            if skip_special_tokens and tid in self.special_token_ids:
                continue
            if tid == self.pad_token_id:
                continue
            tokens.append(self.id_to_token.get(tid, self.config.unk_token))
        
        return " ".join(tokens)
    
    def batch_encode(
        self,
        texts: List[str],
        **kwargs
    ) -> Dict[str, List[List[int]]]:
        """Batch encode multiple texts."""
        batch_input_ids = []
        batch_attention_mask = []
        batch_security_type_ids = []
        
        for text in texts:
            encoded = self.encode(text, **kwargs)
            batch_input_ids.append(encoded["input_ids"])
            batch_attention_mask.append(encoded["attention_mask"])
            if "security_type_ids" in encoded:
                batch_security_type_ids.append(encoded["security_type_ids"])
        
        result = {
            "input_ids": batch_input_ids,
            "attention_mask": batch_attention_mask,
        }
        
        if batch_security_type_ids:
            result["security_type_ids"] = batch_security_type_ids
        
        return result
    
    def build_vocab_from_corpus(
        self,
        corpus: List[str],
        min_frequency: int = None,
        max_vocab_size: int = None,
    ) -> None:
        """Build vocabulary from a corpus of texts."""
        min_frequency = min_frequency or self.config.min_frequency
        max_vocab_size = max_vocab_size or self.config.vocab_size
        
        # Count token frequencies
        for text in corpus:
            tokens = self.tokenize(text)
            for token in tokens:
                self.token_frequencies[token] += 1
        
        # Filter by frequency and add to vocabulary
        sorted_tokens = sorted(
            self.token_frequencies.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        for token, freq in sorted_tokens:
            if len(self.token_to_id) >= max_vocab_size:
                break
            if freq >= min_frequency and token not in self.token_to_id:
                self._add_tokens([token])
    
    def save(self, path: str) -> None:
        """Save tokenizer to file."""
        import os
        os.makedirs(path, exist_ok=True)
        
        with open(os.path.join(path, "vocab.json"), "w") as f:
            json.dump(self.token_to_id, f, indent=2)
        
        with open(os.path.join(path, "config.json"), "w") as f:
            json.dump(self.config.__dict__, f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> "SecurityTokenizerBase":
        """Load tokenizer from file."""
        import os
        
        with open(os.path.join(path, "config.json")) as f:
            config_dict = json.load(f)
        
        config = TokenizerConfig(**config_dict)
        tokenizer = cls(config)
        
        with open(os.path.join(path, "vocab.json")) as f:
            vocab = json.load(f)
        
        tokenizer.token_to_id = vocab
        tokenizer.id_to_token = {v: k for k, v in vocab.items()}
        
        return tokenizer
