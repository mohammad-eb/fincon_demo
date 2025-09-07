"""
Perception module for FINCON agents.
Handles perception and processing of various inputs.
"""

from typing import Dict, List, Any
import numpy as np

class PerceptionModule:
    """
    Perception module for FINCON agents.
    
    This module handles the perception and processing of various inputs,
    including text and numerical data.
    """
    
    def __init__(self, agent_type: str = None):
        """
        Initialize the perception module.
        
        Args:
            agent_type (str, optional): Type of agent this module belongs to
        """
        self.agent_type = agent_type
        self.embeddings = {}
        self.memory = {}

    def process_text(self, text: str) -> Dict[str, Any]:
        """
        Process text input and extract relevant information.
        
        Args:
            text (str): Input text to process
            
        Returns:
            Dict[str, Any]: Processed text information
        """
        return {
            'text': text,
            'length': len(text),
            'embedding': None  # Placeholder for text embedding
        }

    def process_numerical(self, data: List[float]) -> Dict[str, Any]:
        """
        Process numerical data and extract features.
        
        Args:
            data (List[float]): List of numerical data
            
        Returns:
            Dict[str, Any]: Processed numerical features
        """
        if not data:
            return {}
        
        return {
            'data': data,
            'mean': np.mean(data),
            'std': np.std(data),
            'min': min(data),
            'max': max(data)
        }

    def update_memory(self, key: str, value: Any):
        """
        Update the perception memory.
        
        Args:
            key (str): Memory key
            value (Any): Value to store
        """
        self.memory[key] = value

    def get_memory(self, key: str) -> Any:
        """
        Retrieve from perception memory.
        
        Args:
            key (str): Memory key
            
        Returns:
            Any: Stored value or None if not found
        """
        return self.memory.get(key)

    def clear_memory(self):
        """Clear the perception memory."""
        self.memory.clear()