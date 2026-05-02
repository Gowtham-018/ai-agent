import json
import os
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime

class MemoryManager:
    """
    Simple memory manager for storing and retrieving conversation history.
    """

    def __init__(self, memory_file: str = "data/memory/conversation_history.json"):
        """
        Initialize the memory manager.

        Args:
            memory_file: Path to the memory file
        """
        self.memory_file = Path(memory_file)
        self.memory_file.parent.mkdir(parents=True, exist_ok=True)
        self.history: List[Dict[str, Any]] = []
        self.load_history()

    def load_history(self) -> List[Dict[str, Any]]:
        """
        Load conversation history from file.

        Returns:
            List of conversation messages
        """
        if self.memory_file.exists():
            try:
                with open(self.memory_file, 'r', encoding='utf-8') as f:
                    self.history = json.load(f)
                print(f"Loaded {len(self.history)} messages from memory")
            except Exception as e:
                print(f"Error loading memory: {e}")
                self.history = []
        else:
            self.history = []
            print("No existing memory file found, starting fresh")

        return self.history

    def save_history(self) -> bool:
        """
        Save conversation history to file.

        Returns:
            True if saved successfully, False otherwise
        """
        try:
            with open(self.memory_file, 'w', encoding='utf-8') as f:
                json.dump(self.history, f, indent=2, ensure_ascii=False)
            print(f"Saved {len(self.history)} messages to memory")
            return True
        except Exception as e:
            print(f"Error saving memory: {e}")
            return False

    def add_message(self, role: str, content: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        """
        Add a message to the conversation history.

        Args:
            role: Role of the message sender (e.g., 'user', 'assistant', 'system')
            content: Content of the message
            metadata: Optional metadata for the message
        """
        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat()
        }

        if metadata:
            message["metadata"] = metadata

        self.history.append(message)

        # Auto-save after adding message
        self.save_history()

    def get_history(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Get the conversation history.

        Args:
            limit: Maximum number of recent messages to return

        Returns:
            List of conversation messages
        """
        if limit is None:
            return self.history.copy()
        else:
            return self.history[-limit:].copy()

    def get_messages_for_llm(self, limit: Optional[int] = None) -> List[Dict[str, str]]:
        """
        Get messages formatted for LLM consumption.

        Args:
            limit: Maximum number of recent messages to return

        Returns:
            List of messages with 'role' and 'content' keys
        """
        history = self.get_history(limit)
        return [{"role": msg["role"], "content": msg["content"]} for msg in history]

    def clear_history(self) -> bool:
        """
        Clear all conversation history.

        Returns:
            True if cleared successfully, False otherwise
        """
        self.history = []
        return self.save_history()

    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the conversation history.

        Returns:
            Dictionary with memory statistics
        """
        if not self.history:
            return {"total_messages": 0, "total_tokens": 0}

        total_messages = len(self.history)

        # Rough token estimation (1 token ≈ 4 characters)
        total_chars = sum(len(msg.get("content", "")) for msg in self.history)
        estimated_tokens = total_chars // 4

        # Count messages by role
        role_counts = {}
        for msg in self.history:
            role = msg.get("role", "unknown")
            role_counts[role] = role_counts.get(role, 0) + 1

        return {
            "total_messages": total_messages,
            "estimated_tokens": estimated_tokens,
            "role_counts": role_counts,
            "memory_file": str(self.memory_file)
        }

# Global memory manager instance
_memory_manager = None

def get_memory_manager() -> MemoryManager:
    """
    Get or create the global memory manager instance.

    Returns:
        MemoryManager instance
    """
    global _memory_manager
    if _memory_manager is None:
        _memory_manager = MemoryManager()
    return _memory_manager

# Convenience functions
def save_message(role: str, content: str, metadata: Optional[Dict[str, Any]] = None) -> None:
    """
    Convenience function to save a message.

    Args:
        role: Role of the message sender
        content: Content of the message
        metadata: Optional metadata
    """
    manager = get_memory_manager()
    manager.add_message(role, content, metadata)

def get_conversation_history(limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """
    Convenience function to get conversation history.

    Args:
        limit: Maximum number of recent messages to return

    Returns:
        List of conversation messages
    """
    manager = get_memory_manager()
    return manager.get_history(limit)

def get_messages_for_llm(limit: Optional[int] = None) -> List[Dict[str, str]]:
    """
    Convenience function to get messages formatted for LLM.

    Args:
        limit: Maximum number of recent messages to return

    Returns:
        List of messages for LLM consumption
    """
    manager = get_memory_manager()
    return manager.get_messages_for_llm(limit)

# For testing
if __name__ == "__main__":
    # Test the memory manager
    manager = get_memory_manager()

    # Add some test messages
    manager.add_message("system", "You are a helpful AI assistant.")
    manager.add_message("user", "What is the capital of France?")
    manager.add_message("assistant", "The capital of France is Paris.")

    # Get history
    history = manager.get_history()
    print(f"Conversation history: {len(history)} messages")

    # Get stats
    stats = manager.get_stats()
    print(f"Memory stats: {stats}")

    # Get messages for LLM
    llm_messages = manager.get_messages_for_llm()
    print(f"LLM messages: {len(llm_messages)} messages")