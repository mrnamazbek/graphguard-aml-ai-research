"""
Agent architectures for Lab 1 Part 1: RandomAgent and SimpleReflexAgent.
"""

from typing import Dict, Any, List
import random
from abc import ABC, abstractmethod


class Agent(ABC):
    """Abstract Base Class for an Agent in the Vacuum World."""

    def __init__(self, name: str, seed: int = None):
        self.name = name
        self.rng = random.Random(seed)

    @abstractmethod
    def act(self, percept: Dict[str, Any]) -> str:
        """Selects an action given the current percept."""
        pass

    def reset(self, seed: int = None) -> None:
        """Resets agent internal state if applicable."""
        if seed is not None:
            self.rng = random.Random(seed)


class RandomAgent(Agent):
    """
    Random Agent (Baseline):
    Chooses uniformly at random among all currently available legal actions.
    No condition-action rules; may suck clean cells or move into legal directions.
    """

    def __init__(self, seed: int = None):
        super().__init__(name="RandomAgent", seed=seed)

    def act(self, percept: Dict[str, Any]) -> str:
        legal_actions: List[str] = percept.get('legal_actions', ['SUCK'])
        return self.rng.choice(legal_actions)


class SimpleReflexAgent(Agent):
    """
    Simple Reflex Agent:
    Acts directly on current percept using condition-action rules:
    - Rule 1: If current cell is DIRTY -> SUCK
    - Rule 2: If current cell is CLEAN -> Move in a legal direction.
    
    Supports two movement strategies:
    - 'random': Chooses randomly among legal movement actions (UP, DOWN, LEFT, RIGHT).
    - 'fixed': Selects first available legal movement from a fixed priority order (UP -> RIGHT -> DOWN -> LEFT).
    """

    def __init__(self, movement_mode: str = 'random', seed: int = None):
        name = f"SimpleReflexAgent({movement_mode})"
        super().__init__(name=name, seed=seed)
        self.movement_mode = movement_mode
        self.fixed_priority = ['UP', 'RIGHT', 'DOWN', 'LEFT']

    def act(self, percept: Dict[str, Any]) -> str:
        # Condition-Action Rule 1: Dirt present -> Clean it immediately
        if percept.get('status') == 'DIRTY':
            return 'SUCK'

        # Condition-Action Rule 2: Clean cell -> Move
        legal_actions: List[str] = percept.get('legal_actions', [])
        movement_actions = [a for a in legal_actions if a != 'SUCK']

        if not movement_actions:
            return 'SUCK'

        if self.movement_mode == 'fixed':
            # Deterministic fixed priority
            for preferred in self.fixed_priority:
                if preferred in movement_actions:
                    return preferred
            return movement_actions[0]

        # Default: Random legal movement
        return self.rng.choice(movement_actions)
