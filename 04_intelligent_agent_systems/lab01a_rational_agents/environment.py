"""
Vacuum World Environment for Lab 1 Part 1.
Implements the PEAS framework on an N x N discrete grid.
"""

from typing import Tuple, Dict, List, Any
import random


class Environment:
    """
    N x N Grid Environment for the Vacuum Cleaner Agent.
    
    PEAS Description:
    - Performance: Clean all dirty cells in minimal steps with minimal energy consumption.
    - Environment: N x N discrete 2D grid, fully observable to an omniscient observer
      but partially observable to the simple reflex agent (agent only senses current cell).
    - Actuators: Movement ('UP', 'DOWN', 'LEFT', 'RIGHT') and Cleaning ('SUCK', 'NOOP').
    - Sensors: Location sensor and Dirt sensor on current cell.
    """

    CLEAN = 0
    DIRTY = 1

    ACTIONS = ['UP', 'DOWN', 'LEFT', 'RIGHT', 'SUCK']

    MOVE_DELTAS = {
        'UP': (-1, 0),
        'DOWN': (1, 0),
        'LEFT': (0, -1),
        'RIGHT': (0, 1),
    }

    def __init__(self, n: int = 5, p: float = 0.3, seed: int = None):
        """
        Initialize the N x N grid environment.
        
        Args:
            n: Grid dimension (n x n).
            p: Probability of each cell being dirty at initialization.
            seed: Optional random seed for reproducibility.
        """
        self.n = n
        self.p = p
        self.rng = random.Random(seed)
        self.grid = [[self.CLEAN for _ in range(n)] for _ in range(n)]
        self.initial_dirty_count = 0
        self.current_dirty_count = 0
        self.reset(seed=seed)

    def reset(self, seed: int = None) -> None:
        """Resets the environment with dirt placed according to probability p."""
        if seed is not None:
            self.rng = random.Random(seed)

        self.grid = [[self.CLEAN for _ in range(self.n)] for _ in range(self.n)]
        self.initial_dirty_count = 0

        for r in range(self.n):
            for c in range(self.n):
                if self.rng.random() < self.p:
                    self.grid[r][c] = self.DIRTY
                    self.initial_dirty_count += 1

        # Guarantee at least one dirty cell for meaningful evaluation
        if self.initial_dirty_count == 0 and self.n > 0:
            r, c = self.rng.randint(0, self.n - 1), self.rng.randint(0, self.n - 1)
            self.grid[r][c] = self.DIRTY
            self.initial_dirty_count = 1

        self.current_dirty_count = self.initial_dirty_count

    def get_legal_actions(self, agent_pos: Tuple[int, int]) -> List[str]:
        """
        Returns the legal actions from the current agent position.
        SUCK is always legal. Movement is legal if it remains within bounds [0, n-1].
        """
        r, c = agent_pos
        legal = ['SUCK']
        if r > 0:
            legal.append('UP')
        if r < self.n - 1:
            legal.append('DOWN')
        if c > 0:
            legal.append('LEFT')
        if c < self.n - 1:
            legal.append('RIGHT')
        return legal

    def sense(self, agent_pos: Tuple[int, int]) -> Dict[str, Any]:
        """
        Exposes percept to the agent at current agent position.
        
        Returns:
            Dict containing:
            - 'status': 'DIRTY' if cell is dirty, 'CLEAN' otherwise.
            - 'pos': tuple (r, c)
            - 'legal_actions': list of legal action strings
        """
        r, c = agent_pos
        is_dirty = (self.grid[r][c] == self.DIRTY)
        return {
            'status': 'DIRTY' if is_dirty else 'CLEAN',
            'pos': (r, c),
            'legal_actions': self.get_legal_actions(agent_pos)
        }

    def step(self, agent_pos: Tuple[int, int], action: str) -> Tuple[Tuple[int, int], float]:
        """
        Executes one action from the agent.
        
        Args:
            agent_pos: current (r, c) position.
            action: action string in ['UP', 'DOWN', 'LEFT', 'RIGHT', 'SUCK', 'NOOP'].
            
        Returns:
            Tuple of (new_pos, reward).
            Reward structure:
            - Successful SUCK: +10.0
            - Redundant SUCK on clean cell: -1.0
            - Legal move: -0.1 (step cost)
            - Wall collision: -1.0 (agent stays in place)
        """
        r, c = agent_pos

        if action == 'SUCK':
            if self.grid[r][c] == self.DIRTY:
                self.grid[r][c] = self.CLEAN
                self.current_dirty_count -= 1
                return agent_pos, 10.0
            else:
                return agent_pos, -1.0

        if action in self.MOVE_DELTAS:
            dr, dc = self.MOVE_DELTAS[action]
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.n and 0 <= nc < self.n:
                return (nr, nc), -0.1
            else:
                # Wall bump
                return agent_pos, -1.0

        # NOOP or unknown
        return agent_pos, 0.0

    def is_fully_clean(self) -> bool:
        """Returns True if no dirty cells remain."""
        return self.current_dirty_count == 0

    def percent_cleaned(self) -> float:
        """Calculates percentage of initial dirt cleaned."""
        if self.initial_dirty_count == 0:
            return 100.0
        cleaned = self.initial_dirty_count - self.current_dirty_count
        return (cleaned / self.initial_dirty_count) * 100.0
