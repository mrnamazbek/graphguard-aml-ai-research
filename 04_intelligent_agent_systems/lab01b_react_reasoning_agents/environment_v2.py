"""
Extended Vacuum World Environment for Lab 1 Part 2 (Agent Architecture Shootout).

Key extensions over Lab 1 Part 1:
1. Obstacles / Wall cells with configurable density (default: 15%).
2. Local sensing: Agent perceives only its current cell and immediate adjacent cells
   (Von Neumann neighborhood: UP, DOWN, LEFT, RIGHT), not the global grid.
3. Step / Battery Budget tracking.
4. Support for all agent architectures (Reflex, Model-Based, Goal-Based, Utility-Based, and ReAct).
"""

from typing import Tuple, Dict, List, Any, Optional
import random
from collections import deque


class EnvironmentV2:
    """
    N x N Grid Environment with Obstacles and Local Sensing.

    PEAS Specification:
    - Performance: Maximize dirty cells cleaned within the battery/step budget,
      minimize step costs (-0.1 per move), eliminate wall collisions (-1.0).
    - Environment: N x N discrete 2D grid with 15% static wall cells (obstacles).
      Partially observable: Agent only perceives local 1-hop neighborhood.
    - Actuators: Movement ('UP', 'DOWN', 'LEFT', 'RIGHT'), Cleaning ('SUCK'), No-op ('NOOP').
    - Sensors: Local sensor suite returning current cell status and orthogonal adjacent cell statuses.
    """

    CLEAN = 0
    DIRTY = 1
    WALL = 2

    ACTIONS = ['UP', 'DOWN', 'LEFT', 'RIGHT', 'SUCK', 'NOOP']

    MOVE_DELTAS = {
        'UP': (-1, 0),
        'DOWN': (1, 0),
        'LEFT': (0, -1),
        'RIGHT': (0, 1),
    }

    def __init__(
        self,
        n: int = 5,
        dirt_prob: float = 0.3,
        wall_prob: float = 0.15,
        max_steps: Optional[int] = None,
        seed: Optional[int] = None
    ):
        """
        Initialize the extended environment.

        Args:
            n: Grid dimension (n x n).
            dirt_prob: Probability of non-wall cells being initialized dirty.
            wall_prob: Probability of cells being obstacles/walls (default 0.15 = 15%).
            max_steps: Hard step/battery budget. Defaults to 4 * n * n if None.
            seed: Random seed for reproducible benchmarks.
        """
        self.n = n
        self.dirt_prob = dirt_prob
        self.wall_prob = wall_prob
        self.max_steps = max_steps if max_steps is not None else max(100, 4 * n * n)
        self.rng = random.Random(seed)

        self.grid: List[List[int]] = [[self.CLEAN for _ in range(n)] for _ in range(n)]
        self.initial_agent_pos: Tuple[int, int] = (0, 0)
        self.agent_pos: Tuple[int, int] = (0, 0)

        self.initial_dirty_count = 0
        self.current_dirty_count = 0
        self.total_passable_cells = 0
        self.step_count = 0
        self.total_reward = 0.0

        self.reset(seed=seed)

    def reset(self, seed: Optional[int] = None) -> Tuple[int, int]:
        """
        Resets the environment grid with guaranteed reachable configuration.

        Ensures:
        - Agent starting position is on a passable (non-wall) cell.
        - Wall density matches target wall_prob (approx 15%).
        - Only reachable non-wall cells count towards reachable dirt.
        """
        if seed is not None:
            self.rng = random.Random(seed)

        self.grid = [[self.CLEAN for _ in range(self.n)] for _ in range(self.n)]
        self.step_count = 0
        self.total_reward = 0.0

        # 1. Place walls with probability wall_prob
        # Keep (0, 0) initially open for agent start
        for r in range(self.n):
            for c in range(self.n):
                if (r, c) == (0, 0):
                    continue
                if self.rng.random() < self.wall_prob:
                    self.grid[r][c] = self.WALL

        # Find reachable cells from (0, 0) using BFS
        reachable = self._compute_reachable((0, 0))
        # If (0, 0) is surrounded or reachable component is too small (< 40% of grid),
        # clear paths to ensure a fair, non-degenerate environment
        if len(reachable) < max(3, int(0.4 * self.n * self.n)):
            # Clear walls in orthogonal cross from (0, 0)
            for i in range(self.n):
                self.grid[0][i] = self.CLEAN
                self.grid[i][0] = self.CLEAN
            reachable = self._compute_reachable((0, 0))

        self.agent_pos = (0, 0)
        self.initial_agent_pos = (0, 0)

        # 2. Place dirt only on passable reachable cells with probability dirt_prob
        self.initial_dirty_count = 0
        for (r, c) in reachable:
            if self.rng.random() < self.dirt_prob:
                self.grid[r][c] = self.DIRTY
                self.initial_dirty_count += 1

        # Guarantee at least one dirty cell for meaningful evaluation
        if self.initial_dirty_count == 0 and len(reachable) > 0:
            target = self.rng.choice(list(reachable))
            self.grid[target[0]][target[1]] = self.DIRTY
            self.initial_dirty_count = 1

        self.current_dirty_count = self.initial_dirty_count
        self.total_passable_cells = len(reachable)
        return self.agent_pos

    def _compute_reachable(self, start: Tuple[int, int]) -> set:
        """Finds all cells reachable from start via 4-connected passable paths."""
        visited = set()
        queue = deque([start])
        visited.add(start)

        while queue:
            curr_r, curr_c = queue.popleft()
            for dr, dc in self.MOVE_DELTAS.values():
                nr, nc = curr_r + dr, curr_c + dc
                if 0 <= nr < self.n and 0 <= nc < self.n:
                    if self.grid[nr][nc] != self.WALL and (nr, nc) not in visited:
                        visited.add((nr, nc))
                        queue.append((nr, nc))
        return visited

    def is_in_bounds(self, r: int, c: int) -> bool:
        """Checks if coordinate (r, c) lies inside grid boundaries."""
        return 0 <= r < self.n and 0 <= c < self.n

    def get_legal_actions(self, agent_pos: Optional[Tuple[int, int]] = None) -> List[str]:
        """
        Returns legal actions from agent_pos.
        SUCK and NOOP are always legal.
        Movement is legal if destination is within bounds and not a wall.
        """
        pos = agent_pos if agent_pos is not None else self.agent_pos
        r, c = pos
        legal = ['SUCK', 'NOOP']

        for action, (dr, dc) in self.MOVE_DELTAS.items():
            nr, nc = r + dr, c + dc
            if self.is_in_bounds(nr, nc) and self.grid[nr][nc] != self.WALL:
                legal.append(action)

        return legal

    def sense(self, agent_pos: Optional[Tuple[int, int]] = None) -> Dict[str, Any]:
        """
        Local sensing perception:
        Agent perceives ONLY its current cell + immediate orthogonal neighbors
        (Von Neumann neighborhood: UP, DOWN, LEFT, RIGHT).

        Returns:
            Dict containing:
            - 'pos': tuple (r, c)
            - 'status': 'DIRTY' or 'CLEAN'
            - 'adjacent': dict of {'UP': status, 'DOWN': status, 'LEFT': status, 'RIGHT': status}
              where status is 'DIRTY', 'CLEAN', or 'WALL' (boundaries are reported as 'WALL')
            - 'legal_actions': list of legal action strings
            - 'remaining_steps': integer budget remaining
            - 'max_steps': total step budget
        """
        pos = agent_pos if agent_pos is not None else self.agent_pos
        r, c = pos

        curr_status = 'DIRTY' if self.grid[r][c] == self.DIRTY else 'CLEAN'

        adjacent = {}
        for action, (dr, dc) in self.MOVE_DELTAS.items():
            nr, nc = r + dr, c + dc
            if not self.is_in_bounds(nr, nc):
                adjacent[action] = 'WALL'
            elif self.grid[nr][nc] == self.WALL:
                adjacent[action] = 'WALL'
            elif self.grid[nr][nc] == self.DIRTY:
                adjacent[action] = 'DIRTY'
            else:
                adjacent[action] = 'CLEAN'

        return {
            'pos': (r, c),
            'status': curr_status,
            'adjacent': adjacent,
            'legal_actions': self.get_legal_actions(pos),
            'remaining_steps': max(0, self.max_steps - self.step_count),
            'max_steps': self.max_steps,
        }

    def step(self, action: str) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """
        Executes an action in the environment.

        Args:
            action: string in ['UP', 'DOWN', 'LEFT', 'RIGHT', 'SUCK', 'NOOP']

        Returns:
            percept: Next local percept dictionary.
            reward: Step reward (+10 for clean, -0.1 for move, -1.0 for wall bump / redundant suck).
            done: Boolean flag (True if all reachable dirt cleaned or step budget exhausted).
            info: Additional metrics (steps, percent_cleaned, dirty_remaining).
        """
        self.step_count += 1
        r, c = self.agent_pos
        reward = 0.0

        if action == 'SUCK':
            if self.grid[r][c] == self.DIRTY:
                self.grid[r][c] = self.CLEAN
                self.current_dirty_count -= 1
                reward = 10.0
            else:
                # Redundant suck on clean cell
                reward = -1.0

        elif action in self.MOVE_DELTAS:
            dr, dc = self.MOVE_DELTAS[action]
            nr, nc = r + dr, c + dc

            if self.is_in_bounds(nr, nc) and self.grid[nr][nc] != self.WALL:
                self.agent_pos = (nr, nc)
                reward = -0.1  # Normal movement energy penalty
            else:
                # Wall bump / Boundary bump: agent stays in place, penalize
                reward = -1.0

        elif action == 'NOOP':
            reward = 0.0
        else:
            # Invalid action
            reward = -1.0

        self.total_reward += reward

        done = (self.current_dirty_count == 0) or (self.step_count >= self.max_steps)

        info = {
            'step': self.step_count,
            'remaining_steps': max(0, self.max_steps - self.step_count),
            'dirty_remaining': self.current_dirty_count,
            'initial_dirty': self.initial_dirty_count,
            'percent_cleaned': self.percent_cleaned(),
            'is_fully_clean': self.is_fully_clean(),
            'total_reward': self.total_reward,
        }

        return self.sense(), reward, done, info

    def is_fully_clean(self) -> bool:
        """Returns True if all reachable dirty cells are cleaned."""
        return self.current_dirty_count == 0

    def percent_cleaned(self) -> float:
        """Percentage of initial reachable dirty cells successfully cleaned."""
        if self.initial_dirty_count == 0:
            return 100.0
        cleaned = self.initial_dirty_count - self.current_dirty_count
        return round((cleaned / self.initial_dirty_count) * 100.0, 2)

    def render_ascii(self) -> str:
        """Returns an ASCII visualization of the grid state."""
        lines = []
        top_border = "+" + "---+" * self.n
        lines.append(top_border)
        for r in range(self.n):
            row_str = "|"
            for c in range(self.n):
                cell_char = " "
                if self.grid[r][c] == self.WALL:
                    cell_char = "###"
                elif (r, c) == self.agent_pos:
                    if self.grid[r][c] == self.DIRTY:
                        cell_char = "A*D"
                    else:
                        cell_char = " A "
                elif self.grid[r][c] == self.DIRTY:
                    cell_char = " D "
                else:
                    cell_char = " . "
                row_str += cell_char + "|"
            lines.append(row_str)
            lines.append(top_border)
        return "\n".join(lines)
