"""
Agent Architectures for Lab 1 Part 2: Agent Architecture Shootout.

Implements all 5 classical agent architectures:
1. RandomAgent (Baseline)
2. SimpleReflexAgent (Condition-action rules, memoryless)
3. ModelBasedReflexAgent (Internal belief state / map, local reflex rules)
4. GoalBasedAgent (Internal model, BFS shortest path planning to nearest dirt / frontier)
5. UtilityBasedAgent (Explicit multi-attribute utility function: cleaning value, distance, battery budget)
"""

from typing import Dict, Any, List, Tuple, Optional, Set
import random
from abc import ABC, abstractmethod
from collections import deque


class BaseAgent(ABC):
    """Abstract Base Class for all Vacuum World Agents."""

    def __init__(self, name: str, seed: Optional[int] = None):
        self.name = name
        self.rng = random.Random(seed)
        self.total_decisions = 0

    @abstractmethod
    def act(self, percept: Dict[str, Any]) -> str:
        """Selects an action given the current local percept."""
        pass

    def reset(self, seed: Optional[int] = None, max_steps: Optional[int] = None) -> None:
        """Resets internal agent state for a new trial."""
        if seed is not None:
            self.rng = random.Random(seed)
        self.total_decisions = 0


# ============================================================================
# 1. Random Agent (Baseline from Part 1)
# ============================================================================

class RandomAgent(BaseAgent):
    """
    Uniform Random Baseline Agent.
    Selects uniformly at random among currently available legal actions.
    Has no memory, no goals, and no model of the environment.
    """

    def __init__(self, seed: Optional[int] = None):
        super().__init__(name="RandomAgent", seed=seed)

    def act(self, percept: Dict[str, Any]) -> str:
        self.total_decisions += 1
        legal_actions = percept.get('legal_actions', ['SUCK'])
        # Filter out NOOP if there are movement/cleaning actions available
        candidates = [a for a in legal_actions if a != 'NOOP'] or legal_actions
        return self.rng.choice(candidates)


# ============================================================================
# 2. Simple Reflex Agent (Condition-Action Rules from Part 1)
# ============================================================================

class SimpleReflexAgent(BaseAgent):
    """
    Simple Reflex Agent.
    Condition-Action Rules:
    - Rule 1: If current cell is DIRTY -> SUCK
    - Rule 2: If current cell is CLEAN -> Move in a legal direction.
    
    Movement strategy:
    - 'random': Random choice among legal movements.
    - 'fixed': Deterministic fixed priority (UP -> RIGHT -> DOWN -> LEFT).
    """

    def __init__(self, movement_mode: str = 'random', seed: Optional[int] = None):
        name = f"SimpleReflexAgent({movement_mode})"
        super().__init__(name=name, seed=seed)
        self.movement_mode = movement_mode
        self.fixed_priority = ['UP', 'RIGHT', 'DOWN', 'LEFT']

    def act(self, percept: Dict[str, Any]) -> str:
        self.total_decisions += 1
        # Condition-Action Rule 1: Clean dirty cell immediately
        if percept.get('status') == 'DIRTY':
            return 'SUCK'

        # Condition-Action Rule 2: Move if clean
        legal_actions = percept.get('legal_actions', [])
        movement_actions = [a for a in legal_actions if a not in ('SUCK', 'NOOP')]

        if not movement_actions:
            return 'SUCK'

        if self.movement_mode == 'fixed':
            for preferred in self.fixed_priority:
                if preferred in movement_actions:
                    return preferred
            return movement_actions[0]

        return self.rng.choice(movement_actions)


# ============================================================================
# 3. Model-Based Reflex Agent (Internal Map + Visited State)
# ============================================================================

class ModelBasedReflexAgent(BaseAgent):
    """
    Model-Based Reflex Agent.
    Maintains an internal model of the world:
    - Sensed map of cell states: 'CLEAN', 'DIRTY', 'WALL', 'UNKNOWN'
    - Visited counts and recency for loop breaking
    
    Local reflex rules conditioned on state:
    1. If current cell is DIRTY -> SUCK (update model: cell is now CLEAN)
    2. If an adjacent cell is known DIRTY and passable -> Move to it
    3. If an adjacent cell is UNVISITED and passable -> Move to it (local exploration)
    4. If all adjacent cells have been visited -> Move to the legal neighbor
       with the minimum visit count (ties broken randomly or by recency)
    """

    MOVE_DELTAS = {
        'UP': (-1, 0),
        'DOWN': (1, 0),
        'LEFT': (0, -1),
        'RIGHT': (0, 1),
    }

    def __init__(self, seed: Optional[int] = None):
        super().__init__(name="ModelBasedReflexAgent", seed=seed)
        self.map_state: Dict[Tuple[int, int], str] = {}
        self.visited_counts: Dict[Tuple[int, int], int] = {}
        self.last_visit_step: Dict[Tuple[int, int], int] = {}
        self.current_step = 0

    def reset(self, seed: Optional[int] = None, max_steps: Optional[int] = None) -> None:
        super().reset(seed=seed, max_steps=max_steps)
        self.map_state.clear()
        self.visited_counts.clear()
        self.last_visit_step.clear()
        self.current_step = 0

    def _update_model(self, percept: Dict[str, Any]) -> Tuple[int, int]:
        """Integrates local percept into internal map representation."""
        pos = percept['pos']
        r, c = pos
        self.current_step += 1

        # Current cell status & visit history
        self.map_state[pos] = percept['status']
        self.visited_counts[pos] = self.visited_counts.get(pos, 0) + 1
        self.last_visit_step[pos] = self.current_step

        # Update adjacent cells perceived by 1-hop sensors
        adjacent = percept.get('adjacent', {})
        for direction, adj_status in adjacent.items():
            dr, dc = self.MOVE_DELTAS[direction]
            adj_pos = (r + dr, c + dc)
            if adj_status == 'WALL':
                self.map_state[adj_pos] = 'WALL'
            else:
                # If we haven't visited or current reading is newer
                if adj_pos not in self.map_state or self.map_state[adj_pos] != 'WALL':
                    if adj_pos not in self.visited_counts:
                        self.map_state[adj_pos] = adj_status

        return pos

    def act(self, percept: Dict[str, Any]) -> str:
        self.total_decisions += 1
        pos = self._update_model(percept)
        r, c = pos

        # Rule 1: SUCK dirty current cell
        if percept.get('status') == 'DIRTY':
            self.map_state[pos] = 'CLEAN'
            return 'SUCK'

        legal_actions = percept.get('legal_actions', [])
        movement_actions = [a for a in legal_actions if a in self.MOVE_DELTAS]
        if not movement_actions:
            return 'SUCK'

        # Rule 2: If an adjacent neighbor is known DIRTY, move there immediately
        adjacent_percept = percept.get('adjacent', {})
        for action in movement_actions:
            if adjacent_percept.get(action) == 'DIRTY':
                return action

        # Rule 3: If an adjacent neighbor is unvisited, explore it
        unvisited_moves = []
        for action in movement_actions:
            dr, dc = self.MOVE_DELTAS[action]
            adj_pos = (r + dr, c + dc)
            if self.visited_counts.get(adj_pos, 0) == 0:
                unvisited_moves.append(action)

        if unvisited_moves:
            return self.rng.choice(unvisited_moves)

        # Rule 4: All adjacent neighbors visited -> pick neighbor with minimal visit count
        # Break ties using least recently visited to prevent 2-cycle oscillations
        best_action = min(
            movement_actions,
            key=lambda a: (
                self.visited_counts.get((r + self.MOVE_DELTAS[a][0], c + self.MOVE_DELTAS[a][1]), 0),
                self.last_visit_step.get((r + self.MOVE_DELTAS[a][0], c + self.MOVE_DELTAS[a][1]), 0)
            )
        )
        return best_action


# ============================================================================
# 4. Goal-Based Agent (Internal Model + BFS Shortest Path Planning)
# ============================================================================

class GoalBasedAgent(BaseAgent):
    """
    Goal-Based Agent.
    Maintains internal model of known passable cells, walls, and dirt.
    Goal Hierarchy:
    1. Primary Goal: Clean current cell if dirty (SUCK).
    2. Exploitation Goal: If dirty cells are known on the map, plan shortest path (BFS)
       to the nearest known dirty cell and execute the first step.
    3. Exploration Goal: If no dirty cells are currently known, plan shortest path (BFS)
       to the nearest unvisited frontier cell (passable known cell with unvisited neighbors).
    4. Terminal Goal: If all reachable cells have been visited and no dirt remains -> NOOP.
    """

    MOVE_DELTAS = {
        'UP': (-1, 0),
        'DOWN': (1, 0),
        'LEFT': (0, -1),
        'RIGHT': (0, 1),
    }

    DELTA_TO_ACTION = {v: k for k, v in MOVE_DELTAS.items()}

    def __init__(self, seed: Optional[int] = None):
        super().__init__(name="GoalBasedAgent", seed=seed)
        self.known_walls: Set[Tuple[int, int]] = set()
        self.known_dirty: Set[Tuple[int, int]] = set()
        self.known_clean: Set[Tuple[int, int]] = set()
        self.visited: Set[Tuple[int, int]] = set()
        self.current_pos: Tuple[int, int] = (0, 0)

    def reset(self, seed: Optional[int] = None, max_steps: Optional[int] = None) -> None:
        super().reset(seed=seed, max_steps=max_steps)
        self.known_walls.clear()
        self.known_dirty.clear()
        self.known_clean.clear()
        self.visited.clear()
        self.current_pos = (0, 0)

    def _update_model(self, percept: Dict[str, Any]) -> Tuple[int, int]:
        pos = percept['pos']
        r, c = pos
        self.current_pos = pos
        self.visited.add(pos)

        if percept['status'] == 'DIRTY':
            self.known_dirty.add(pos)
            self.known_clean.discard(pos)
        else:
            self.known_clean.add(pos)
            self.known_dirty.discard(pos)

        adjacent = percept.get('adjacent', {})
        for direction, status in adjacent.items():
            dr, dc = self.MOVE_DELTAS[direction]
            adj_pos = (r + dr, c + dc)
            if status == 'WALL':
                self.known_walls.add(adj_pos)
                self.known_dirty.discard(adj_pos)
                self.known_clean.discard(adj_pos)
            elif status == 'DIRTY':
                if adj_pos not in self.visited:
                    self.known_dirty.add(adj_pos)
            elif status == 'CLEAN':
                if adj_pos not in self.visited:
                    self.known_clean.add(adj_pos)

        return pos

    def _bfs_shortest_path(self, start: Tuple[int, int], goals: Set[Tuple[int, int]]) -> Optional[List[str]]:
        """Plans the shortest path via BFS over known passable space."""
        if not goals or start in goals:
            return []

        queue = deque([(start, [])])
        visited_nodes = {start}

        while queue:
            curr, path = queue.popleft()
            if curr in goals:
                return path

            curr_r, curr_c = curr
            for action, (dr, dc) in self.MOVE_DELTAS.items():
                nxt = (curr_r + dr, curr_c + dc)
                # Must not be a known wall, and must be in visited/known space
                if nxt not in self.known_walls and nxt not in visited_nodes:
                    # Allow traversing through visited or known passable cells
                    if nxt in self.visited or nxt in self.known_dirty or nxt in self.known_clean:
                        visited_nodes.add(nxt)
                        queue.append((nxt, path + [action]))
        return None

    def _find_frontiers(self) -> Set[Tuple[int, int]]:
        """Identifies known visited cells that have unvisited, non-wall neighbors."""
        frontiers = set()
        for pos in self.visited:
            r, c = pos
            for dr, dc in self.MOVE_DELTAS.values():
                adj = (r + dr, c + dc)
                if adj not in self.known_walls and adj not in self.visited:
                    # adj is an unvisited frontier candidate
                    frontiers.add(pos)
                    break
        return frontiers

    def act(self, percept: Dict[str, Any]) -> str:
        self.total_decisions += 1
        pos = self._update_model(percept)

        # Goal 1: Clean current cell if dirty
        if percept.get('status') == 'DIRTY':
            self.known_dirty.discard(pos)
            self.known_clean.add(pos)
            return 'SUCK'

        legal_actions = percept.get('legal_actions', [])
        movement_actions = [a for a in legal_actions if a in self.MOVE_DELTAS]
        if not movement_actions:
            return 'NOOP'

        # Goal 2: Path to nearest known dirty cell
        targets = {d for d in self.known_dirty if d != pos}
        if targets:
            path = self._bfs_shortest_path(pos, targets)
            if path and path[0] in movement_actions:
                return path[0]

        # Goal 3: Path to nearest exploration frontier
        frontiers = self._find_frontiers()
        if frontiers:
            if pos in frontiers:
                # We are directly at a frontier! Move to an unvisited non-wall neighbor
                for action in movement_actions:
                    dr, dc = self.MOVE_DELTAS[action]
                    nxt = (pos[0] + dr, pos[1] + dc)
                    if nxt not in self.visited and nxt not in self.known_walls:
                        return action

            path = self._bfs_shortest_path(pos, frontiers)
            if path and path[0] in movement_actions:
                return path[0]

        # Goal 4: Fallback to legal movement with minimum visit count
        return self.rng.choice(movement_actions)


# ============================================================================
# 5. Utility-Based Agent (Multi-Attribute Utility Function)
# ============================================================================

class UtilityBasedAgent(BaseAgent):
    """
    Utility-Based Agent.
    Scores candidate actions using an explicit multi-attribute utility function:
    
    U(action) = w_clean * CleanValue(action)
              + w_dist  * ProximityToDirt(action)
              + w_exp   * ExplorationUtility(action, battery_ratio)
              - w_cost  * StepCost(action, battery_ratio)
              - w_pen   * VisitPenalty(action)
              
    Explicitly balances:
    1. Immediate cleaning reward (+10) vs redundant suck penalty (-1).
    2. Proximity to known dirty cells (distance discounted value).
    3. Exploration value discounted as battery budget diminishes.
    4. Step cost sensitivity increasing under depleted battery conditions.
    """

    MOVE_DELTAS = {
        'UP': (-1, 0),
        'DOWN': (1, 0),
        'LEFT': (0, -1),
        'RIGHT': (0, 1),
    }

    def __init__(self, seed: Optional[int] = None):
        super().__init__(name="UtilityBasedAgent", seed=seed)
        self.known_walls: Set[Tuple[int, int]] = set()
        self.known_dirty: Set[Tuple[int, int]] = set()
        self.known_clean: Set[Tuple[int, int]] = set()
        self.visited_counts: Dict[Tuple[int, int], int] = {}
        self.max_steps = 500

    def reset(self, seed: Optional[int] = None, max_steps: Optional[int] = None) -> None:
        super().reset(seed=seed, max_steps=max_steps)
        self.known_walls.clear()
        self.known_dirty.clear()
        self.known_clean.clear()
        self.visited_counts.clear()
        if max_steps is not None:
            self.max_steps = max_steps

    def _update_model(self, percept: Dict[str, Any]) -> Tuple[int, int]:
        pos = percept['pos']
        r, c = pos
        self.visited_counts[pos] = self.visited_counts.get(pos, 0) + 1

        if percept['status'] == 'DIRTY':
            self.known_dirty.add(pos)
            self.known_clean.discard(pos)
        else:
            self.known_clean.add(pos)
            self.known_dirty.discard(pos)

        adjacent = percept.get('adjacent', {})
        for direction, status in adjacent.items():
            dr, dc = self.MOVE_DELTAS[direction]
            adj_pos = (r + dr, c + dc)
            if status == 'WALL':
                self.known_walls.add(adj_pos)
                self.known_dirty.discard(adj_pos)
                self.known_clean.discard(adj_pos)
            elif status == 'DIRTY':
                if adj_pos not in self.visited_counts:
                    self.known_dirty.add(adj_pos)
            elif status == 'CLEAN':
                if adj_pos not in self.visited_counts:
                    self.known_clean.add(adj_pos)

        if 'max_steps' in percept:
            self.max_steps = percept['max_steps']

        return pos

    def _compute_bfs_distances(self, start: Tuple[int, int]) -> Dict[Tuple[int, int], int]:
        """Calculates exact path distances from start to all known reachable cells."""
        distances = {start: 0}
        queue = deque([start])

        while queue:
            curr = queue.popleft()
            curr_dist = distances[curr]
            r, c = curr
            for dr, dc in self.MOVE_DELTAS.values():
                nxt = (r + dr, c + dc)
                if nxt not in self.known_walls and nxt not in distances:
                    if nxt in self.visited_counts or nxt in self.known_dirty or nxt in self.known_clean:
                        distances[nxt] = curr_dist + 1
                        queue.append(nxt)
        return distances

    def _score_action(
        self,
        action: str,
        current_pos: Tuple[int, int],
        percept: Dict[str, Any],
        battery_ratio: float
    ) -> float:
        """Computes scalar utility score U(s, a)."""
        r, c = current_pos

        if action == 'SUCK':
            # Cleaning value
            if percept.get('status') == 'DIRTY':
                return 150.0  # Dominant priority: clean current cell
            else:
                return -100.0  # Wasted suck on clean cell

        if action == 'NOOP':
            # Low utility unless done
            return -50.0

        if action not in self.MOVE_DELTAS:
            return -100.0

        dr, dc = self.MOVE_DELTAS[action]
        next_pos = (r + dr, c + dc)

        # Immediate wall penalty
        if next_pos in self.known_walls:
            return -1000.0

        utility = 0.0

        # Component 1: Distance-discounted value of known dirty cells
        dirty_targets = [d for d in self.known_dirty if d != current_pos]
        if dirty_targets:
            distances = self._compute_bfs_distances(next_pos)
            min_dist = float('inf')
            for target in dirty_targets:
                if target in distances:
                    min_dist = min(min_dist, distances[target])
                else:
                    # Manhattan estimate if outside currently connected explored subgraph
                    manhattan = abs(next_pos[0] - target[0]) + abs(next_pos[1] - target[1])
                    min_dist = min(min_dist, manhattan)

            if min_dist != float('inf'):
                # Closer to dirty cell gives higher utility
                utility += 80.0 / (1.0 + min_dist)

        # Component 2: Information Gain / Exploration Utility
        # Scaled by remaining battery ratio: early game explores aggressively; late game conserves energy
        if next_pos not in self.visited_counts:
            # High reward for stepping into unvisited cell
            utility += 45.0 * (0.3 + 0.7 * battery_ratio)
        else:
            # Check if next_pos borders unvisited cells
            unvisited_adjacent = 0
            for adr, adc in self.MOVE_DELTAS.values():
                adj = (next_pos[0] + adr, next_pos[1] + adc)
                if adj not in self.visited_counts and adj not in self.known_walls:
                    unvisited_adjacent += 1
            utility += 15.0 * unvisited_adjacent * battery_ratio

        # Component 3: Step & Battery Depletion Cost
        # As battery runs low (battery_ratio -> 0), step costs feel heavier
        base_step_cost = 1.0
        urgency_multiplier = 1.0 + (1.0 - battery_ratio) * 3.0
        utility -= base_step_cost * urgency_multiplier

        # Component 4: Visit Penalty (prevents oscillation)
        visit_count = self.visited_counts.get(next_pos, 0)
        utility -= 4.0 * visit_count

        return utility

    def act(self, percept: Dict[str, Any]) -> str:
        self.total_decisions += 1
        pos = self._update_model(percept)

        # Calculate remaining battery ratio
        remaining = percept.get('remaining_steps', self.max_steps)
        battery_ratio = max(0.0, min(1.0, remaining / max(1, self.max_steps)))

        legal_actions = percept.get('legal_actions', ['SUCK'])

        # If current cell is dirty, SUCK has dominant utility
        if percept.get('status') == 'DIRTY':
            self.known_dirty.discard(pos)
            self.known_clean.add(pos)
            return 'SUCK'

        # Evaluate candidate actions
        candidate_actions = [a for a in legal_actions if a != 'NOOP'] or legal_actions
        scored_actions = [
            (action, self._score_action(action, pos, percept, battery_ratio))
            for action in candidate_actions
        ]

        # Select action with maximal utility
        scored_actions.sort(key=lambda item: item[1], reverse=True)
        best_action = scored_actions[0][0]
        return best_action
