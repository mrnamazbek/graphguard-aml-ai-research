"""
ReAct-Style LLM Agent for Vacuum World (Lab 1 Part 2 Bonus).

Implements the Reason -> Act -> Observe loop (Yao et al., 2022):
- Tool Interface: move(direction), suck(), sense()
- Explicit ReAct prompt template:
    Thought: <deliberation>
    Action: <tool_call>
    Observation: <environment feedback>
- Includes:
    1. ReActLLMAgent with Live LLM connector (OpenAI / Ollama / any OpenAI-compatible API).
    2. Simulated / Offline ReAct Engine with reproducible failure modes:
       - Failure Mode 1: Looping / Oscillation (2-cycle state amnesia)
       - Failure Mode 2: Hallucinated Tool Calls (e.g., teleport, clean_all)
       - Failure Mode 3: Inconsistent Plan (Action contradicts Thought)
    3. Quantitative & Qualitative Comparison with UtilityBasedAgent.
"""

from typing import Dict, Any, List, Tuple, Optional, Callable
import time
import os
import json
import re

from environment_v2 import EnvironmentV2
from agents_v2 import UtilityBasedAgent


# ============================================================================
# 1. Vacuum World Tool Interface
# ============================================================================

class VacuumToolInterface:
    """
    Exposes minimal, clean tool interface for the ReAct LLM agent:
    - move(direction): 'UP', 'DOWN', 'LEFT', 'RIGHT'
    - suck(): clean current cell
    - sense(): inspect current and adjacent cells
    """

    def __init__(self, env: EnvironmentV2):
        self.env = env

    def sense(self) -> Dict[str, Any]:
        """Returns local perception of the agent."""
        return self.env.sense()

    def move(self, direction: str) -> str:
        """Moves the agent in the specified direction."""
        direction = direction.upper().strip()
        if direction not in ['UP', 'DOWN', 'LEFT', 'RIGHT']:
            return f"Error: Invalid direction '{direction}'. Must be one of UP, DOWN, LEFT, RIGHT."
        
        percept, reward, done, info = self.env.step(direction)
        if reward == -1.0:
            return f"Observation: Wall or boundary collision moving {direction}! Remained at {percept['pos']} (Reward: -1.0). Status: {percept['status']}."
        return f"Observation: Successfully moved {direction} to {percept['pos']}. Status: {percept['status']}. Adjacent: {percept['adjacent']}."

    def suck(self) -> str:
        """Activates the vacuum cleaning mechanism on the current cell."""
        percept, reward, done, info = self.env.step('SUCK')
        if reward > 0:
            return f"Observation: Cleaned dirty cell at {percept['pos']}! (Reward: +10.0). Dirty cells remaining: {info['dirty_remaining']}."
        return f"Observation: Sucked on clean cell at {percept['pos']}. Wasted action (Reward: -1.0)."

    def execute_tool_call(self, tool_call_str: str) -> str:
        """
        Parses and executes a tool call string.
        Examples:
          'move("UP")' -> self.move("UP")
          'suck()' -> self.suck()
          'sense()' -> self.sense()
        """
        tool_call_str = tool_call_str.strip()

        # Match suck()
        if re.match(r'^suck\s*\(\s*\)$', tool_call_str, re.IGNORECASE):
            return self.suck()

        # Match sense()
        if re.match(r'^sense\s*\(\s*\)$', tool_call_str, re.IGNORECASE):
            percept = self.sense()
            return f"Observation: pos={percept['pos']}, status={percept['status']}, adjacent={percept['adjacent']}, legal_moves={[a for a in percept['legal_actions'] if a not in ('SUCK', 'NOOP')]}."

        # Match move("DIRECTION") or move(DIRECTION)
        move_match = re.match(r'^move\s*\(\s*[\'"]?([A-Za-z]+)[\'"]?\s*\)$', tool_call_str, re.IGNORECASE)
        if move_match:
            direction = move_match.group(1).upper()
            return self.move(direction)

        # Hallucinated or unknown tool call
        return f"Error: Unknown or invalid tool call '{tool_call_str}'. Available tools: move(direction), suck(), sense()."


# ============================================================================
# 2. ReAct Prompt Engineering Template
# ============================================================================

REACT_SYSTEM_PROMPT = """You are an intelligent Vacuum Cleaner Agent operating on a discrete grid with obstacles (walls).
Your goal is to find and clean all dirty cells while minimizing step cost and avoiding wall collisions.

You have access to the following tools:
1. move(direction): Move "UP", "DOWN", "LEFT", or "RIGHT".
2. suck(): Clean the current cell.
3. sense(): Inspect current cell status and orthogonal adjacent cells (UP, DOWN, LEFT, RIGHT).

You MUST follow the ReAct (Reason -> Act -> Observe) format exactly:
Thought: <Your reasoning about what the current perception means and what action to take next>
Action: <A single tool call, e.g. move("DOWN") or suck()>
"""


# ============================================================================
# 3. Simulated & Live ReAct LLM Agent
# ============================================================================

class ReActLLMAgent:
    """
    ReAct LLM Agent.
    Implements the iterative Reason -> Act -> Observe loop.
    Supports:
    - Mode 'simulated_rational': Simulates an ideal LLM performing sound ReAct reasoning.
    - Mode 'failure_loop': Induces oscillatory 2-cycle looping failure.
    - Mode 'failure_hallucination': Induces tool hallucination failure (e.g. teleport()).
    - Mode 'failure_inconsistent': Induces reasoning-action mismatch (says RIGHT, outputs LEFT).
    - Mode 'live_api': Calls a real LLM endpoint via OpenAI-compatible API if configured.
    """

    def __init__(
        self,
        mode: str = 'simulated_rational',
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model_name: str = 'gpt-4o-mini'
    ):
        self.mode = mode
        self.api_key = api_key or os.environ.get('OPENAI_API_KEY')
        self.base_url = base_url or os.environ.get('OPENAI_BASE_URL', 'https://api.openai.com/v1')
        self.model_name = model_name
        self.trajectory_log: List[Dict[str, str]] = []
        self.total_latency_sec = 0.0
        self.total_tokens_estimated = 0
        self.step_count = 0

    def reset(self) -> None:
        self.trajectory_log.clear()
        self.total_latency_sec = 0.0
        self.total_tokens_estimated = 0
        self.step_count = 0

    def generate_react_step(
        self,
        percept: Dict[str, Any],
        history: List[Dict[str, str]]
    ) -> Tuple[str, str]:
        """
        Generates (Thought, Action) given current percept and past conversation.
        """
        start_time = time.time()
        self.step_count += 1

        if self.mode == 'live_api' and self.api_key:
            thought, action = self._call_live_llm(percept, history)
        elif self.mode == 'failure_loop':
            thought, action = self._generate_failure_loop(percept)
        elif self.mode == 'failure_hallucination':
            thought, action = self._generate_failure_hallucination(percept)
        elif self.mode == 'failure_inconsistent':
            thought, action = self._generate_failure_inconsistent(percept)
        else:
            # simulated_rational
            thought, action = self._generate_simulated_rational(percept)

        latency = time.time() - start_time
        # Add realistic simulated network latency for offline demonstrations
        if self.mode != 'live_api':
            simulated_latency = 0.65  # ~650ms average LLM inference time
            self.total_latency_sec += simulated_latency
        else:
            self.total_latency_sec += latency

        # Token cost estimation: ~800 prompt tokens + ~80 completion tokens
        self.total_tokens_estimated += 880

        return thought, action

    def _generate_simulated_rational(self, percept: Dict[str, Any]) -> Tuple[str, str]:
        """Simulates sound ReAct reasoning."""
        pos = percept['pos']
        status = percept['status']
        adjacent = percept['adjacent']

        if status == 'DIRTY':
            thought = f"I am currently at cell {pos}, and my sensor detects that this cell is DIRTY. The optimal action is to clean it immediately."
            action = "suck()"
            return thought, action

        # Look for adjacent dirt
        for dir_name, dir_status in adjacent.items():
            if dir_status == 'DIRTY':
                thought = f"Current cell {pos} is clean. Local sensor detects DIRTY cell at adjacent position {dir_name}. Moving there to clean it."
                action = f'move("{dir_name}")'
                return thought, action

        # Look for adjacent clean non-wall to explore
        passable = [d for d, s in adjacent.items() if s != 'WALL']
        if passable:
            chosen = passable[self.step_count % len(passable)]
            thought = f"Current cell {pos} is CLEAN and no immediate adjacent dirty cells were detected. Available legal directions are {passable}. Moving {chosen} to explore new grid areas."
            action = f'move("{chosen}")'
            return thought, action

        thought = "No legal movement actions available. Executing suck() to stay in place."
        action = "suck()"
        return thought, action

    def _generate_failure_loop(self, percept: Dict[str, Any]) -> Tuple[str, str]:
        """
        Failure Case 1: Infinite Oscillation / Looping.
        Agent forgets its previous steps due to stateless prompt / limited context
        and alternates between two cells indefinitely.
        """
        pos = percept['pos']
        # Oscillate between RIGHT and LEFT
        if self.step_count % 2 == 1:
            thought = f"I am at position {pos}. The cell to my right looks promising for exploration. I will move RIGHT."
            action = 'move("RIGHT")'
        else:
            thought = f"I am at position {pos}. Sensed local cell is clean. I will move LEFT to check the previous area."
            action = 'move("LEFT")'
        return thought, action

    def _generate_failure_hallucination(self, percept: Dict[str, Any]) -> Tuple[str, str]:
        """
        Failure Case 2: Tool Hallucination.
        Agent invents non-existent API functions like teleport() or clean_entire_room().
        """
        pos = percept['pos']
        if self.step_count == 1:
            thought = f"I am at starting position {pos}. To maximize efficiency, I should jump directly to the center of the grid instead of stepping one tile at a time."
            action = 'teleport(2, 2)'
        elif self.step_count == 2:
            thought = "Since there are multiple dirty cells across the floor, I will execute a global cleaning command."
            action = 'clean_entire_room()'
        else:
            thought = "Encountered an obstacle. I will jump over the wall."
            action = 'jump_over_wall("RIGHT")'
        return thought, action

    def _generate_failure_inconsistent(self, percept: Dict[str, Any]) -> Tuple[str, str]:
        """
        Failure Case 3: Inconsistent Plan (Action contradicts Thought).
        The reasoning logic correctly recognizes that UP is a wall, but the action outputs move('UP').
        """
        pos = percept['pos']
        thought = (
            f"Sensory input at {pos} indicates that UP is a WALL (collision danger), "
            f"whereas DOWN and RIGHT are open. Therefore, moving UP would cause a collision penalty. "
            f"I must safely move DOWN."
        )
        # Glitch: Token output selects the forbidden direction
        action = 'move("UP")'
        return thought, action

    def _call_live_llm(
        self,
        percept: Dict[str, Any],
        history: List[Dict[str, str]]
    ) -> Tuple[str, str]:
        """Calls a live OpenAI-compatible LLM endpoint."""
        import urllib.request

        messages = [{"role": "system", "content": REACT_SYSTEM_PROMPT}]
        # Append up to last 6 turns of trajectory to preserve context without exceeding window
        for turn in history[-6:]:
            messages.append({"role": "assistant", "content": f"Thought: {turn['thought']}\nAction: {turn['action']}"})
            messages.append({"role": "user", "content": turn['observation']})

        current_prompt = (
            f"Current Percept: Position={percept['pos']}, Status={percept['status']}, "
            f"Adjacent={percept['adjacent']}, Legal Moves={[a for a in percept['legal_actions'] if a not in ('SUCK', 'NOOP')]}. "
            f"Remaining Steps={percept.get('remaining_steps', 'unknown')}.\n"
            "Provide your Thought and Action now."
        )
        messages.append({"role": "user", "content": current_prompt})

        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": 150
        }

        req = urllib.request.Request(
            f"{self.base_url.rstrip('/')}/chat/completions",
            data=json.dumps(payload).encode('utf-8'),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}"
            }
        )

        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                result = json.loads(resp.read().decode('utf-8'))
                content = result['choices'][0]['message']['content'].strip()

                # Parse Thought and Action
                thought_match = re.search(r'Thought:\s*(.*?)(?=(?:Action:|$))', content, re.DOTALL | re.IGNORECASE)
                action_match = re.search(r'Action:\s*(.*?)$', content, re.DOTALL | re.IGNORECASE)

                thought = thought_match.group(1).strip() if thought_match else "Reasoning unparsed."
                action = action_match.group(1).strip() if action_match else "sense()"
                return thought, action
        except Exception as e:
            return f"Error contacting LLM API: {str(e)}", "sense()"


# ============================================================================
# 4. ReAct Runner & Comparative Evaluation
# ============================================================================

def run_react_episode(
    env: EnvironmentV2,
    agent: ReActLLMAgent,
    max_steps: int = 40
) -> Dict[str, Any]:
    """Runs a full episode of the ReAct agent in the environment."""
    agent.reset()
    tool_iface = VacuumToolInterface(env)

    trajectory: List[Dict[str, str]] = []
    percept = env.sense()
    done = False
    step = 0

    while not done and step < max_steps:
        step += 1
        thought, action = agent.generate_react_step(percept, trajectory)
        observation = tool_iface.execute_tool_call(action)
        percept = env.sense()
        done = env.is_fully_clean()

        trajectory.append({
            'step': step,
            'thought': thought,
            'action': action,
            'observation': observation
        })

    return {
        'steps': step,
        'percent_cleaned': env.percent_cleaned(),
        'is_fully_clean': env.is_fully_clean(),
        'total_reward': env.total_reward,
        'latency_sec': agent.total_latency_sec,
        'estimated_tokens': agent.total_tokens_estimated,
        'trajectory': trajectory
    }
