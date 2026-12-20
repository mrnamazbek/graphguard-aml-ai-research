# Class Task: BDI Multi-Agent System for Autonomous Robot Soccer

**Course:** DSSC5112 — Artificial Intelligence  
**Institution:** Kazakh-British Technical University (KBTU FIT)  
**Academic Term:** Fall 2026  
**Topic:** Belief-Desire-Intention (BDI) Model, Rules Specification, and Pseudocode for Robot Soccer Roles

---

## 1. Research & Defense Team

| Student Full Name | Student ID | Defense Role & Architectural Responsibility |
| :--- | :--- | :--- |
| **Namazbek Bekzhanov** | **25MD0317** | **Team Lead** & General BDI Cycle / PRS Architecture |
| **Yeldos Anarbay** | **25MD0316** | **Free-Kick-Taker Agent** (Corner kicks, set-pieces, crossing) |
| **Didar Auesbay** | **25MD0303** | **Attacker Agent** (Ball acquisition, goal scoring, tackling) |
| **Shyntas Bidaishiev** | **25MD0291** | **Defender Agent** (Goal defense, shot blocking, ball clearance) |
| **Ibragim Anzir** | **25MD0311** | **Player / Midfielder Agent** (Zone positioning, ball movement) |
| **Yersultan Zhubandyk** | **25MD0301** | **Multi-Agent Coordination** & Dynamic Role Reassignment |

---

## 2. Theoretical BDI Foundations in Robot Soccer

The **BDI (Belief-Desire-Intention)** architecture (Bratman, Rao & Georgeff) models rational agency in real-time, dynamic, partially observable multi-agent environments such as RoboCup:

1. **Beliefs ($B$):** The agent's dynamic state of knowledge regarding its own physical status, the ball trajectory, teammates, opponents, and referee game phases.
2. **Desires ($D$):** High-level motivational objectives stemming from the agent's designated tactical role.
3. **Intentions ($I$):** Committed, executable plans chosen during the deliberation process that the agent pursues until achieved, rendered infeasible, or overridden by a high-priority interrupt (e.g. referee whistle or sudden danger).

### The Continuous BDI Control Cycle

$$\text{Percepts} \xrightarrow{\text{BRF}} \text{Beliefs} \xrightarrow{\text{Options}} \text{Desires} \xrightarrow{\text{Deliberate}} \text{Intentions} \xrightarrow{\text{Execute}} \text{Actions}$$

1. **Belief Revision Function ($\text{BRF}$):** $B_{t} = \text{BRF}(B_{t-1}, \text{percept}_{t})$.
2. **Option Generation ($\text{Options}$):** $D_{t} = \text{generate\_options}(B_{t}, I_{t-1})$.
3. **Deliberation / Filter ($\text{Filter}$):** $I_{t} = \text{filter}(B_{t}, D_{t}, I_{t-1})$.
4. **Action Execution:** $\text{action}_{t} = \text{execute}(I_{t})$.

---

## 3. Role Breakdown & BDI Mapping

Based on the classroom lecture specification:

| Role | Core Responsibilities | Strategies / Plans |
| :--- | :--- | :--- |
| **Free-kick-taker** | `take-corner` | `pass` |
| **Attacker** | `get-ball`, `score-goal` | `pass`, `tackle`, `shoot` |
| **Defender** | `defend-goal`, `clear-ball` | `block`, `mark`, `pass` |
| **Player** (Support/Midfield) | `position`, `move-ball` | `go-zone`, `pass` |

---

## 4. Formal Production Rules (Condition $\rightarrow$ Action)

### 4.1. Free-Kick-Taker
* **Rule FK-01 (Approach Ball):**  
  $\text{IF } \text{Belief}(\text{Referee} = \text{CORNER\_OURS}) \land \text{Belief}(\text{Role} = \text{FreeKickTaker}) \land \lnot\text{Belief}(\text{AtBall}) \implies \text{Intention} = \text{NavigateToCornerArc()}$
* **Rule FK-02 (Long Cross Pass):**  
  $\text{IF } \text{Belief}(\text{AtBall}) \land \exists t \in \text{Teammates} : \text{InPenaltyBox}(t) \land \text{IsOpenPassingLane}(t) \implies \text{Intention} = \text{PassChip}(t)$
* **Rule FK-03 (Short Corner Pass):**  
  $\text{IF } \text{Belief}(\text{AtBall}) \land \exists t \in \text{Teammates} : \text{IsNear}(t, 5\text{m}) \land \text{IsOpenPassingLane}(t) \implies \text{Intention} = \text{PassGround}(t)$
* **Rule FK-04 (Role Transition):**  
  $\text{IF } \text{Belief}(\text{BallKicked}) \implies \text{Intention} = \text{SwitchRole}(\text{Player})$

### 4.2. Attacker
* **Rule AT-01 (Shoot at Goal):**  
  $\text{IF } \text{Belief}(\text{HasBall}) \land \text{Belief}(\text{DistToOppGoal} < 14\text{m}) \land \text{Belief}(\text{ShotAngleOpen} > 15^\circ) \implies \text{Intention} = \text{ShootAtGoal}(\text{BestPost})$
* **Rule AT-02 (Assist / Pass):**  
  $\text{IF } \text{Belief}(\text{HasBall}) \land \exists t \in \text{Teammates} : (\text{xG}(t) > \text{xG}(\text{Self}) + 0.20) \land \text{IsOpenPassingLane}(t) \implies \text{Intention} = \text{PassToTeammate}(t)$
* **Rule AT-03 (Defensive Tackle):**  
  $\text{IF } \lnot\text{Belief}(\text{TeamHasBall}) \land \text{Belief}(\text{OpponentHasBall}) \land \text{Belief}(\text{DistToBall} < 1.2\text{m}) \implies \text{Intention} = \text{ExecuteTackle}()$
* **Rule AT-04 (Get Free Ball):**  
  $\text{IF } \text{Belief}(\text{BallIsFree}) \land \text{Belief}(\text{ClosestTeammateToBall} = \text{Self}) \implies \text{Intention} = \text{SprintToInterceptBall}()$

### 4.3. Defender
* **Rule DF-01 (Emergency Clearance):**  
  $\text{IF } \text{Belief}(\text{BallInOwnBox}) \land \text{Belief}(\text{HighImmediateThreat}) \land (\text{HasBall} \lor \text{NearBall}) \implies \text{Intention} = \text{ClearBallSafely}(\text{FlankOrHigh})$
* **Rule DF-02 (Block Shooting Lane):**  
  $\text{IF } \text{Belief}(\text{OpponentInShootingZone}) \land \lnot\text{Belief}(\text{HasBall}) \implies \text{Intention} = \text{PositionOnVector}(\text{BallPos}, \text{HomeGoalCenter})$
* **Rule DF-03 (Man-to-Man Mark):**  
  $\text{IF } \lnot\text{Belief}(\text{BallNear}) \land \exists o \in \text{Opponents} : \text{InDefensiveSector}(o) \land \lnot\text{IsMarked}(o) \implies \text{Intention} = \text{MarkOpponent}(o, \text{Dist}=1.5\text{m})$
* **Rule DF-04 (Constructive Build-up Pass):**  
  $\text{IF } \text{Belief}(\text{HasBall}) \land \lnot\text{Belief}(\text{HighImmediateThreat}) \land \exists m \in \text{Midfielders} : \text{IsOpen}(m) \implies \text{Intention} = \text{PassToMidfield}(m)$

### 4.4. Player (Midfielder / Generic)
* **Rule PL-01 (Maintain Tactical Shape / Go-Zone):**  
  $\text{IF } \lnot\text{Belief}(\text{HasBall}) \land \text{Belief}(\text{DistanceToZoneAnchor} > 4.0\text{m}) \implies \text{Intention} = \text{NavigateToZone}(\text{AssignedZone})$
* **Rule PL-02 (Progress Ball Forward):**  
  $\text{IF } \text{Belief}(\text{HasBall}) \land \exists a \in \text{Attackers} : \text{IsOpen}(a) \land \text{IsForward}(a) \implies \text{Intention} = \text{PassThroughBall}(a)$
* **Rule PL-03 (Recycle Possession):**  
  $\text{IF } \text{Belief}(\text{HasBall}) \land \text{Belief}(\text{ForwardLanesBlocked}) \land \exists d \in \text{Defenders} : \text{IsOpen}(d) \implies \text{Intention} = \text{PassBackwards}(d)$
* **Rule PL-04 (Triangulation Support):**  
  $\text{IF } \text{Belief}(\text{TeammateHasBall}) \implies \text{Intention} = \text{FormPassingTriangle}(\text{BallHolder})$

---

## 5. Comprehensive Pseudocode

```python
class BDISoccerAgent:
    def __init__(self, agent_id, initial_role):
        self.id = agent_id
        self.role = initial_role          # Free-kick-taker, Attacker, Defender, Player
        self.beliefs = {}
        self.desires = []
        self.current_intention = None
        self.plan = None

    def sense_and_revise_beliefs(self, percept):
        """Step 1: BRF (Belief Revision Function)"""
        self.beliefs["ball_pos"] = percept.ball_pos
        self.beliefs["ball_vel"] = percept.ball_vel
        self.beliefs["ball_owner"] = percept.ball_owner
        self.beliefs["my_pos"] = percept.my_pos
        self.beliefs["my_zone"] = compute_zone(percept.my_pos)
        self.beliefs["teammates"] = percept.teammates
        self.beliefs["opponents"] = percept.opponents
        self.beliefs["referee_state"] = percept.referee_state
        self.beliefs["has_ball"] = (percept.ball_owner == self.id)
        self.beliefs["dist_to_ball"] = norm(percept.ball_pos - percept.my_pos)

    def generate_desires(self):
        """Step 2: Generate candidate Desires based on Role and Beliefs"""
        self.desires.clear()
        ref = self.beliefs["referee_state"]

        if self.role == "Free-kick-taker":
            if ref in ["CORNER_KICK_OURS", "FREE_KICK_OURS"]:
                self.desires.append("TAKE_CORNER")
            else:
                self.desires.append("REVERT_TO_PLAYER")

        elif self.role == "Attacker":
            if self.beliefs["has_ball"]:
                if self.can_shoot_safely():
                    self.desires.append("SCORE_GOAL")
                else:
                    self.desires.append("PASS_TO_OPEN_TEAMMATE")
            else:
                if self.beliefs["ball_owner"] is not None and self.is_opponent(self.beliefs["ball_owner"]):
                    if self.beliefs["dist_to_ball"] < 2.0:
                        self.desires.append("TACKLE_OPPONENT")
                    else:
                        self.desires.append("PRESS_BALL")
                else:
                    self.desires.append("GET_BALL")

        elif self.role == "Defender":
            if self.is_ball_in_danger_zone():
                if self.beliefs["has_ball"] or self.beliefs["dist_to_ball"] < 1.0:
                    self.desires.append("CLEAR_BALL")
                else:
                    self.desires.append("BLOCK_SHOT")
            else:
                if self.beliefs["has_ball"]:
                    self.desires.append("BUILD_UP_PASS")
                else:
                    self.desires.append("MARK_OPPONENT")

        elif self.role == "Player":
            if self.beliefs["has_ball"]:
                self.desires.append("MOVE_BALL")
            else:
                self.desires.append("MAINTAIN_POSITION")

    def deliberate_and_commit(self):
        """Step 3: Filter desires into committed Intentions and generate Action Plan"""
        if not self.desires:
            self.current_intention = "IDLE"
            self.plan = ActionPlan(["WAIT"])
            return

        # Select highest-priority desire
        chosen_desire = self.desires[0]
        self.current_intention = chosen_desire

        # Map Intention to operational Strategy / Plan
        if chosen_desire == "TAKE_CORNER":
            target = self.find_best_box_receiver()
            self.plan = ActionPlan(["APPROACH_CORNER_ARC", f"PASS_CROSS({target.id})"])

        elif chosen_desire == "SCORE_GOAL":
            target_post = self.find_uncovered_post()
            self.plan = ActionPlan([f"SHOOT({target_post})"])

        elif chosen_desire == "PASS_TO_OPEN_TEAMMATE" or chosen_desire == "BUILD_UP_PASS" or chosen_desire == "MOVE_BALL":
            best_mate = self.find_progressive_open_teammate()
            self.plan = ActionPlan([f"PASS({best_mate.id})"])

        elif chosen_desire == "TACKLE_OPPONENT":
            self.plan = ActionPlan(["ENGAGE_SLIDE_OR_PRESS", "EXTRACT_BALL"])

        elif chosen_desire == "CLEAR_BALL":
            safe_flank = self.calculate_safe_flank_vector()
            self.plan = ActionPlan([f"KICK_STRONG({safe_flank})"])

        elif chosen_desire == "BLOCK_SHOT":
            block_pos = self.calculate_intercept_point(self.beliefs["ball_pos"], GOAL_CENTER)
            self.plan = ActionPlan([f"MOVE_TO({block_pos})", "SPREAD_BODY"])

        elif chosen_desire == "MARK_OPPONENT":
            opp = self.select_most_dangerous_unmarked_opponent()
            self.plan = ActionPlan([f"SHADOW_MARK({opp.id}, dist=1.5)"])

        elif chosen_desire == "MAINTAIN_POSITION":
            zone_center = self.get_assigned_zone_center()
            self.plan = ActionPlan([f"GO_ZONE({zone_center})"])

        elif chosen_desire == "REVERT_TO_PLAYER":
            self.role = "Player"
            self.plan = ActionPlan(["WAIT"])

    def execute_plan_step(self):
        """Step 4: Execute atomic action in environment"""
        if self.plan and not self.plan.is_empty():
            action = self.plan.next_action()
            return action.execute(self.beliefs)
        return "NO_OP"

    # Main BDI Execution Cycle
    def bdi_cycle(self, percept):
        self.sense_and_revise_beliefs(percept)
        self.generate_desires()
        self.deliberate_and_commit()
        return self.execute_plan_step()
```

---

## 6. Multi-Agent Coordination & Conflict Resolution
1. **Dynamic Role Swapping:** If an Attacker drops deep to recover the ball, the nearest Player (Midfielder) temporarily assumes the Attacker role to prevent counter-attack stagnation.
2. **Explicit Passing Protocol:** Before executing `pass`, the passer broadcasts `PASS_INTENT(receiver_id, target_coords)`. The receiver acknowledges with `READY_RECEIVE` to prevent turnover.
3. **Deadlock Prevention:** If two defenders are equidistant to the ball, tie-breaking is decided deterministically via lowest agent ID.
