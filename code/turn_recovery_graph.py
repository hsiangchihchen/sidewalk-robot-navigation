"""Build Run 15 from Run 13 with a camera-guided tight-turn maneuver."""
from goal_pavement_graph import write_planner_candidate


def write_candidate(source, destination):
    from turn_recovery_planner import TurnRecoveryPlanner

    write_planner_candidate(source, destination, TurnRecoveryPlanner(), 15, ((1, 4), (1, -4), (2, 0)))
