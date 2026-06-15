from __future__ import annotations


class State:
    """
    Represents a search state for the A* algorithm.

    Tracks both the set of completed courses (for path reconstruction)
    and the set of covered skills (for goal checking / heuristic).
    """

    def __init__(
        self,
        completed_courses: set[str],
        covered_skills: set[str],
        path: list[str],
        total_cost: int,
        total_time: int,
    ):
        """
        Initializes a search state.

        Args:
            completed_courses (set[str]): Names of courses already taken.
            covered_skills (set[str]): Skills covered by completed courses + initial skills.
            path (list[str]): Ordered list of course names taken so far.
            total_cost (int): Accumulated monetary cost.
            total_time (int): Accumulated duration in weeks.
        """
        self.completed_courses = set(completed_courses)
        self.covered_skills = set(covered_skills)
        self.path = path
        self.total_cost = total_cost
        self.total_time = total_time

    def __lt__(self, other: State) -> bool:
        """
        Compares two states by total_time (for heap ordering).

        Args:
            other (State): Another state to compare against.
        Returns:
            bool: True if this state has less total_time than other.
        """
        return self.total_time < other.total_time
