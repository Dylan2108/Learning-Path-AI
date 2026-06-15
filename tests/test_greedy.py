import pytest
from planning.greedy import GreedySolver
from planning.career_planner import CareerPlanner


@pytest.fixture
def greedy():
    """
    Fixture that returns a GreedySolver instance.

    Returns:
        GreedySolver: Initialized greedy solver.
    """
    return GreedySolver()


class TestGreedySolver:
    """
    Tests for the GreedySolver class.
    """

    def test_solve_ml_engineer(self, greedy):
        """Tests that Greedy finds a valid path for ML Engineer."""
        result = greedy.solve(["Python"], "ML Engineer")
        assert result is not None
        assert result.total_time > 0
        assert result.courses_taken > 0
        assert len(result.path) == result.courses_taken

    def test_solve_data_scientist(self, greedy):
        """Tests that Greedy finds a valid path for Data Scientist."""
        result = greedy.solve(["Python"], "Data Scientist")
        assert result is not None
        assert result.total_time > 0

    def test_solve_data_engineer(self, greedy):
        """Tests that Greedy finds a valid path for Data Engineer."""
        result = greedy.solve(["Python"], "Data Engineer")
        assert result is not None
        assert result.total_time > 0

    def test_solve_cloud_architect(self, greedy):
        """Tests that Greedy finds a valid path for Cloud Architect."""
        result = greedy.solve([], "Cloud Architect")
        assert result is not None
        assert result.total_time > 0

    def test_solve_devops_engineer(self, greedy):
        """Tests that Greedy finds a valid path for DevOps Engineer."""
        result = greedy.solve([], "DevOps Engineer")
        assert result is not None
        assert result.total_time > 0

    def test_unknown_career(self, greedy):
        """Tests that Greedy returns None for unknown career."""
        result = greedy.solve(["Python"], "Nonexistent Career")
        assert result is None

    def test_already_has_skills(self, greedy):
        """Tests that Greedy returns empty path when all skills are covered."""
        result = greedy.solve(
            ["Python", "Machine Learning", "Deep Learning", "Docker"], "ML Engineer"
        )
        assert result is not None
        assert result.courses_taken == 0
        assert result.total_time == 0

    def test_greedy_path_respects_prerequisites(self, greedy):
        """Tests that Greedy path respects all prerequisites."""
        result = greedy.solve(["Python"], "ML Engineer")
        assert result is not None
        covered = set(["Python"])
        for name in result.path:
            course = greedy.courses_by_name[name]
            assert greedy.constraints.can_take(covered, course)
            covered.update(course["teaches"])

    def test_greedy_covers_target_skills(self, greedy):
        """Tests that Greedy path covers all target skills."""
        result = greedy.solve(["Python"], "ML Engineer")
        assert result is not None
        target = greedy._target_skills("ML Engineer")
        covered = set()
        for name in result.path:
            covered.update(greedy.courses_by_name[name]["teaches"])
        assert target.issubset(covered)

    def test_greedy_vs_astar(self, greedy):
        """Tests that Greedy is never better than A* (A* is optimal)."""
        astar = CareerPlanner()
        r_greedy = greedy.solve(["Python"], "ML Engineer")
        r_astar = astar.plan(["Python"], "ML Engineer")
        assert r_greedy is not None
        assert r_astar is not None
        assert r_greedy.total_time >= r_astar.total_time
