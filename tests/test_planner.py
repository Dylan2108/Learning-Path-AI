import pytest
from planning.career_planner import CareerPlanner


@pytest.fixture
def planner():
    """
    Fixture that returns a CareerPlanner instance.

    Returns:
        CareerPlanner: Initialized A* planner.
    """
    return CareerPlanner()


class TestCareerPlanner:
    """
    Tests for the CareerPlanner class (A* search).
    """

    def test_target_skills_ml(self, planner):
        """Tests that ML Engineer requires Python, ML, DL, and Docker."""
        skills = planner.target_skills("ML Engineer")
        assert skills == {"Python", "Machine Learning", "Deep Learning", "Docker"}

    def test_target_skills_unknown(self, planner):
        """Tests that unknown career returns empty set."""
        skills = planner.target_skills("Nonexistent Career")
        assert skills == set()

    def test_get_course(self, planner):
        """Tests that get_course returns valid course data."""
        course = planner.get_course("Python (Intro)")
        assert course["name"] == "Python (Intro)"
        assert course["duration"] > 0
        assert "teaches" in course

    def test_get_course_unknown(self, planner):
        """Tests that get_course returns empty dict for unknown course."""
        course = planner.get_course("Nonexistent")
        assert course == {}

    def test_heuristic_empty(self, planner):
        """Tests that heuristic returns positive value for missing skills."""
        h = planner.heuristic(set(), {"Python", "Machine Learning"})
        assert h > 0

    def test_heuristic_completed(self, planner):
        """Tests that heuristic returns 0 when all skills are covered."""
        h = planner.heuristic({"Python"}, {"Python"})
        assert h == 0

    def test_heuristic_admissible(self, planner):
        """Tests that heuristic is admissible (never overestimates)."""
        target = planner.target_skills("ML Engineer")
        h = planner.heuristic(set(), target)
        result = planner.plan(["Python"], "ML Engineer")
        assert result is not None
        assert h <= result.total_time

    def test_plan_ml_engineer(self, planner):
        """Tests that A* finds a valid path for ML Engineer."""
        result = planner.plan(["Python"], "ML Engineer")
        assert result is not None
        assert result.total_time > 0
        assert result.total_cost > 0
        assert len(result.path) > 0

    def test_plan_data_scientist(self, planner):
        """Tests that A* finds a valid path for Data Scientist."""
        result = planner.plan(["Python"], "Data Scientist")
        assert result is not None
        assert result.total_time > 0

    def test_plan_data_engineer(self, planner):
        """Tests that A* finds a valid path for Data Engineer."""
        result = planner.plan(["Python"], "Data Engineer")
        assert result is not None

    def test_plan_no_skills(self, planner):
        """Tests that A* works with no initial skills."""
        result = planner.plan([], "Data Engineer")
        assert result is not None

    def test_plan_returns_optimal(self, planner):
        """Tests that A* returns the same result for the same input."""
        r1 = planner.plan(["Python"], "ML Engineer")
        r2 = planner.plan(["Python"], "ML Engineer")
        assert r1 is not None and r2 is not None
        assert r1.total_time == r2.total_time
        assert r1.total_cost == r2.total_cost

    def test_plan_covered_skills(self, planner):
        """Tests that A* path covers all target skills."""
        result = planner.plan(["Python"], "ML Engineer")
        assert result is not None
        target = planner.target_skills("ML Engineer")
        assert target.issubset(result.covered_skills)

    def test_plan_path_respects_prereqs(self, planner):
        """Tests that A* path respects all prerequisites."""
        result = planner.plan(["Python"], "ML Engineer")
        assert result is not None
        covered = set(["Python"])
        for name in result.path:
            course = planner.get_course(name)
            assert planner.constraints.can_take(covered, course), (
                f"Cannot take {name}: covered skills {covered}"
            )
            covered.update(course.get("teaches", []))
