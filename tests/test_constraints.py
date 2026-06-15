import pytest
from planning.constraints import ConstraintManager


@pytest.fixture
def cm():
    """
    Fixture that returns a ConstraintManager instance.

    Returns:
        ConstraintManager: Initialized with project data files.
    """
    return ConstraintManager("data/prerequisites.json", "data/courses.json")


class TestConstraintManager:
    """
    Tests for the ConstraintManager class.
    """

    def test_prerequisites_of_ml(self, cm):
        """Tests that Machine Learning requires Python and Statistics."""
        prereqs = cm.prerequisites_of_skill("Machine Learning")
        assert "Python" in prereqs
        assert "Statistics" in prereqs

    def test_prerequisites_of_python(self, cm):
        """Tests that Python has no prerequisites."""
        prereqs = cm.prerequisites_of_skill("Python")
        assert prereqs == set()

    def test_prerequisites_of_deep_learning(self, cm):
        """Tests that Deep Learning requires Machine Learning."""
        prereqs = cm.prerequisites_of_skill("Deep Learning")
        assert "Machine Learning" in prereqs

    def test_can_take_no_prereqs(self, cm):
        """Tests that a course with no prerequisites can be taken."""
        course = {"teaches": ["Python"]}
        assert cm.can_take(set(), course)

    def test_cannot_take_ml_without_stats(self, cm):
        """Tests that ML cannot be taken without Statistics."""
        course = {"teaches": ["Machine Learning"]}
        assert not cm.can_take({"Python"}, course)

    def test_can_take_ml_with_all_prereqs(self, cm):
        """Tests that ML can be taken with all prerequisites."""
        course = {"teaches": ["Machine Learning"]}
        assert cm.can_take({"Python", "Statistics", "Linear Algebra"}, course)

    def test_can_take_docker_with_linux(self, cm):
        """Tests that Docker can be taken with Linux."""
        course = {"teaches": ["Docker"]}
        assert cm.can_take({"Linux"}, course)

    def test_can_take_multi_skill_course(self, cm):
        """Tests that multi-skill courses handle self-prerequisites correctly."""
        # Course that teaches ML+DL covers DL's prereq (ML) itself
        course = {"teaches": ["Machine Learning", "Deep Learning"]}
        assert cm.can_take({"Python", "Statistics", "Linear Algebra"}, course)
        # But it doesn't cover ML's own prereqs (Statistics, Linear Algebra)
        assert not cm.can_take({"Python"}, course)
        assert cm.can_take(
            {"Python", "Statistics", "Linear Algebra", "Machine Learning"}, course
        )
