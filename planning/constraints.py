import json
import logging

logger = logging.getLogger(__name__)


class ConstraintManager:
    """
    Handles prerequisite validation between skills.

    Prerequisites are defined at the skill level:
      to take a course that teaches skill X, you must have already
      covered all prerequisite skills of X.
    """

    def __init__(self, prerequisites_path: str, courses_path: str = ""):
        """
        Initializes the constraint manager.

        Args:
            prerequisites_path (str): Path to prerequisites.json file.
            courses_path (str): Path to courses.json file (optional).
        """
        logger.debug("Loading prerequisites from %s", prerequisites_path)
        with open(prerequisites_path) as f:
            raw = json.load(f)
        self.skill_prereqs: dict[str, set[str]] = {}
        for entry in raw:
            skill = entry.get("skill", entry.get("course", ""))
            prereq = entry.get("prerequisite", "")
            self.skill_prereqs.setdefault(skill, set()).add(prereq)
        logger.info(
            "ConstraintManager loaded %d prerequisite rules for %d skills",
            len(raw),
            len(self.skill_prereqs),
        )

        if courses_path:
            with open(courses_path) as f:
                self.courses_by_name = {c["name"]: c for c in json.load(f)}
        else:
            self.courses_by_name = {}

    def prerequisites_of_skill(self, skill: str) -> set[str]:
        """
        Returns the set of prerequisite skills for a given skill.

        Args:
            skill (str): Skill name to look up.
        Returns:
            set[str]: Set of prerequisite skills (empty if none).
        """
        return self.skill_prereqs.get(skill, set())

    def skills_taught_by(self, course_name: str) -> list[str]:
        """
        Returns the list of skills taught by a course.

        Args:
            course_name (str): Name of the course.
        Returns:
            list[str]: Skills taught by the course (empty if not found).
        """
        return self.courses_by_name.get(course_name, {}).get("teaches", [])

    def can_take(self, covered_skills: set[str], course: dict) -> bool:
        """
        Checks if a course can be taken given the currently covered skills.

        A course can be taken if all prerequisite skills of the skills it
        teaches are already covered (either by completed courses or by the
        course itself if it teaches multiple related skills).

        Args:
            covered_skills (set[str]): Skills already covered.
            course (dict): Course dictionary with 'teaches' key.
        Returns:
            bool: True if the course can be taken.
        """
        taught = set(course.get("teaches", []))
        for skill in taught:
            for prereq in self.skill_prereqs.get(skill, set()):
                if prereq not in taught and prereq not in covered_skills:
                    return False
        return True
