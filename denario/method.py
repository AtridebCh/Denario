from pathlib import Path

from .key_manager import KeyManager
from .prompts.method import method_planner_prompt, method_researcher_prompt
from .cmbagent_runner import run_cmbagent
from .utils import create_work_dir

class Method:
    """
    This class is used to develop a research project methodology based on the data of interest and the project idea.

    Args:
        work_dir: working directory.
    """

    def __init__(self,
                 research_idea: str,
                 keys: KeyManager,
                 work_dir: str | Path,
                 researcher_model = "gpt-4.1-2025-04-14",
                 planner_model = "gpt-4.1-2025-04-14",
                 plan_reviewer_model = "o3-mini",
                 orchestration_model = "gpt-4.1",
                 formatter_model = "o3-mini",
                ):
        
        self.researcher_model = researcher_model
        self.planner_model = planner_model
        self.plan_reviewer_model = plan_reviewer_model
        self.orchestration_model = orchestration_model
        self.formatter_model = formatter_model
        self.api_keys = keys

        self.method_dir = create_work_dir(work_dir, "method")

        # Set prompts
        self.planner_append_instructions = method_planner_prompt.format(research_idea=research_idea)
        self.researcher_append_instructions = method_researcher_prompt.format(research_idea=research_idea)

    def develop_method(self, data_description: str) -> str:
        """
        Develops the methods based on the data description.

        Args:
            data_description: description of the data and tools to be used.
        """

        report, _ = run_cmbagent(f"{data_description}\n\n{self.planner_append_instructions}",
                                 self.method_dir,
                                 agents=("researcher",),
                                 max_steps=4,
                                 max_n_attempts=4,
                                 researcher_append_instructions=self.researcher_append_instructions,
                                 researcher_model=self.researcher_model,
                                 evaluator_model=self.plan_reviewer_model,
                                 engineer_model=self.orchestration_model,
                                 planner_model=self.planner_model,
                                 plan_reviewer_model=self.plan_reviewer_model,
                                 formatter_model=self.formatter_model,
                                 claim_audit_enabled=False,  # there are no results to audit yet
                                 vlm_enabled=False,
                                 adaptive_planning=False)
        return report
