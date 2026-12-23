"""Runs the new cmbagent (cmbagent_lg) for Denario's idea, method and results stages."""
import json
import os
import re
import shutil
import time
from contextlib import contextmanager
from dataclasses import fields
from pathlib import Path

import langchain_anthropic
from langchain_core.callbacks import BaseCallbackHandler

# Dollars per million tokens (input, output), used only for the running estimate.
PRICES = {"claude-sonnet-4-6": (3.0, 15.0)}


def check_model(name: str) -> str:
    """Reject Claude models that refuse the temperatures cmbagent_lg sets (4.7 and later)."""
    m = re.match(r"claude-[a-z]+-(\d+)(?:-(\d{1,2}))?(?!\d)", name)
    if m and (int(m[1]), int(m[2] or 0)) >= (4, 7):
        raise ValueError(f"{name} does not accept the temperatures cmbagent sets. "
                         "Use claude-sonnet-4-6 in cmbagent mode.")
    return name


@contextmanager
def _long_claude_replies():
    """cmbagent_lg sets no output limit, and older langchain-anthropic then stops at 1,024 tokens."""
    original = langchain_anthropic.ChatAnthropic

    class LongChatAnthropic(original):
        def __init__(self, **kwargs):
            kwargs.setdefault("max_tokens", 64000)
            kwargs.setdefault("streaming", True)
            super().__init__(**kwargs)

    langchain_anthropic.ChatAnthropic = LongChatAnthropic
    try:
        yield
    finally:
        langchain_anthropic.ChatAnthropic = original


class UsageMeter(BaseCallbackHandler):
    """Adds up tokens. Stops the run when the estimate passes DENARIO_MAX_COST dollars (default 5)."""
    raise_error = True

    def __init__(self):
        self.calls = self.tokens_in = self.tokens_out = 0
        self.cost, self.unpriced = 0.0, False
        self.limit = float(os.environ.get("DENARIO_MAX_COST", "5"))

    def on_llm_end(self, response, **kwargs):
        self.calls += 1
        for batch in response.generations:
            for g in batch:
                msg = getattr(g, "message", None)
                usage = getattr(msg, "usage_metadata", None) or {}
                meta = getattr(msg, "response_metadata", None) or {}
                name = meta.get("model_name") or meta.get("model") or ""
                t_in, t_out = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
                self.tokens_in += t_in
                self.tokens_out += t_out
                price = next((p for k, p in PRICES.items() if name.startswith(k)), None)
                if price is None:
                    self.unpriced = True
                else:
                    self.cost += (t_in * price[0] + t_out * price[1]) / 1e6
        if self.cost > self.limit:
            raise RuntimeError(f"Stopped: estimated cost passed ${self.limit:.2f}. "
                               "Raise DENARIO_MAX_COST to allow more.")

    def report(self):
        note = " (models without a known price are not included)" if self.unpriced else ""
        print(f"cmbagent: {self.calls} calls, {self.tokens_in} tokens in, "
              f"{self.tokens_out} out, about ${self.cost:.2f}{note}")


def run_cmbagent(task: str, work_dir: str | Path, *, engineer_model: str, researcher_model: str,
                 planner_model: str, plan_reviewer_model: str, evaluator_model: str,
                 formatter_model: str, agents: tuple[str, ...] = ("engineer", "researcher"),
                 max_steps: int = 6, restart_at_step: int = -1, **settings) -> tuple[str, list[str]]:
    """Plan and run `task`. Returns the final report and the paths of the plots.

    `settings` are passed on to cmbagent_lg's PlanContext.
    """
    from cmbagent_lg import PlanContext, deep_research_graph, save_final_plan
    from cmbagent_lg import graph as planning_graph
    from cmbagent_lg.context import DEFAULT_AVAILABLE_AGENTS
    from cmbagent_lg.planning.schemas import Plan

    team = [a for a in DEFAULT_AVAILABLE_AGENTS if a[0] in agents]
    if len(team) != len(set(agents)):
        raise ValueError(f"Unknown agents in {agents}. Available: engineer, researcher.")

    # Every role gets a model, so nothing falls back to cmbagent_lg's Gemini defaults.
    roles = {f.name: evaluator_model for f in fields(PlanContext) if f.name.endswith("_model")}
    roles.update(engineer_model=engineer_model, researcher_model=researcher_model,
                 planner_model=planner_model, adaptive_planner_model=planner_model,
                 plan_reviewer_model=plan_reviewer_model, formatter_model=formatter_model)
    for name in set(roles.values()):
        check_model(name)

    ctx = PlanContext(main_task=task, maximum_number_of_steps_in_plan=max_steps, num_rounds=1,
                      available_agents=team, **roles, **settings)
    meter = UsageMeter()
    config = {"callbacks": [meter], "recursion_limit": 500}
    work_dir = Path(work_dir).resolve()
    plan_file = work_dir / "planning" / "final_plan.json"
    checkpoint = work_dir / "logs" / "deep_research_run.json"

    try:
        with _long_claude_replies():
            if restart_at_step > 0:
                if not (plan_file.exists() and checkpoint.exists()):
                    raise FileNotFoundError(f"No earlier run to restart in {work_dir}")
                saved = json.loads(checkpoint.read_text())
                n = restart_at_step - 1
                if len(saved["outcomes"]) < n or not all(o["fulfilled"] for o in saved["outcomes"][:n]):
                    raise ValueError(f"Steps before {restart_at_step} have not all finished.")
                plan = Plan.model_validate(saved.get("plan") or json.loads(plan_file.read_text()))
                state = {"plan": plan, "step_index": restart_at_step,
                         "step_summaries": saved["step_summaries"][:n],
                         "step_outcomes": saved["outcomes"][:n]}
            else:
                # Keep an earlier run, but never mix its files with this one.
                if work_dir.exists() and any(work_dir.iterdir()):
                    old = work_dir.with_name(f"{work_dir.name}_{time.strftime('%Y%m%d_%H%M%S')}")
                    shutil.move(work_dir, old)
                    print(f"Earlier run moved to {old}")
                work_dir.mkdir(parents=True, exist_ok=True)
                plan = planning_graph.invoke({}, context=ctx, config=config)["current_plan"]
                save_final_plan(plan, str(work_dir))
                state = {"plan": plan}
            print(plan.format())
            result = deep_research_graph.invoke({**state, "work_dir": str(work_dir)},
                                                context=ctx, config=config)
    finally:
        meter.report()

    status = json.loads((work_dir / "logs" / "analysis_status.json").read_text())
    if status["status"] != "complete":
        raise RuntimeError(f"cmbagent stopped at step {status.get('halted_at_step')}: "
                           f"{status.get('reason')}. Nothing was saved to input_files. See {work_dir}")
    if not status["all_fulfilled"] or status.get("flagged_steps") or status.get("infeasible_steps"):
        print(f"WARNING: some steps failed, were changed or were flagged. Check {work_dir / 'logs'}")
    last = len(result["plan"].sub_tasks)
    report = work_dir / "reports" / f"step_{last}.md"
    if not report.exists():
        raise RuntimeError(f"The last step wrote no report. See {work_dir}")
    plots = [str(p) for p in sorted((work_dir / "data").rglob("*.png"))]
    return report.read_text(encoding="utf-8"), plots
