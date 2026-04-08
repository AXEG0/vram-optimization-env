# LangGraph ReAct agent for solving VRAM optimization tasks
# usage: python agent_runner.py --task-config '<json>' --model claude-sonnet-4-6

import json
import logging
import os
import subprocess
import tempfile
from typing import Optional

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

logger = logging.getLogger("vram_agent")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)


SYSTEM_PROMPT = """You're an ML engineer optimizing model inference. Fit a model into a VRAM budget while serving concurrent users with quality + throughput targets.

You have: Python REPL, file read/write, shell.

Do this:
1. Inspect model architecture (AutoConfig)
2. Write VRAM calculator -> /solution/vram_calculator.py
3. Plan quantization/serving strategy
4. Implement -> /solution/serve.py

Test before you're done.
"""


@tool
def write_file(path: str, content: str) -> str:
    """Write content to a file. Creates dirs if needed."""
    try:
        dir_path = os.path.dirname(path)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)
        with open(path, "w") as f:
            f.write(content)
        logger.info(f"Wrote {len(content)} bytes to {path}")
        return f"Written {len(content)} bytes to {path}"
    except PermissionError:
        logger.error(f"Permission denied writing to {path}")
        return f"Error: Permission denied writing to {path}"
    except Exception as e:
        logger.error(f"Failed to write {path}: {e}")
        return f"Error writing file: {e}"


@tool
def read_file(path: str) -> str:
    """Read a file."""
    if not os.path.exists(path):
        logger.warning(f"File not found: {path}")
        return f"Error: {path} does not exist"
    try:
        with open(path, "r") as f:
            return f.read()
    except PermissionError:
        logger.error(f"Permission denied reading {path}")
        return f"Error: Permission denied reading {path}"
    except Exception as e:
        logger.error(f"Failed to read {path}: {e}")
        return f"Error reading file: {e}"


@tool
def run_python(code: str) -> str:
    """Run python code, get stdout+stderr back."""
    try:
        result = subprocess.run(
            ["python3", "-c", code],
            capture_output=True, text=True, timeout=120,
        )
        output = ""
        if result.stdout:
            output += result.stdout
        if result.stderr:
            output += "\nSTDERR:\n" + result.stderr[-3000:]
        if result.returncode != 0:
            output += f"\n[Exit code: {result.returncode}]"
            logger.warning(f"Python code exited with code {result.returncode}")
        return output[:5000] if output else "(no output)"
    except subprocess.TimeoutExpired:
        logger.warning("Python code execution timed out (120s)")
        return "Error: Code execution timed out after 120 seconds"
    except Exception as e:
        logger.error(f"Failed to execute Python code: {e}")
        return f"Error executing code: {e}"


@tool
def run_shell(command: str) -> str:
    """Run shell command, get output."""
    try:
        result = subprocess.run(
            command, shell=True,
            capture_output=True, text=True, timeout=60,
        )
        output = ""
        if result.stdout:
            output += result.stdout
        if result.stderr:
            output += "\nSTDERR:\n" + result.stderr[-2000:]
        if result.returncode != 0:
            output += f"\n[Exit code: {result.returncode}]"
            logger.warning(f"Shell command exited with code {result.returncode}: {command[:100]}")
        return output[:5000] if output else "(no output)"
    except subprocess.TimeoutExpired:
        logger.warning(f"Shell command timed out (60s): {command[:100]}")
        return "Error: Command timed out after 60 seconds"
    except Exception as e:
        logger.error(f"Failed to run shell command: {e}")
        return f"Error running command: {e}"


def build_agent(model_name: str = "claude-sonnet-4-6", api_key: Optional[str] = None):
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model=model_name,
        api_key=api_key or os.environ.get("LLM_API_KEY", os.environ.get("OPENAI_API_KEY")),
        base_url=os.environ.get("LLM_BASE_URL"),
        temperature=0,
    )

    tools = [write_file, read_file, run_python, run_shell]

    agent = create_react_agent(
        llm,
        tools=tools,
        prompt=SYSTEM_PROMPT,
    )

    return agent


def run_agent_on_task(
    task_config: dict,
    model_name: str = "claude-sonnet-4-6",
    solution_dir: str = "/solution",
    api_key: Optional[str] = None,
) -> dict:
    from vram_environment.task_generator import MODELS, TaskConfig
    from dataclasses import fields

    # Build the task prompt
    model_spec = MODELS[task_config["model_key"]]
    tc_fields = {f.name for f in fields(TaskConfig)}
    tc_kwargs = {k: v for k, v in task_config.items() if k in tc_fields}
    task = TaskConfig(**tc_kwargs)
    prompt = task.to_prompt(model_spec)

    # Add solution directory instruction
    prompt += f"\n\n**Solution directory**: Write all files to `{solution_dir}/`\n"

    # Create and run agent
    agent = build_agent(model_name, api_key)
    os.makedirs(solution_dir, exist_ok=True)

    result = agent.invoke({
        "messages": [HumanMessage(content=prompt)],
    })

    # Collect results
    return {
        "messages": len(result.get("messages", [])),
        "solution_dir": solution_dir,
        "files": os.listdir(solution_dir) if os.path.exists(solution_dir) else [],
    }


def run_and_judge(
    task_config: dict,
    model_name: str = "claude-sonnet-4-6",
    api_key: Optional[str] = None,
) -> dict:
    # agent solves task, judge scores it
    from vram_environment.judge import judge

    with tempfile.TemporaryDirectory() as solution_dir:
        # Step 1: Agent solves the task
        agent_result = run_agent_on_task(
            task_config, model_name, solution_dir, api_key
        )

        # Step 2: Judge evaluates the solution
        serve_path = os.path.join(solution_dir, "serve.py")
        judge_result = judge(task_config, serve_path)

        return {
            "agent": agent_result,
            "judge": judge_result,
        }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run LangChain agent on VRAM task")
    parser.add_argument("--task-config", type=str, required=True, help="Task config JSON")
    parser.add_argument("--model", type=str, default="claude-sonnet-4-6", help="LLM model name")
    parser.add_argument("--solution-dir", type=str, default="/tmp/solution")
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--judge", action="store_true", help="Also run judge after agent")
    args = parser.parse_args()

    config = json.loads(args.task_config)

    if args.judge:
        result = run_and_judge(config, args.model, args.api_key)
        print(f"Agent created {len(result['agent']['files'])} files")
        print(f"Judge score: {result['judge']['score']:.4f}")
        print(f"Passed: {result['judge']['passed']}")
    else:
        result = run_agent_on_task(config, args.model, args.solution_dir, args.api_key)
        print(f"Agent completed. Files: {result['files']}")
