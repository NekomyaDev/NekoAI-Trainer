"""CLI entrypoint implementing the commands described in the plan."""
from __future__ import annotations

from pathlib import Path
from typing import Optional
import json
import shutil
import sys

import typer
from rich.console import Console

from ..config.loader import load_config
from ..core.engine import Engine
from ..experiments.registry import RunRegistry
from ..logging.json_logger import JsonLogger
from ..reports.run_summary import RunSummaryBuilder
from ..sandbox.manager import SandboxManager, SandboxMode
from ..utils.ids import generate_run_id

app = typer.Typer(help="NEKO Trainer reference CLI")
console = Console()
SANDBOX_ROOT = Path(".neko_sandbox")


def _resolve_mode(mode: str) -> SandboxMode:
    try:
        return SandboxMode(mode)
    except ValueError as exc:
        raise typer.BadParameter("Mode must be clean, persistent or layered") from exc


@app.command()
def train(
    config_path: Path = typer.Option(..., exists=True, readable=True),
    model_type: str = typer.Option("sdxl", help="Model family"),
    sandbox_mode: str = typer.Option("persistent", "--mode"),
    vram_profile: Optional[Path] = typer.Option(None, exists=True, readable=True),
    pattern_path: Optional[Path] = typer.Option(None, exists=True, readable=True),
    gpu_vram_gb: Optional[int] = typer.Option(None, help="GPU memory in GB"),
):
    """Execute a simulated training run inside the sandbox."""

    mode = _resolve_mode(sandbox_mode)
    sandbox = SandboxManager(SANDBOX_ROOT)
    layout = sandbox.ensure(mode)
    config = load_config(
        model_type=model_type,
        user_config_path=config_path,
        vram_profile_path=vram_profile,
        pattern_path=pattern_path,
        gpu_vram_gb=gpu_vram_gb,
    )
    run_id = generate_run_id()
    registry = RunRegistry(layout.root)
    logger = JsonLogger(run_id, layout.root)
    registry.register(run_id, {"config_path": str(config_path), "model_type": model_type})
    console.print(f"[bold green]Starting run[/] {run_id} in {mode.value} sandbox...")
    engine = Engine(config, logger)
    steps = config["train"].get("epochs", 1)
    report = engine.run(steps=steps)
    summary = RunSummaryBuilder(run_id, layout.root).build(report, config)
    logger.close()
    console.print(f"[bold cyan]Run complete[/]: summary written to logs/{run_id}/run_summary.json")
    return summary


@app.command()
def traindry(
    config_path: Path = typer.Option(..., exists=True, readable=True),
    model_type: str = typer.Option("sdxl"),
):
    """Preview the merged configuration without launching the engine."""

    config = load_config(model_type=model_type, user_config_path=config_path)
    console.print_json(data=config)


@app.command()
def resume(run_id: str = typer.Argument(...)):
    """Inspect metadata for a previous run."""

    registry = RunRegistry(SANDBOX_ROOT)
    info = registry.get(run_id)
    if not info:
        raise typer.BadParameter(f"Unknown run_id: {run_id}")
    console.print_json(data=info)


@app.command()
def prepare_cache():
    """Placeholder for cache preparation logic."""

    sandbox = SandboxManager(SANDBOX_ROOT)
    layout = sandbox.ensure(SandboxMode.PERSISTENT)
    console.print(f"Cache prepared at {layout.cache}")


@app.command()
def diagnose():
    """Host-side diagnostics command."""

    console.print("Performing diagnostics...")
    console.print(f"Python executable: {sys.executable}")
    console.print(f"Sandbox root: {SANDBOX_ROOT.resolve()}")


@app.command()
def profile():
    """Host-side profiler stub."""

    console.print("Collecting VRAM profile... (stub)")


@app.command()
def installdry():
    """Preview installation steps for sandbox dependencies."""

    console.print("pip install --target=.neko_sandbox/lib ...")


@app.command()
def report(run_id: str):
    """Show the run summary JSON if it exists."""

    path = SANDBOX_ROOT / "logs" / run_id / "run_summary.json"
    if not path.exists():
        raise typer.BadParameter(f"Run summary not found: {path}")
    console.print_json(data=json.loads(path.read_text(encoding="utf-8")))


@app.command()
def eval(run_id: str):
    """Evaluate run artifacts (stub)."""

    console.print(f"Evaluating run {run_id} (stub)")


@app.command()
def sandboxmake(mode: str = typer.Argument("persistent")):
    """Manually create a sandbox."""

    sandbox = SandboxManager(SANDBOX_ROOT)
    layout = sandbox.ensure(_resolve_mode(mode))
    console.print(f"Sandbox ready at {layout.root}")


@app.command()
def sandboxclean():
    """Remove sandbox directories."""

    if not SANDBOX_ROOT.exists():
        console.print("Sandbox already clean")
        return
    shutil.rmtree(SANDBOX_ROOT)
    console.print("Sandbox cleaned")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
