"""Local loop commands; task JSON is the boundary with an executor."""
import json
import sqlite3
from pathlib import Path

import typer

from flux3 import loops

app = typer.Typer(no_args_is_help=True)


def emit(fn):
    try:
        typer.echo(json.dumps(fn(), indent=2))
    except (ValueError, KeyError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command()
def start(name: str, run: Path, reference: str, triangle_budget: int,
          reviewer: str = 'internal', worker: str = 'internal'):
    """Create a run and print its first task."""
    emit(lambda: loops.task(loops.start(run, name, reference, triangle_budget,
                                        dict(reviewer=reviewer, worker=worker))))


@app.command()
def status(run: Path):
    """Show accepted references, history and pending cycles."""
    emit(lambda: loops.transact(run))


@app.command()
def next_task(run: Path):
    """Read the pending task without advancing it."""
    emit(lambda: loops.task(loops.transact(run)))


@app.command()
def complete(run: Path, task_id: str, output: Path):
    """Record one executor result from a JSON file and print the next task."""
    emit(lambda: loops.task(loops.transact(run, lambda s: loops.complete(
        s, task_id, json.loads(output.read_text())))))


@app.command()
def reloop(run: Path, cycle: str, count: int = 1):
    """Append passes of one named cycle without rerunning its siblings."""
    emit(lambda: loops.task(loops.transact(run, lambda s: loops.reloop(s, cycle, count))))
