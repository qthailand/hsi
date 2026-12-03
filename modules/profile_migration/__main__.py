"""Stand-alone tool: ``python -m modules.profile_migration [--apply]`` moves older calibration
files into the camera profiles (without ``--apply`` it only lists what it would move)."""
# Allow running this file directly (IDE 'run file', runfile): make the project importable.
if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "modules.profile_migration"
import argparse
import logging
from pathlib import Path


def main(argv=None):
    """Parse the arguments, list (or perform) the moves; returns the exit code."""
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default=str(root), help="project folder (default: this checkout)")
    parser.add_argument("--profiles", default=None, help="camera profiles folder (default: <project>/camera_profiles)")
    parser.add_argument("--apply", action="store_true", help="move the files (default: only list them)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from modules.configuration import ConfigStore

    from .core import migrate_project
    project = Path(args.project)
    store = ConfigStore(project / "config") if (project / "config" / "app.json").exists() else None
    moves = migrate_project(project, Path(args.profiles or project / "camera_profiles"), store,
                            dry_run=not args.apply)
    for move in moves:
        print(("" if args.apply else "would move: ") + str(move))
    print(f"{len(moves)} item(s) {'moved' if args.apply else 'to move (run with --apply)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
