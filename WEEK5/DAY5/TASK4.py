import subprocess
import sys
from pathlib import Path


def main() -> int:
    project_dir = Path(__file__).resolve().parent
    commands = (
        [sys.executable, "-m", "coverage", "run", "--source=app", "-m", "pytest", "-q"],
        [sys.executable, "-m", "coverage", "report", "--fail-under=80"],
    )
    for command in commands:
        result = subprocess.run(command, cwd=project_dir, check=False)
        if result.returncode:
            return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())