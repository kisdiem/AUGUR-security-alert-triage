"""Run the published v105 investigation-queue checks with the current Python."""

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def main():
    for directory, title in (
        ("appendix_prefix", "Appendix A.1: history-window and single-alert evidence"),
        ("appendix_a3", "Appendix A.3: AIT queue changes"),
        ("appendix_shifts", "Appendix A.3: first feasible eight-hour shift"),
        ("appendix_transfer_replay", "Appendices A.2 and A.4: Vista and transfer queues"),
        ("cross_source_audit", "Cross-environment alert scores and session queues"),
    ):
        print(title, flush=True)
        subprocess.run([sys.executable, "-B", str(ROOT / directory / "reproduce.py")], check=True)


if __name__ == "__main__":
    main()
