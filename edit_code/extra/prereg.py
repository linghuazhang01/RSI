"""Pre-registration of Paper A's acceptance criteria (2026-12-03): the non-inferiority margin delta and the hash of the
editor prompt that defines the method (prompts.neutral), frozen in plan/prereg/paper_a.json BEFORE the method runs
N1-N3 start, and checked before each of them is launched and by final_compare.py.

    python -I edit_code/extra/prereg.py freeze      # once; refuses to overwrite (use --force only before N1)
    python -I edit_code/extra/prereg.py check       # exit 1 if the prompt text changed since the freeze
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "plan" / "prereg" / "paper_a.json"

CRITERIA = {
    "delta": 0.03,
    "reporting_set": "report_sets/heldout_math (S1, S2, S5); report_sets/ood_code + ood_instruction_following (S3)",
    "method_runs": "N1-N3: neutral prompt, 5 generations x 8 sessions each, incumbent after generation 5",
    "rescoring": "every final config scored 3 times in fresh evaluations; per-trace KL averaged over the repeats; "
                 "paired bootstrap over traces (5000 draws, 95%)",
    "S1-A": "every N below the best of B1-B4 / B4(c) (CI excludes 0) and below every B5(a) and B6 seed",
    "S1-B": "every N below Q_0 (CI excludes 0) and the upper CI bound of (KL_N - KL_B4c) / KL_B4c <= delta",
    "S1-S": "every N below the per-trace mean of the B5(a) seeds and of the B6 seeds (CI excludes 0)",
    "S1-G": "every N below the per-trace mean of the B5(b) (equal GPU-hour) seeds (CI excludes 0); otherwise every "
            "search comparison states the GPU-hour ratio",
    "S2": "every N at least 8% below Q_0; the N differ by at most 4% from each other; the original-prompt main run "
          "(generation 5) within the N range or within delta of their mean",
    "S3": "the method below Q_0 on both out-of-domain sets (Holm over the two)",
    "S4": "accuracy: per-set margin m = half the measured BF16 - Q_0 gap; W4 non-inferiority (lower CI > -m), W3 "
          "superiority (lower CI > 0); Holm over the sets; sample counts fixed from the week-1 noise measurement",
    "S5": "E4b (no archive) above every N by more than delta; otherwise descriptive",
    "S6": "second model: below its Q_0 (CI excludes 0) and S1-B against its own B4(c)",
}


def prompt_hash() -> dict:
    from edit_code import prompts as P
    neutral = json.dumps([P.SYSTEM_BODY, [list(x) for x in P.NEUTRAL_LINES], P.NEUTRAL_NOTE, P.ADDITIVE],
                         ensure_ascii=False)
    return {"prompts_py_sha256": hashlib.sha256((ROOT / "edit_code" / "prompts.py").read_bytes()).hexdigest(),
            "neutral_prompt_parts_sha256": hashlib.sha256(neutral.encode()).hexdigest()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["freeze", "check"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "freeze":
        if OUT.exists() and not a.force:
            raise SystemExit(f"{OUT} exists (frozen {json.loads(OUT.read_text()).get('frozen_at')}); not overwritten")
        try:
            head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                                  check=True).stdout.strip()
        except Exception:  # noqa: BLE001
            head = None
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps({"frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "git_head_at_freeze": head,
                                   **prompt_hash(), "criteria": CRITERIA}, indent=1, ensure_ascii=False) + "\n")
        print(f"[prereg] frozen -> {OUT} (commit it before N1 starts)")
        return
    if not OUT.exists():
        raise SystemExit(f"[prereg] {OUT} missing: run `prereg.py freeze` (and commit it) before the method runs")
    fz = json.loads(OUT.read_text())
    now = prompt_hash()
    if now["neutral_prompt_parts_sha256"] != fz["neutral_prompt_parts_sha256"]:
        print(f"[prereg] the editor prompt changed since the freeze ({fz['frozen_at']}): the method is no longer the "
              "pre-registered one")
        sys.exit(1)
    print(f"[prereg] ok: prompt unchanged since {fz['frozen_at']}; delta {fz['criteria']['delta']}")


if __name__ == "__main__":
    main()
