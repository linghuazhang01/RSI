"""Grader preflight (audit-02 #1): run the math grader on fixed gold cases with the interpreter that will grade, before
any server starts. Prints the grader identity (versions of math_verify, latex2sympy2_extended, antlr4, sympy) and exits
non-zero if an import fails or any case disagrees with its expected score.

    python -I fw01/grader_check.py            # exit 0 = grader ready
"""
import importlib.metadata as md
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

# (model output, reference, expected score with fw01.gen.grade, i.e. strip_thinking + grade_math)
CASES = [
    ("<think>try 1/3</think>The answer is \\boxed{\\frac{1}{2}}.", "1/2", 1),
    ("<think>x</think>The answer is 0.5.", "\\frac{1}{2}", 1),          # the legacy pre-extraction cut this to 0
    ("<think>x</think>The answer is $1.5$.", "3/2", 1),
    ("<think>x</think>So \\boxed{2\\sqrt{2}}", "\\sqrt{8}", 1),
    ("<think>x</think>\\boxed{(1, 3]}", "(1,3]", 1),
    ("<think>x</think>The solutions are \\boxed{2, 3}", ["2", "3"], 1),
    ("<think>x</think>\\boxed{7}", "8", 0),
    ("<think>the answer is \\boxed{5} maybe", "5", 0),                    # cut inside thinking: no final answer
    ("<think>x</think>", "5", 0),                                          # nothing after thinking
    ("<think>x</think>Final answer: 12", "12", 1),
    ("<think>x</think>\\boxed{-4}", "4", 0),
]


def identity() -> dict:
    out = {}
    for pkg in ("math-verify", "latex2sympy2_extended", "antlr4-python3-runtime", "sympy"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            out[pkg] = None
    return out


def main() -> int:
    ident = identity()
    bad = [k for k, v in ident.items() if v is None]
    try:
        sys.path.insert(0, str(ROOT))
        from fw01.gen import grade, grader_version
        ident["grader"] = grader_version()
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": f"import: {type(e).__name__}: {e}", **ident}))
        return 1
    fails = []
    for text, ref, want in CASES:
        got = grade(text, ref)
        if got != want:
            fails.append({"text": text, "ref": ref, "want": want, "got": got})
    ok = not bad and not fails
    print(json.dumps({"ok": ok, "missing": bad, "fails": fails, "n_cases": len(CASES), **ident}, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
