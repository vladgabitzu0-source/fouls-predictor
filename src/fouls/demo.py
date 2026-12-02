from __future__ import annotations

from pathlib import Path

from fouls import evaluation, synth

DEMO_DB = "demo.db"
SUMMARY_SECTIONS = ("Coefficients", "Log-loss and Brier by model", "M2 minus B1")


def remove_db(path: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        Path(str(path) + suffix).unlink(missing_ok=True)


def split_sections(lines: list[str]) -> tuple[list[str], dict[str, list[str]]]:
    head: list[str] = []
    sections: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in lines:
        if line.startswith("### "):
            current = sections.setdefault(line[4:], [])
        elif current is None:
            head.append(line)
        else:
            current.append(line)
    return head, sections


def generating_values_line(params: synth.SynthParams) -> str:
    values = synth.true_coefficients(params)
    return "Generating values (log scale): " + ", ".join(f"{name} {value:+.3f}" for name, value in values.items()) + f"; dispersion alpha {params.alpha:g}."


def summary_lines(report: list[str], params: synth.SynthParams) -> list[str]:
    head, sections = split_sections(report)
    out = [line for line in head if line]
    for title, body in sections.items():
        if not title.startswith(SUMMARY_SECTIONS):
            continue
        out += ["", f"### {title}", *body]
        if title.startswith("Coefficients"):
            out += [generating_values_line(params), ""]
    return out


def run_demo(data_dir: Path, params: synth.SynthParams) -> int:
    path = data_dir / DEMO_DB
    path.parent.mkdir(parents=True, exist_ok=True)
    remove_db(path)
    totals = synth.generate(path, params)
    print(
        f"Synthetic league written to {path}: seasons {', '.join(str(s) for s in params.seasons)}, "
        + "; ".join(f"{name}: {value}" for name, value in totals.items())
    )
    report = evaluation.run(path, (params.league_id,), params.seasons[-1])
    print(chr(10).join(summary_lines(report, params)))
    return 0
