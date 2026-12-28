"""Turns results/<timestamp>/raw.jsonl into report.md beside it. Standard library only.
  python3 bench/report.py results/<timestamp>
"""
import json
import pathlib
import statistics
import sys


def spread(values):
    return statistics.median(values), min(values), max(values)


def best(spreads, higher):
    """The variants whose range over the rounds touches the range of the one with the best median."""
    top = (max if higher else min)(spreads.values())
    return {v for v, s in spreads.items() if s[1] <= top[2] and s[2] >= top[1]}


def table(rows, variants, columns):
    """columns: (title, value of a row, decimals, higher is better)"""
    cells = {v: [] for v in variants}
    for _, value, decimals, higher in columns:
        spreads = {v: spread([value(r) for r in rows if r["variant"] == v]) for v in variants}
        good = best(spreads, higher)
        for v, (mid, low, high) in spreads.items():
            mark = "**" if v in good else ""
            cells[v].append(f"{mark}{mid:.{decimals}f}{mark} ({low:.{decimals}f}–{high:.{decimals}f})")
    head = ["variante", *(c[0] for c in columns)]
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join([v, *cells[v]]) + " |" for v in variants)])


def ms(name, q="p50"):
    return lambda r: r[name + "_us"][q] / 1000


def render(rows, run):
    variants, conf = sorted({r["variant"] for r in rows}), run["config"]
    out = ["# Resultados", ""]
    if run["quick"]:
        out += ["**Corrida curta: não serve para conclusões.**", ""]
    errors = sum(r["errors"] for r in rows)
    if errors:
        out += [f"**ERROS: {errors} pedidos falharam. Estes números não são válidos.**", ""]
    lost = statistics.median(r.get("stolen_cpus", 0) for r in rows)
    stolen = f", e o hipervisor ficou com {lost:.1f} CPUs (mediana)" if lost >= 0.05 else ""
    passes = ", ".join(f"{n} com {c} cliente{'s' * (c != '1')}" for c, n in conf["passes"].items())
    out += [f"{run['rounds']} rondas; {conf['first_warmup_s']} s de aquecimento no primeiro cenário e {conf['warmup_s']} s nos outros. Em cada ronda são medidas "
            f"passagens inteiras pelo corpus ({passes}), as mesmas páginas na mesma ordem para todas as variantes. "
            f"Serviço nos CPUs {conf['service_cpus']}, carga nos CPUs {conf['loadgen_cpus']}, {conf['memory']} de memória, "
            + ", ".join(f"{k}={v}" for k, v in conf["env"].items()) + ".",
            f"{run['cpu']}, kernel {run['kernel']}, carga da máquina antes de começar {run['load_before']:.1f}. Fora do serviço, a máquina usou até "
            f"{max(r['other_cpus'] for r in rows):.1f} CPUs durante uma medição (mediana {statistics.median(r['other_cpus'] for r in rows):.1f}; inclui o gerador de carga)"
            f"{stolen}.", "",
            "Cada célula é a mediana das rondas (mínimo–máximo). A negrito: o melhor e todos os que empatam com ele, isto é, cujos intervalos se tocam.", ""]
    for n in sorted({r["clients"] for r in rows}):
        some = [r for r in rows if r["clients"] == n]
        out += [f"## {n} cliente{'s' * (n > 1)}", "", table(some, variants, [
            ("páginas/s", lambda r: r["rps"], 2, True), ("p50 ms", lambda r: r["p50_ms"], 0, False), ("p95 ms", lambda r: r["p95_ms"], 0, False),
            ("p99 ms", lambda r: r["p99_ms"], 0, False), ("memória anónima, máx. MB", lambda r: r["top_anon_mb"], 0, False)]), "",
            "Só o código de cada linguagem, em ms por página (mediana), sem o ONNX Runtime nem o HTTP:", "", table(some, variants, [
                ("total próprio", ms("own"), 1, False), ("PNG", ms("decode"), 1, False), ("preparação", ms("pre"), 1, False),
                ("leitura CTC e JSON", ms("post"), 1, False), ("ONNX Runtime", ms("infer"), 0, False)]), ""]
    # One row per container: startup and rest are the same in all of its rows, and the peak only grows.
    top = [r for r in rows if r["clients"] == max(r["clients"] for r in rows)]
    size = {v: int(run["images"][v][1]) / 2**20 for v in variants}
    out += ["## Arranque e repouso", "", table(top, variants, [
        ("arranque até /health, ms", lambda r: r["startup_ms"], 0, False), ("memória anónima em repouso, MB", lambda r: r["idle_anon_mb"], 0, False),
        ("pico do contentor com ficheiros, MB", lambda r: r["peak_mb"], 0, False),
        ("imagem Docker, MB", lambda r: size[r["variant"]], 0, False)]), "",
            "A memória anónima é a que o processo pede para si. O pico do contentor soma as páginas de ficheiros em cache: modelos, bibliotecas, cache AOT da JVM.", ""]
    return "\n".join(out)


if __name__ == "__main__":
    folder = pathlib.Path(sys.argv[1])
    text = render([json.loads(line) for line in open(folder / "raw.jsonl")], json.loads((folder / "run.json").read_text()))
    (folder / "report.md").write_text(text, encoding="utf-8")
    print(text)
