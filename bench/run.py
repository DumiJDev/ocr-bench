"""Measures the variants one at a time, in an order that rotates every round.

Writes results/<timestamp>/raw.jsonl, a line per round, variant and client count. Standard library only.
  python3 bench/run.py            the full run of bench/config.json
  python3 bench/run.py --quick    about a minute, to try the runner; never for the report
  python3 bench/run.py --bare DIR on a machine without Docker: DIR as tools/export.sh leaves it
"""
import argparse
import contextlib
import datetime
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
NET, SUBNET, IP = "ocr-bench-run", "172.31.250.0/24", "172.31.250.10"
REVISION = "a04fa100e778192aa54d040a983983c6d3ee4ce5"
MODELS = pathlib.Path(os.environ.get("MODELS", pathlib.Path.home() / f".cache/huggingface/hub/models--datalab-to--indra-ocr/snapshots/{REVISION}"))


def docker(*args):
    r = subprocess.run(["docker", *args], capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"docker {args[0]}: {r.stderr.strip()}")
    return r.stdout.strip()


class Memory(threading.Thread):
    """Samples a service's cgroup. anon is what the process itself holds; current and peak add file pages."""

    def __init__(self, cgroup):
        super().__init__(daemon=True)
        self.dir, self.top, self.stopped = cgroup, 0, threading.Event()

    def anon(self):
        with open(self.dir / "memory.stat") as f:
            return next(int(line.split()[1]) for line in f if line.startswith("anon "))

    def cpu(self):
        with open(self.dir / "cpu.stat") as f:
            return next(int(line.split()[1]) for line in f if line.startswith("usage_usec ")) / 1e6

    def read(self, name):
        return int((self.dir / name).read_text())

    def run(self):
        while not self.stopped.wait(0.1):
            self.top = max(self.top, self.anon())


def answered(url, check):
    """The time of the first answer of /health. check() says why the service ended, if it has."""
    checked = time.time()
    while True:
        try:
            with urllib.request.urlopen(url + "/health", timeout=1) as r:
                if r.status == 200:
                    return time.time()
        except OSError:
            pass
        # Asking takes about as long as a fast start, so only now and then.
        if time.time() - checked > 2:
            if (why := check()) is not None:
                sys.exit(why or "the service ended")
            checked = time.time()
        time.sleep(0.001)


class Docker:
    """Each service in its own container, on a network that leads nowhere."""
    url = f"http://{IP}:8080"

    def prepare(self, variants):
        if subprocess.run(["docker", "network", "inspect", NET], capture_output=True).returncode:
            docker("network", "create", "--internal", "--subnet", SUBNET, NET)
        return {v: docker("image", "inspect", "-f", "{{.Id}} {{.Size}}", f"ocr-bench/{v}").split() for v in variants}

    def verified(self, variant, conf):
        return subprocess.run([ROOT / "tools/check.sh", variant]).returncode == 0

    @contextlib.contextmanager
    def service(self, variant, conf):
        """Yields the start-up time in ms and the cgroup."""
        models = [a for f in ("det.onnx", "rec.onnx", "meta.json") for a in ("-v", f"{(MODELS / f).resolve()}:/models/{f}:ro")]
        env = [a for k, v in conf["env"].items() for a in ("-e", f"{k}={v}")]
        c = docker("run", "-d", "--init", "--network", NET, "--ip", IP, "--cpuset-cpus", conf["service_cpus"], "--memory", conf["memory"],
                   "--memory-swap", conf["memory"], *models, *env, f"ocr-bench/{variant}")
        try:
            now = answered(self.url, lambda: None if docker("inspect", "-f", "{{.State.Running}}", c) == "true" else docker("logs", c))
            at = docker("inspect", "-f", "{{.State.StartedAt}}", c)
            begun = datetime.datetime.fromisoformat(at[:26].rstrip("Z") + "+00:00").timestamp()
            hits = list(pathlib.Path("/sys/fs/cgroup").glob(f"**/*{c}*/memory.current"))
            if not hits:
                sys.exit("the container's cgroup is not visible from here")
            yield (now - begun) * 1000, hits[0].parent
        finally:
            docker("rm", "-f", c)

    def loadgen(self, conf, args):
        return docker("run", "--rm", "--network", NET, "--cpuset-cpus", conf["loadgen_cpus"], "-v", f"{ROOT / 'corpus'}:/corpus:ro",
                      "ocr-bench/loadgen", "-url", self.url, *args)


class Bare:
    """Each service in its own systemd scope of this user, with the same limits, listening on loopback only."""

    def __init__(self, folder, port=18480):
        self.dir, self.port, self.url = pathlib.Path(folder).resolve(), port, f"http://127.0.0.1:{port}"

    def prepare(self, variants):
        def size(v):
            return sum(f.stat().st_size for d in (self.dir / v, self.dir / "ort") for f in d.rglob("*") if f.is_file() and not f.is_symlink())
        return {v: ["bare", size(v)] for v in variants}

    def verified(self, variant, conf):
        with self.service(variant, conf):
            return subprocess.run([sys.executable, ROOT / "tools/verify.py", "--url", self.url, "--strict-errors"]).returncode == 0

    @contextlib.contextmanager
    def service(self, variant, conf):
        env = {**os.environ, **conf["env"], "HOST": "127.0.0.1", "PORT": str(self.port), "MODEL_DIR": str(MODELS), "ORT_DISABLE_TELEMETRY": "1", "MALLOC_ARENA_MAX": "2"}
        with tempfile.TemporaryDirectory() as tmp, open(f"{tmp}/log", "w+") as log:
            p = subprocess.Popen(["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={conf['memory'].upper()}", "-p", "MemorySwapMax=0",
                                  "taskset", "-c", conf["service_cpus"], "sh", "-c", 'date +%s%N > "$0"; exec "$1"', f"{tmp}/begun", self.dir / variant / "run"],
                                 env=env, stdout=log, stderr=log)
            try:
                now = answered(self.url, lambda: None if p.poll() is None else pathlib.Path(log.name).read_text())
                begun = int(pathlib.Path(tmp, "begun").read_text()) / 1e9
                group = pathlib.Path(f"/proc/{p.pid}/cgroup").read_text().strip().split("::")[1]
                yield (now - begun) * 1000, pathlib.Path("/sys/fs/cgroup" + group)
            finally:
                p.terminate()
                try:
                    p.wait(10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()

    def loadgen(self, conf, args):
        r = subprocess.run(["taskset", "-c", conf["loadgen_cpus"], self.dir / "loadgen", "-corpus", ROOT / "corpus", "-url", self.url, *args], capture_output=True, text=True)
        if r.returncode:
            sys.exit(r.stderr)
        return r.stdout


def busy():
    """Seconds of CPU time the whole machine has used, and those a hypervisor gave to others.

    Some hosts take time without declaring it as steal. It shows as time the kernel cannot account for.
    """
    with open("/proc/stat") as f:
        user, nice, system, idle, wait, irq, soft, _, *_ = map(int, f.readline().split()[1:])
    tick = os.sysconf("SC_CLK_TCK")
    used = (user + nice + system + irq + soft) / tick
    return used, os.cpu_count() * time.monotonic() - used - (idle + wait) / tick


def measure(host, variant, clients, conf, seed):
    """One fresh process, all client counts in turn."""
    with host.service(variant, conf) as (startup, cgroup):
        time.sleep(1)
        memory = Memory(cgroup)
        idle = memory.anon()
        memory.start()
        for i, n in enumerate(clients):
            memory.top = 0
            before = time.time(), *busy(), memory.cpu()
            warm = conf["first_warmup_s"] if i == 0 else conf["warmup_s"]
            out = host.loadgen(conf, ["-c", str(n), "-warmup", f"{warm}s", "-passes", str(conf["passes"][str(n)]), "-seed", str(seed)])
            seconds, all_cpu, stolen, own_cpu = (y - x for x, y in zip(before, (time.time(), *busy(), memory.cpu())))
            yield {"variant": variant, "clients": n, "startup_ms": round(startup, 1), "idle_anon_mb": round(idle / 2**20, 1),
                   "top_anon_mb": round(memory.top / 2**20, 1), "peak_mb": round(memory.read("memory.peak") / 2**20, 1),
                   "stolen_cpus": round(max(0, stolen) / seconds, 2),
                   "other_cpus": round(max(0, all_cpu - own_cpu) / seconds, 2), "own_cpu_s": round(own_cpu, 2), **json.loads(out)}
        memory.stopped.set()
        memory.join()


def main():
    conf = json.loads((ROOT / "bench/config.json").read_text())
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--variants", nargs="+", default=conf["variants"])
    ap.add_argument("--rounds", type=int)
    ap.add_argument("--clients", type=int, nargs="+")
    ap.add_argument("--skip-verify", action="store_true", help="for tuning only")
    ap.add_argument("--loadgen-cpus", help="on a machine with fewer CPUs than bench/config.json expects")
    ap.add_argument("--bare", metavar="DIR", help="without Docker")
    a = ap.parse_args()
    host = Bare(a.bare) if a.bare else Docker()
    if a.bare:
        conf.update(conf["bare"])
    if a.quick:
        conf.update(rounds=1, clients=[4], first_warmup_s=5, passes={k: 1 for k in conf["passes"]})
    conf["loadgen_cpus"] = a.loadgen_cpus or conf["loadgen_cpus"]
    rounds, clients = a.rounds or conf["rounds"], a.clients or conf["clients"]

    load = os.getloadavg()[0]  # before the verification, which is a load of its own
    if load > 1:
        print(f"WARNING: the machine is busy (load {load:.1f}); times will be noisy", file=sys.stderr)
    variants = a.variants
    if not a.skip_verify:
        ok = [v for v in variants if host.verified(v, conf)]
        for v in set(variants) - set(ok):
            print(f"REFUSED {v}: its answers differ from the reference", file=sys.stderr)
        variants = ok
        time.sleep(0 if a.quick else 20)

    images = host.prepare(variants)
    out = ROOT / "results" / datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    cpu = next(line.split(":")[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name"))
    (out / "run.json").write_text(json.dumps({"quick": a.quick, "rounds": rounds, "config": conf, "load_before": load, "cpu": cpu,
                                              "kernel": os.uname().release, "images": images}, indent=1))
    with open(out / "raw.jsonl", "w") as f:
        for r in range(rounds):
            for v in variants[r % len(variants):] + variants[:r % len(variants)]:
                for row in measure(host, v, clients, conf, r + 1):
                    f.write(json.dumps({"round": r, **row}) + "\n")
                    f.flush()
                    print(f"round {r} {v:12} c={row['clients']} {row['rps']:6.2f} pages/s  p50 {row['p50_ms']:7.1f}  p95 {row['p95_ms']:7.1f} ms  "
                          f"own {row['own_us']['p50'] / 1000:5.1f}  (decode {row['decode_us']['p50'] / 1000:4.1f} pre {row['pre_us']['p50'] / 1000:4.1f} "
                          f"post {row['post_us']['p50'] / 1000:4.1f})  anon {row['idle_anon_mb']:5.0f} -> {row['top_anon_mb']:5.0f} MB  start {row['startup_ms']:5.0f} ms  errors {row['errors']}  other CPUs {row['other_cpus']}  stolen {row['stolen_cpus']}", flush=True)
    print(out)


if __name__ == "__main__":
    main()
