"""E2B Firecracker microVM backend for deterministic Cachegrind profiling.

Loads ``E2B_API_KEY`` from the environment or a local ``.env`` file (never
printing, logging, or transmitting the secret into the sandbox), boots an
x86_64 E2B sandbox, ensures ``valgrind`` is available, runs Cachegrind
``--branch-sim=yes``, and always tears down the sandbox on close.
"""

from __future__ import annotations

import json
import os
import shlex
import statistics
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from detperf.cost import (
    DEFAULT_WEIGHTS,
    CachegrindCounters,
    CostBreakdown,
    CostWeights,
    HotspotEntry,
    cv_pct,
    max_min_ratio,
    parse_cachegrind_text,
    parse_cg_annotate,
    sum_counters,
)
from detperf.runner import (
    CachegrindRunner,
    ExecutionTarget,
    PlainRunResult,
    ProfileResult,
    RunnerError,
)


def load_e2b_api_key(env_path: Optional[Path | str] = None) -> str:
    """Load ``E2B_API_KEY`` from ``env_path`` or the process environment.

    Never prints or logs the key value.
    """
    if env_path is None:
        env_val = os.environ.get("E2B_API_KEY", "").strip()
        if env_val:
            return env_val
        raise ValueError(
            "E2B_API_KEY is not set in environment and no env_path was provided."
        )

    path = Path(env_path)
    if not path.is_file():
        raise FileNotFoundError(f"E2B env file not found: {path}")

    key: Optional[str] = None
    with path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "E2B_API_KEY":
                val = v.strip()
                if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                    val = val[1:-1]
                key = val
                break

    if not key:
        raise ValueError(f"E2B_API_KEY not set or empty in {path}")
    return key


def redact_secret(text: str, secret: Optional[str]) -> str:
    """Scrub any accidental occurrence of a secret token from text."""
    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text


_REMOTE_PROFILE_HELPER = r'''
import json, pathlib, platform, shutil, subprocess, sys, time

spec = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
workdir = pathlib.Path(spec["workdir"])
base_cmd = spec["base_cmd"]
cases = spec["cases"]
repeats = int(spec["repeats"])
timeout = float(spec["timeout"])
collect_hotspots = bool(spec["collect_hotspots"])
disable_aslr = bool(spec["disable_aslr"])
extra_vg = list(spec.get("extra_valgrind_args", []))
env = dict(spec.get("env") or {})

import os
run_env = os.environ.copy()
run_env.update(env)

aslr_prefix = []
if disable_aslr:
    setarch = shutil.which("setarch")
    if setarch:
        probe = subprocess.run([setarch, platform.machine(), "-R", "true"], capture_output=True)
        if probe.returncode == 0:
            aslr_prefix = [setarch, platform.machine(), "-R"]

runs = []
first_stdout = ""
first_stderr = ""
exit_code = 0
annotate_text = ""

for rep in range(repeats):
    cg_texts = []
    rep_wall_ms = 0.0
    for idx, case in enumerate(cases):
        cg_out = workdir / f"cg_r{rep}_c{idx}.out"
        default_cache_flags = [
            f for f in ("--I1=32768,8,64", "--D1=32768,8,64", "--LL=8388608,16,64")
            if not any(a.startswith(f.split("=", 1)[0] + "=") for a in extra_vg)
        ]
        cmd = [
            *aslr_prefix,
            "valgrind",
            "--tool=cachegrind",
            "--cache-sim=yes",
            "--branch-sim=yes",
            *default_cache_flags,
            *extra_vg,
            f"--cachegrind-out-file={cg_out}",
            *base_cmd,
            *case["extra_args"],
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            input=case["stdin"],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=run_env,
        )
        rep_wall_ms += (time.perf_counter() - t0) * 1000.0
        if rep == 0 and idx == 0:
            first_stdout = proc.stdout
            first_stderr = proc.stderr
        if proc.returncode != 0 and exit_code == 0:
            exit_code = proc.returncode
        if not cg_out.is_file():
            print(json.dumps({"error": f"Missing cachegrind file (rc={proc.returncode}): {proc.stderr[:400]}"}))
            sys.exit(2)
        cg_texts.append(cg_out.read_text(encoding="utf-8", errors="replace"))
        if collect_hotspots and rep == 0 and idx == 0:
            cg_ann = shutil.which("cg_annotate")
            if cg_ann:
                ann = subprocess.run([cg_ann, "--auto=no", str(cg_out)], capture_output=True, text=True, timeout=30)
                if ann.returncode == 0:
                    annotate_text = ann.stdout
    runs.append({"cg_texts": cg_texts, "wall_ms": rep_wall_ms})

result = {
    "runs": runs,
    "exit_code": exit_code,
    "stdout": first_stdout,
    "stderr": first_stderr,
    "annotate_text": annotate_text,
    "aslr_disabled": bool(aslr_prefix),
    "arch": platform.machine(),
}
pathlib.Path(sys.argv[2]).write_text(json.dumps(result), encoding="utf-8")
'''

_REMOTE_PLAIN_HELPER = r'''
import json, os, pathlib, subprocess, sys, time

spec = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
cmd = spec["cmd"]
stdin_text = spec["stdin"]
timeout = float(spec["timeout"])
run_env = os.environ.copy()
run_env.update(spec.get("env") or {})

t0 = time.perf_counter()
try:
    proc = subprocess.run(
        cmd,
        input=stdin_text,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=run_env,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    out = {
        "exit_code": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "wall_ms": elapsed_ms,
        "timed_out": False,
    }
except subprocess.TimeoutExpired as exc:
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    stdout = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
    stderr = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
    out = {
        "exit_code": 124,
        "stdout": stdout,
        "stderr": stderr,
        "wall_ms": elapsed_ms,
        "timed_out": True,
    }
pathlib.Path(sys.argv[2]).write_text(json.dumps(out), encoding="utf-8")
'''


class E2BCachegrindRunner(CachegrindRunner):
    """Run deterministic Cachegrind Cost_det inside an E2B x86_64 Firecracker microVM."""

    backend_name = "e2b"

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        env_path: Optional[Path | str] = None,
        template: Optional[str] = None,
        sandbox_timeout: int = 300,
        cpu_count: Optional[int] = None,
        memory_mb: Optional[int] = None,
        disable_aslr: bool = True,
        extra_valgrind_args: Optional[Sequence[str]] = None,
        auto_install_valgrind: bool = True,
    ) -> None:
        self._api_key = api_key if api_key is not None else load_e2b_api_key(env_path)
        self.template = template
        self.sandbox_timeout = sandbox_timeout
        self.cpu_count = cpu_count
        self.memory_mb = memory_mb
        self.disable_aslr = disable_aslr
        self.extra_valgrind_args = list(extra_valgrind_args or [])
        self.auto_install_valgrind = auto_install_valgrind

        self._sbx: Any = None
        self._sandbox_id: str = ""
        self._valgrind_version: str = ""
        self._remote_arch: str = ""
        self._boot_seconds: float = 0.0
        self._compiled_cache: Dict[str, str] = {}

    @property
    def sandbox_id(self) -> str:
        return self._sandbox_id

    @property
    def valgrind_version(self) -> str:
        return self._valgrind_version

    def _run_cmd(self, command: str, timeout: float = 120.0) -> tuple[int, str, str]:
        try:
            res = self._sbx.commands.run(command, timeout=timeout)
            return (
                int(res.exit_code),
                redact_secret(res.stdout or "", self._api_key),
                redact_secret(res.stderr or "", self._api_key),
            )
        except Exception as exc:
            exit_code = int(getattr(exc, "exit_code", 1))
            stdout = redact_secret(str(getattr(exc, "stdout", "") or ""), self._api_key)
            stderr = redact_secret(str(getattr(exc, "stderr", "") or str(exc)), self._api_key)
            return exit_code, stdout, stderr

    def _ensure_sandbox(self) -> None:
        if self._sbx is not None:
            return
        try:
            from e2b_code_interpreter import Sandbox
        except ImportError:
            try:
                from e2b import Sandbox  # type: ignore[no-redef]
            except ImportError as exc:
                raise RunnerError(
                    "The E2B SDK is not installed. Install with `pip install 'detperf[e2b]'`."
                ) from exc

        create_kwargs: Dict[str, Any] = {
            "api_key": self._api_key,
            "timeout": self.sandbox_timeout,
        }
        if self.template:
            create_kwargs["template"] = self.template
        if self.cpu_count is not None:
            create_kwargs["cpu_count"] = self.cpu_count
        if self.memory_mb is not None:
            create_kwargs["memory_mb"] = self.memory_mb

        t0 = time.monotonic()
        try:
            self._sbx = Sandbox.create(**create_kwargs)
        except Exception as exc:
            raise RunnerError(
                f"Failed to create E2B sandbox: {redact_secret(str(exc), self._api_key)}"
            ) from exc
        self._sandbox_id = str(getattr(self._sbx, "sandbox_id", ""))
        self._boot_seconds = round(time.monotonic() - t0, 3)

        rc_arch, out_arch, _ = self._run_cmd("uname -m", timeout=15)
        self._remote_arch = out_arch.strip() if rc_arch == 0 else "unknown"

        rc_vg, out_vg, _ = self._run_cmd("valgrind --version", timeout=15)
        if rc_vg == 0 and out_vg.strip():
            self._valgrind_version = out_vg.strip()
        elif self.auto_install_valgrind:
            rc_inst, out_inst, err_inst = self._run_cmd(
                "sudo apt-get update -qq && sudo apt-get install -y -qq valgrind >/dev/null && valgrind --version",
                timeout=180,
            )
            if rc_inst != 0:
                raise RunnerError(
                    f"Failed to install valgrind inside E2B sandbox {self._sandbox_id}: {err_inst[:400]}"
                )
            self._valgrind_version = out_inst.strip().splitlines()[-1] if out_inst.strip() else "valgrind"
        else:
            raise RunnerError("valgrind is not installed in the E2B sandbox and auto_install_valgrind=False")

        self._sbx.commands.run("mkdir -p /tmp/detperf_rt", timeout=15)
        self._sbx.files.write("/tmp/detperf_rt/profile_helper.py", _REMOTE_PROFILE_HELPER)
        self._sbx.files.write("/tmp/detperf_rt/plain_helper.py", _REMOTE_PLAIN_HELPER)

    def _prepare_remote_target(self, target: ExecutionTarget, remote_dir: str) -> List[str]:
        if target.command is not None:
            # Upload local script files referenced in command arguments if they exist locally
            mapped: List[str] = []
            for idx, token in enumerate(target.command):
                p = Path(token)
                if idx > 0 and p.is_file():
                    remote_file = f"{remote_dir}/arg_{idx}_{p.name}"
                    self._sbx.files.write(remote_file, p.read_bytes())
                    mapped.append(remote_file)
                else:
                    mapped.append(token)
            return mapped + list(target.args)

        ext = ".c" if target.language == "c" else ".cpp"
        if target.source_path is not None:
            src_path = Path(target.source_path)
            if not src_path.is_file():
                raise RunnerError(f"Source file not found: {src_path}")
            src_text = src_path.read_text(encoding="utf-8")
        else:
            src_text = target.source_code or ""

        compiler = target.resolved_compiler()
        cache_key = json.dumps(
            {
                "label": target.label,
                "src": src_text,
                "compiler": compiler,
                "flags": target.compile_flags,
                "lang": target.language,
            },
            sort_keys=True,
        )
        if cache_key in self._compiled_cache:
            return [self._compiled_cache[cache_key], *target.args]

        remote_src = f"{remote_dir}/src{ext}"
        remote_bin = f"{remote_dir}/bin"
        self._sbx.files.write(remote_src, src_text)
        compile_cmd = " ".join(
            shlex.quote(tok)
            for tok in [compiler, *target.compile_flags, "-o", remote_bin, remote_src]
        )
        rc, _, stderr = self._run_cmd(compile_cmd, timeout=90)
        if rc != 0:
            raise RunnerError(f"E2B compilation failed for {target.label}:\n{stderr.strip()}")
        self._compiled_cache[cache_key] = remote_bin
        return [remote_bin, *target.args]

    def run_plain(
        self,
        target: ExecutionTarget,
        *,
        stdin_text: str = "",
        extra_args: Optional[Sequence[str]] = None,
        timeout_seconds: float = 30.0,
    ) -> PlainRunResult:
        self._ensure_sandbox()
        run_id = uuid.uuid4().hex[:10]
        remote_dir = f"/tmp/detperf_rt/run_{run_id}"
        self._run_cmd(f"mkdir -p {shlex.quote(remote_dir)}", timeout=15)
        try:
            base_cmd = self._prepare_remote_target(target, remote_dir)
        except RunnerError as exc:
            return PlainRunResult(
                exit_code=1,
                stdout="",
                stderr=str(exc),
                wall_ms=0.0,
                compile_error=str(exc),
            )
        spec_path = f"{remote_dir}/plain_spec.json"
        out_path = f"{remote_dir}/plain_out.json"
        spec = {
            "cmd": base_cmd + [str(a) for a in (extra_args or [])],
            "stdin": stdin_text,
            "timeout": timeout_seconds,
            "env": target.env,
        }
        self._sbx.files.write(spec_path, json.dumps(spec))
        rc, _, stderr = self._run_cmd(
            f"python3 /tmp/detperf_rt/plain_helper.py {shlex.quote(spec_path)} {shlex.quote(out_path)}",
            timeout=timeout_seconds + 30.0,
        )
        if rc != 0:
            return PlainRunResult(exit_code=rc, stdout="", stderr=stderr, wall_ms=0.0)
        raw = self._sbx.files.read(out_path)
        data = json.loads(raw if isinstance(raw, str) else raw.decode("utf-8"))
        return PlainRunResult(
            exit_code=int(data["exit_code"]),
            stdout=redact_secret(str(data["stdout"]), self._api_key),
            stderr=redact_secret(str(data["stderr"]), self._api_key),
            wall_ms=float(data["wall_ms"]),
            timed_out=bool(data.get("timed_out", False)),
        )

    def profile(
        self,
        target: ExecutionTarget,
        *,
        inputs: Optional[Sequence[str]] = None,
        args_list: Optional[Sequence[Sequence[str]]] = None,
        repeats: int = 2,
        weights: CostWeights = DEFAULT_WEIGHTS,
        timeout_seconds: float = 120.0,
        collect_hotspots: bool = False,
        top_hotspots: int = 10,
    ) -> ProfileResult:
        if repeats < 1:
            raise ValueError("repeats must be >= 1")
        self._ensure_sandbox()

        if inputs is not None and args_list is not None:
            if len(inputs) != len(args_list):
                raise ValueError("inputs and args_list must have the same length when both are provided")
            cases = [
                {"stdin": inp, "extra_args": [str(a) for a in args]}
                for inp, args in zip(inputs, args_list)
            ]
        elif inputs is not None:
            cases = [{"stdin": inp, "extra_args": []} for inp in inputs]
        elif args_list is not None:
            cases = [{"stdin": "", "extra_args": [str(a) for a in args]} for args in args_list]
        else:
            cases = [{"stdin": "", "extra_args": []}]

        run_id = uuid.uuid4().hex[:10]
        remote_dir = f"/tmp/detperf_rt/prof_{run_id}"
        self._run_cmd(f"mkdir -p {shlex.quote(remote_dir)}", timeout=15)
        base_cmd = self._prepare_remote_target(target, remote_dir)

        spec_path = f"{remote_dir}/prof_spec.json"
        out_path = f"{remote_dir}/prof_out.json"
        spec = {
            "workdir": remote_dir,
            "base_cmd": base_cmd,
            "cases": cases,
            "repeats": repeats,
            "timeout": timeout_seconds,
            "collect_hotspots": collect_hotspots,
            "disable_aslr": self.disable_aslr,
            "extra_valgrind_args": self.extra_valgrind_args,
            "env": target.env,
        }
        self._sbx.files.write(spec_path, json.dumps(spec))

        cmd_timeout = max(60.0, timeout_seconds * repeats * max(1, len(cases)) + 30.0)
        rc, stdout, stderr = self._run_cmd(
            f"python3 /tmp/detperf_rt/profile_helper.py {shlex.quote(spec_path)} {shlex.quote(out_path)}",
            timeout=cmd_timeout,
        )
        if rc != 0:
            raise RunnerError(
                f"E2B Cachegrind profiling failed for {target.label} (rc={rc}): {stdout[:200]} {stderr[:400]}"
            )

        raw = self._sbx.files.read(out_path)
        data = json.loads(raw if isinstance(raw, str) else raw.decode("utf-8"))

        repeat_counters: List[CachegrindCounters] = []
        repeat_costs: List[CostBreakdown] = []
        repeat_wall_ms: List[float] = []

        for rep_entry in data["runs"]:
            agg = sum_counters(parse_cachegrind_text(txt) for txt in rep_entry["cg_texts"])
            repeat_counters.append(agg)
            repeat_costs.append(agg.compute_cost(weights))
            repeat_wall_ms.append(float(rep_entry["wall_ms"]))

        hotspots: List[HotspotEntry] = []
        if collect_hotspots and data.get("annotate_text"):
            hotspots = parse_cg_annotate(data["annotate_text"], top_k=top_hotspots)

        cost_dets = [c.cost_det for c in repeat_costs]
        irs = [c.ir for c in repeat_costs]
        return ProfileResult(
            label=target.label,
            backend=self.backend_name,
            target_summary=target.summary(),
            repeats=repeats,
            num_inputs=len(cases),
            counters=repeat_counters[0],
            cost=repeat_costs[0],
            per_repeat_cost_det=cost_dets,
            per_repeat_ir=irs,
            per_repeat_wall_ms=repeat_wall_ms,
            cost_det_cv_pct=cv_pct(cost_dets),
            ir_cv_pct=cv_pct(irs),
            wall_cv_pct=cv_pct(repeat_wall_ms),
            cost_det_max_min_ratio=max_min_ratio(cost_dets),
            median_wall_ms=float(statistics.median(repeat_wall_ms)),
            exit_code=int(data["exit_code"]),
            stdout=redact_secret(str(data.get("stdout", "")), self._api_key),
            stderr=redact_secret(str(data.get("stderr", "")), self._api_key),
            hotspots=hotspots,
            metadata={
                "sandbox_id": self._sandbox_id,
                "sandbox_arch": data.get("arch", self._remote_arch),
                "valgrind_version": self._valgrind_version,
                "aslr_disabled": bool(data.get("aslr_disabled", False)),
                "sandbox_boot_seconds": self._boot_seconds,
            },
        )

    def close(self) -> None:
        if self._sbx is not None:
            try:
                self._sbx.kill()
            except Exception:
                pass
            finally:
                self._sbx = None
                self._compiled_cache.clear()
