#!/usr/bin/env python3
"""Zero-leak Google Colab GPU job runner for Athanor builds and benchmarks."""

from __future__ import annotations

import argparse
import pathlib
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid

COLAB_BIN = "/home/antigravity/.colab_venv/bin/colab"
COLAB_PY = "/home/antigravity/.colab_venv/bin/python"
DEFAULT_REMOTE_OUT = "/content/athanor_out"
PRESETS = ("custom", "ptx", "parity", "bench", "nsys", "full-g4", "full-l4")
LIST_ENDPOINTS_CODE = (
    "from colab_cli.common import state\n"
    "for a in state.client.list_assignments():\n"
    "    print(a.endpoint)\n"
)
CARGO_PRELUDE = (
    'export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"; '
    "if ! command -v cargo >/dev/null 2>&1; then "
    'curl --proto "=https" --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal '
    '&& export PATH="$HOME/.cargo/bin:$PATH"; '
    "fi"
)


def _redact_cmd(cmd: list[str]) -> str:
    return " ".join("HF_TOKEN=<redacted>" if tok.startswith("HF_TOKEN=") else tok for tok in cmd)


def run_checked(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, text=True, capture_output=True)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"command failed ({proc.returncode}): {_redact_cmd(cmd)}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return proc


def read_hf_token() -> str | None:
    token_path = pathlib.Path.home() / ".cache" / "huggingface" / "token"
    if not token_path.is_file():
        return None
    tok = token_path.read_text(encoding="utf-8").strip()
    return tok if tok else None


def list_assignment_endpoints() -> set[str]:
    proc = run_checked([COLAB_PY, "-c", LIST_ENDPOINTS_CODE])
    return {line.strip() for line in proc.stdout.splitlines() if line.strip()}


def unassign_specific_endpoints(endpoints: set[str]) -> None:
    if not endpoints:
        return
    code = (
        "import sys\n"
        "from colab_cli.common import state\n"
        "targets = set(sys.argv[1:])\n"
        "for a in state.client.list_assignments():\n"
        "    if a.endpoint in targets:\n"
        "        print('Unassigning owned endpoint:', a.endpoint)\n"
        "        state.client.unassign(a.endpoint)\n"
    )
    proc = subprocess.run([COLAB_PY, "-c", code, *sorted(endpoints)], check=False, text=True)
    if proc.returncode != 0:
        print(
            f"WARNING: unassign exited with {proc.returncode} for endpoints {sorted(endpoints)}",
            file=sys.stderr,
        )


def print_usage() -> None:
    usage = run_checked([COLAB_BIN, "usage"], check=False)
    sys.stdout.write(usage.stdout)
    if usage.stderr:
        sys.stderr.write(usage.stderr)


def pack_snapshot(repo: pathlib.Path, snap_path: pathlib.Path, *, dirty: bool) -> None:
    if not dirty:
        run_checked(
            ["git", "-C", str(repo), "archive", "--prefix=athanor/", "-o", str(snap_path), "HEAD"]
        )
        return
    if not repo.is_dir():
        raise FileNotFoundError(f"repository directory not found: {repo}")

    def skip_excluded(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        parts = pathlib.PurePosixPath(info.name).parts
        rel_parts = parts[1:] if parts and parts[0] == "athanor" else parts
        if not rel_parts:
            return info
        leaf = rel_parts[-1]
        if leaf in {".git", ".pytest_cache"} or (info.isdir() and leaf == "target"):
            return None
        return info

    with tarfile.open(snap_path, "w:gz") as tf:
        tf.add(repo, arcname="athanor", filter=skip_excluded)


def build_preset_cmd(
    preset: str,
    custom_cmd: str,
    model_dir: str,
    block_size: int,
    download_dir: str | None,
) -> str:
    if preset == "custom":
        return custom_cmd

    model_q = shlex.quote(model_dir)
    art_dir = download_dir or DEFAULT_REMOTE_OUT
    art_q = shlex.quote(art_dir)

    if preset == "ptx":
        cmd = "cargo run --release --bin athanor -- kernel-check"
        if download_dir:
            cmd = f"mkdir -p {art_q} && {cmd} 2>&1 | tee {art_q}/kernel_check.log"
        return f"{CARGO_PRELUDE} && {cmd}"

    if preset == "parity":
        parity = (
            f"./target/release/athanor parity --model {model_q} "
            f"--dflash-block-size {block_size} --bench-tokens 128"
        )
        if download_dir:
            return (
                f"{CARGO_PRELUDE} && mkdir -p {art_q} && cargo build --release --bin athanor "
                f"&& {parity} 2>&1 | tee {art_q}/parity.log"
            )
        return f"{CARGO_PRELUDE} && cargo build --release --bin athanor && {parity}"

    if preset == "bench":
        bench = (
            f"./target/release/athanor bench --model {model_q} --spec dflash2 "
            f"--dflash-block-size {block_size} --reps 3 --bench-tokens 128"
        )
        if download_dir:
            return (
                f"{CARGO_PRELUDE} && mkdir -p {art_q} && cargo build --release --bin athanor "
                f"&& {bench} --out {art_q}/bench.json --csv {art_q}/bench.csv"
            )
        return f"{CARGO_PRELUDE} && cargo build --release --bin athanor && {bench}"

    if preset == "nsys":
        bench = (
            f"./target/release/athanor bench --model {model_q} --spec dflash2 "
            f"--dflash-block-size {block_size} --reps 3 --bench-tokens 128 "
            f"--out {art_q}/bench.json --csv {art_q}/bench.csv"
        )
        return (
            f"{CARGO_PRELUDE} && mkdir -p {art_q} && cargo build --release --bin athanor "
            "&& command -v nsys >/dev/null 2>&1 "
            "&& nsys profile --trace=cuda,nvtx --sample=none --force-overwrite=true --stats=true "
            f"-o {art_q}/qwen4_bench {bench}"
        )

    if preset in ("full-g4", "full-l4"):
        extra = " --l2-cap-mb 48 --max-seq 4096" if preset == "full-l4" else ""
        kcheck = "./target/release/athanor kernel-check"
        parity = (
            f"./target/release/athanor parity --model {model_q} "
            f"--dflash-block-size {block_size} --bench-tokens 128{extra}"
        )
        bench = (
            f"./target/release/athanor bench --model {model_q} --spec dflash2 "
            f"--dflash-block-size {block_size} --reps 3 --bench-tokens 128{extra}"
        )
        if download_dir:
            return (
                f"{CARGO_PRELUDE} && mkdir -p {art_q} && cargo build --release --bin athanor "
                f"&& {kcheck} 2>&1 | tee {art_q}/kernel_check.log "
                f"&& {parity} 2>&1 | tee {art_q}/parity.log "
                f"&& {bench} --out {art_q}/bench.json --csv {art_q}/bench.csv"
            )
        return (
            f"{CARGO_PRELUDE} && cargo build --release --bin athanor "
            f"&& {kcheck} && {parity} && {bench}"
        )

    raise ValueError(f"unsupported preset: {preset}")


def build_remote_launcher(remote_cmd: str, download_dir: str | None) -> str:
    dl_pack = ""
    if download_dir:
        dl_q = shlex.quote(download_dir)
        dl_pack = (
            f"if [ -d {dl_q} ]; then "
            f"tar -czf /content/__athanor_out.tar.gz -C {dl_q} .; fi; "
        )
    return (
        "import pathlib, subprocess\n"
        "work = pathlib.Path('/content/athanor_work')\n"
        "work.mkdir(parents=True, exist_ok=True)\n"
        "subprocess.run(['rm', '-rf', str(work / 'athanor')], check=True)\n"
        "subprocess.run(['tar', '-xzf', '/content/snap.tar.gz', '-C', str(work)], check=True)\n"
        f"cmd = {remote_cmd!r}\n"
        f"dl_pack = {dl_pack!r}\n"
        "runner = (\n"
        "    'cd /content/athanor_work/athanor && '\n"
        "    'set -o pipefail; '\n"
        "    '{ ' + cmd + '; } > /content/job.log 2>&1; '\n"
        "    'rc=$?; '\n"
        "    + dl_pack +\n"
        "    'echo $rc > /content/job.exit'\n"
        ")\n"
        "subprocess.Popen(\n"
        "    ['bash', '-lc', runner],\n"
        "    start_new_session=True,\n"
        "    stdout=subprocess.DEVNULL,\n"
        "    stderr=subprocess.DEVNULL,\n"
        ")\n"
        "print('DETACHED_OK')\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run an Athanor snapshot on Colab GPU safely.")
    parser.add_argument("--repo", default=".", help="Git repository root to archive")
    parser.add_argument(
        "--gpu",
        default=None,
        choices=["T4", "L4", "G4", "A100", "H100"],
        help="Colab GPU type (default: L4 for full-l4, G4 otherwise)",
    )
    parser.add_argument("--session", default=None, help="Session label (defaults to unique id)")
    parser.add_argument(
        "--preset",
        default="custom",
        choices=list(PRESETS),
        help="Built-in remote workflow preset (default: custom)",
    )
    parser.add_argument(
        "--model-dir",
        default="/content/models/qwen4",
        help="Remote model directory path for Qwen4 presets",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=8,
        help="DFlash2 block size for parity, bench, nsys, and full presets",
    )
    parser.add_argument(
        "--dirty",
        action="store_true",
        help="Tar live working tree excluding target/, .git/, and .pytest_cache/ instead of git archive HEAD",
    )
    parser.add_argument(
        "--cmd",
        default="cargo test --workspace && cargo bench --bench sweep",
        help="Shell command to run inside /content/athanor_work/athanor when --preset=custom",
    )
    parser.add_argument("--out-dir", default="/tmp/athanor_colab_out")
    parser.add_argument(
        "--download-dir",
        default=None,
        help="Remote directory to tar and retrieve into --out-dir on completion",
    )
    parser.add_argument(
        "--download",
        action="append",
        default=[],
        help="Remote file path:local filename relative to --out-dir",
    )
    parser.add_argument("--max-wait-sec", type=int, default=450)
    parser.add_argument("--poll-sec", type=int, default=15)
    parser.add_argument(
        "--status-only",
        action="store_true",
        help="List existing endpoints and usage without modifying assignments",
    )
    args = parser.parse_args()

    if args.block_size < 1:
        parser.error("--block-size must be >= 1")

    if args.status_only:
        for ep in sorted(list_assignment_endpoints()):
            print(f"Existing endpoint: {ep}")
        print_usage()
        return 0

    gpu = args.gpu or ("L4" if args.preset == "full-l4" else "G4")
    remote_cmd = build_preset_cmd(
        args.preset, args.cmd, args.model_dir, args.block_size, args.download_dir
    )

    repo = pathlib.Path(args.repo).resolve()
    out_dir = pathlib.Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    session = args.session or f"athanor-{uuid.uuid4().hex[:8]}"

    baseline_endpoints = list_assignment_endpoints()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        snap_path = tmp / "snap.tar.gz"
        launcher_path = tmp / "launch.py"

        pack_snapshot(repo, snap_path, dirty=args.dirty)
        launcher_path.write_text(
            build_remote_launcher(remote_cmd, args.download_dir), encoding="utf-8"
        )

        hf_tok = read_hf_token()
        try:
            run_checked([COLAB_BIN, "new", "-s", session, "--gpu", gpu])
            run_checked([COLAB_BIN, "upload", "-s", session, str(snap_path), "/content/snap.tar.gz"])

            exec_cmd = [COLAB_BIN, "exec", "-s", session, "-f", str(launcher_path), "--timeout", "60"]
            if hf_tok:
                exec_cmd.extend(["--env", f"HF_TOKEN={hf_tok}"])
            run_checked(exec_cmd)

            deadline = time.monotonic() + min(args.max_wait_sec, 480)
            local_exit = out_dir / "job.exit"
            local_log = out_dir / "job.log"
            exit_code = None

            while time.monotonic() < deadline:
                time.sleep(args.poll_sec)
                if local_exit.exists():
                    local_exit.unlink()
                dl_exit = subprocess.run(
                    [COLAB_BIN, "download", "-s", session, "/content/job.exit", str(local_exit)],
                    capture_output=True,
                    text=True,
                )
                if dl_exit.returncode == 0 and local_exit.exists():
                    exit_code = int(local_exit.read_text(encoding="utf-8").strip())
                    break

            dl_log = subprocess.run(
                [COLAB_BIN, "download", "-s", session, "/content/job.log", str(local_log)],
                check=False,
                capture_output=True,
                text=True,
            )
            if dl_log.returncode != 0:
                print(
                    f"WARNING: failed to download /content/job.log: {dl_log.stderr.strip()}",
                    file=sys.stderr,
                )
            if args.download_dir:
                arc_local = out_dir / "athanor_out.tar.gz"
                dl_arc = subprocess.run(
                    [
                        COLAB_BIN,
                        "download",
                        "-s",
                        session,
                        "/content/__athanor_out.tar.gz",
                        str(arc_local),
                    ],
                    capture_output=True,
                    text=True,
                )
                if dl_arc.returncode == 0 and arc_local.exists():
                    with tarfile.open(arc_local, "r:gz") as tf:
                        tf.extractall(out_dir, filter="data")
                else:
                    print(
                        f"WARNING: failed to download /content/__athanor_out.tar.gz: {dl_arc.stderr.strip()}",
                        file=sys.stderr,
                    )

            for spec in args.download:
                if ":" in spec:
                    remote_p, local_name = spec.split(":", 1)
                else:
                    remote_p = spec
                    local_name = pathlib.Path(spec).name
                dl_item = subprocess.run(
                    [COLAB_BIN, "download", "-s", session, remote_p, str(out_dir / local_name)],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                if dl_item.returncode != 0:
                    print(
                        f"WARNING: failed to download {remote_p}: {dl_item.stderr.strip()}",
                        file=sys.stderr,
                    )

            if local_log.exists():
                sys.stdout.write(local_log.read_text(encoding="utf-8", errors="replace")[-12000:])
            if exit_code is None:
                print(
                    f"Monitor window elapsed ({args.max_wait_sec}s) before /content/job.exit appeared.",
                    file=sys.stderr,
                )
                return 2
            return exit_code
        finally:
            stop_proc = subprocess.run([COLAB_BIN, "stop", "-s", session], check=False, text=True)
            if stop_proc.returncode != 0:
                print(
                    f"WARNING: colab stop exited with {stop_proc.returncode} for {session}",
                    file=sys.stderr,
                )
            after = list_assignment_endpoints()
            leaked = after - baseline_endpoints
            if leaked:
                unassign_specific_endpoints(leaked)
                remaining_leaked = list_assignment_endpoints() - baseline_endpoints
                if remaining_leaked:
                    print(
                        f"WARNING: failed to release newly created endpoints: {sorted(remaining_leaked)}",
                        file=sys.stderr,
                    )
            print_usage()


if __name__ == "__main__":
    raise SystemExit(main())
