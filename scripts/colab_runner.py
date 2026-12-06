#!/usr/bin/env python3
"""Zero-leak Google Colab GPU job runner for Athanor builds and benchmarks."""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid

COLAB_BIN = "/home/antigravity/.colab_venv/bin/colab"
COLAB_PY = "/home/antigravity/.colab_venv/bin/python"
LIST_ENDPOINTS_CODE = (
    "from colab_cli.common import state\n"
    "for a in state.client.list_assignments():\n"
    "    print(a.endpoint)\n"
)


def run_checked(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, text=True, capture_output=True)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"command failed ({proc.returncode}): {' '.join(cmd)}\n"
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
    subprocess.run([COLAB_PY, "-c", code, *sorted(endpoints)], check=False, text=True)


def print_usage() -> None:
    usage = run_checked([COLAB_BIN, "usage"], check=False)
    sys.stdout.write(usage.stdout)
    if usage.stderr:
        sys.stderr.write(usage.stderr)


def build_remote_launcher(remote_cmd: str, download_dir: str | None) -> str:
    dl_pack = ""
    if download_dir:
        dl_pack = (
            f"if [ -d {download_dir!r} ]; then "
            f"tar -czf /content/__athanor_out.tar.gz -C {download_dir!r} .; fi; "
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
    parser.add_argument("--repo", default=".", help="Git repository root to archive at HEAD")
    parser.add_argument("--gpu", default="G4", choices=["T4", "L4", "G4", "A100", "H100"])
    parser.add_argument("--session", default=None, help="Session label (defaults to unique id)")
    parser.add_argument(
        "--cmd",
        default="cargo test --workspace && cargo bench --bench sweep",
        help="Shell command to run inside /content/athanor_work/athanor",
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

    if args.status_only:
        for ep in sorted(list_assignment_endpoints()):
            print(f"Existing endpoint: {ep}")
        print_usage()
        return 0

    repo = pathlib.Path(args.repo).resolve()
    out_dir = pathlib.Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    session = args.session or f"athanor-{uuid.uuid4().hex[:8]}"

    baseline_endpoints = list_assignment_endpoints()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        snap_path = tmp / "snap.tar.gz"
        launcher_path = tmp / "launch.py"

        run_checked(
            ["git", "-C", str(repo), "archive", "--prefix=athanor/", "-o", str(snap_path), "HEAD"]
        )
        launcher_path.write_text(
            build_remote_launcher(args.cmd, args.download_dir), encoding="utf-8"
        )

        hf_tok = read_hf_token()
        try:
            run_checked([COLAB_BIN, "new", "-s", session, "--gpu", args.gpu])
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

            subprocess.run(
                [COLAB_BIN, "download", "-s", session, "/content/job.log", str(local_log)],
                check=False,
                capture_output=True,
                text=True,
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

            for spec in args.download:
                if ":" in spec:
                    remote_p, local_name = spec.split(":", 1)
                else:
                    remote_p = spec
                    local_name = pathlib.Path(spec).name
                subprocess.run(
                    [COLAB_BIN, "download", "-s", session, remote_p, str(out_dir / local_name)],
                    check=False,
                    capture_output=True,
                    text=True,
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
            subprocess.run([COLAB_BIN, "stop", "-s", session], check=False, text=True)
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
