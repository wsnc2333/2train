"""Reusable paramiko SSH helper for 2026train (vipuser@223.109.239.11:14132).

Usage:
    python ssh_run.py                      # default info commands
    python ssh_run.py "nvidia-smi" "df -h" # arbitrary commands

Password is read from env DSH_SSH_PASSWORD, or falls back to the saved value below.
"""
import os, sys, paramiko

try:  # force UTF-8 stdout so Chinese filenames are not mojibake on Windows
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HOST = os.environ.get("DSH_SSH_HOST", "223.109.239.30")
PORT = int(os.environ.get("DSH_SSH_PORT", "21632"))
USER = os.environ.get("DSH_SSH_USER", "vipuser")
PASSWORD = os.environ.get("DSH_SSH_PASSWORD", "ae9ooyoo")


def get_client(timeout=20):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(
        HOST, port=PORT, username=USER, password=PASSWORD,
        timeout=timeout, banner_timeout=30, auth_timeout=30,
        allow_agent=False, look_for_keys=False,
    )
    return c


def run(client, cmd, timeout=60, get_pty=False):
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout, get_pty=get_pty)
    out = stdout.read().decode(errors="replace")
    err = stderr.read().decode(errors="replace")
    rc = stdout.channel.recv_exit_status()
    return out, err, rc


if __name__ == "__main__":
    cmds = sys.argv[1:] or [
        "whoami; hostname; id",
        "uname -a",
        "cat /etc/os-release | head -3",
        "pwd; ls -la ~ | head -30",
        "nvidia-smi 2>&1 | head -20 || echo 'no nvidia-smi'",
        "free -h; df -h /",
    ]
    with get_client() as c:
        print(f"CONNECTED: {USER}@{HOST}:{PORT}\n" + "=" * 60)
        for cmd in cmds:
            out, err, rc = run(c, cmd)
            print(f"\n$ {cmd}   [exit {rc}]")
            if out.strip():
                print(out.rstrip())
            if err.strip():
                print("STDERR:", err.rstrip())
