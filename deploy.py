"""Upload a local script to the server and run it with sudo."""
import os, sys, paramiko
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HOST = os.environ.get("DSH_SSH_HOST", "223.109.239.30")
PORT = int(os.environ.get("DSH_SSH_PORT", "21632"))
USER = os.environ.get("DSH_SSH_USER", "vipuser")
PASSWORD = os.environ.get("DSH_SSH_PASSWORD", "ae9ooyoo")

local = sys.argv[1]
remote = sys.argv[2]
args = sys.argv[3:]

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(HOST, port=PORT, username=USER, password=PASSWORD,
          timeout=20, banner_timeout=30, auth_timeout=30,
          allow_agent=False, look_for_keys=False)

sftp = c.open_sftp()
# normalize CRLF -> LF before upload
with open(local, "rb") as f:
    data = f.read().replace(b"\r\n", b"\n")
with sftp.open(remote, "wb") as f:
    f.write(data)
sftp.chmod(remote, 0o755)
sftp.close()

argstr = " ".join(args)
cmd = f"echo {PASSWORD} | sudo -S bash -c 'sed -i \"s/\\r$//\" {remote}; bash {remote} {argstr}'"
stdin, stdout, stderr = c.exec_command(cmd, timeout=300, get_pty=True)
out = stdout.read().decode(errors="replace")
err = stderr.read().decode(errors="replace")
rc = stdout.channel.recv_exit_status()
print(out)
if err.strip():
    print("--- STDERR ---")
    print(err)
print(f"--- exit {rc} ---")
c.close()

