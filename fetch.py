"""Download a remote file to local workspace."""
import os, sys, paramiko
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HOST = os.environ.get("DSH_SSH_HOST", "223.109.239.30")
PORT = int(os.environ.get("DSH_SSH_PORT", "21632"))
USER = os.environ.get("DSH_SSH_USER", "vipuser")
PASSWORD = os.environ.get("DSH_SSH_PASSWORD", "ae9ooyoo")

remote, local = sys.argv[1], sys.argv[2]
c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(HOST, port=PORT, username=USER, password=PASSWORD,
          timeout=20, banner_timeout=30, auth_timeout=30,
          allow_agent=False, look_for_keys=False)
sftp = c.open_sftp()
os.makedirs(os.path.dirname(local) or ".", exist_ok=True)
sftp.get(remote, local)
print("downloaded", remote, "->", local, os.path.getsize(local), "bytes")
sftp.close()
c.close()

