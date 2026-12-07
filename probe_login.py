"""Try several user/password combos against the new endpoint and report auth methods."""
import socket, sys, paramiko
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HOST, PORT = "223.109.239.30", 21632
USERS = ["vipuser", "root"]
PASSWORDS = ["ae9ooyoo", "Gealous_114514"]

print(f"--- TCP/banner {HOST}:{PORT} ---")
try:
    s = socket.create_connection((HOST, PORT), timeout=12)
    s.settimeout(10)
    print("banner:", s.recv(256).decode(errors="replace").strip())
    s.close()
except Exception as e:
    print("TCP FAILED:", type(e).__name__, e)
    sys.exit(1)

# auth methods per user
for u in USERS:
    try:
        t = paramiko.Transport((HOST, PORT))
        t.start_client(timeout=12)
        try:
            t.auth_none(u)
            print(f"[{u}] 'none' accepted (unusual)")
        except paramiko.BadAuthenticationType as e:
            print(f"[{u}] allowed methods: {list(e.allowed_types)}")
        except paramiko.AuthenticationException as e:
            print(f"[{u}] none rejected: {e}")
        finally:
            t.close()
    except Exception as e:
        print(f"[{u}] probe error: {type(e).__name__}: {e}")

print("\n--- password attempts ---")
for u in USERS:
    for p in PASSWORDS:
        c = paramiko.SSHClient()
        c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            c.connect(HOST, port=PORT, username=u, password=p,
                      timeout=12, banner_timeout=20, auth_timeout=20,
                      allow_agent=False, look_for_keys=False)
            print(f"OK    {u} / {p}")
            c.close()
            sys.exit(0)
        except paramiko.AuthenticationException:
            print(f"FAIL  {u} / {p}")
        except Exception as e:
            print(f"ERR   {u} / {p} -> {type(e).__name__}: {e}")
        finally:
            try:
                c.close()
            except Exception:
                pass
