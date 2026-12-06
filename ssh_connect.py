import socket, sys, os
import paramiko

HOST = "223.109.239.11"
PORT = 14132
USER = "vipuser"

def probe_auth_methods():
    """Ask the server which auth methods it accepts (no credentials)."""
    t = paramiko.Transport((HOST, PORT))
    t.start_client(timeout=15)
    try:
        t.auth_none(USER)
        print("AUTH: none accepted (unusual)")
    except paramiko.BadAuthenticationType as e:
        print("AUTH allowed methods:", list(e.allowed_types))
    except paramiko.AuthenticationException as e:
        print("AUTH none rejected:", e)
    finally:
        t.close()

def try_key(key_path, passphrase=None):
    try:
        pkey = paramiko.RSAKey.from_private_key_file(key_path, password=passphrase)
    except Exception as e:
        print(f"KEY load failed {key_path}: {e}")
        return False
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        client.connect(HOST, port=PORT, username=USER, pkey=pkey,
                       timeout=15, banner_timeout=20, auth_timeout=20,
                       allow_agent=True, look_for_keys=False)
        print(f"KEY auth OK with {key_path}")
        out = run_cmds(client)
        client.close()
        return True
    except paramiko.AuthenticationException as e:
        print(f"KEY auth rejected with {key_path}: {e}")
    except Exception as e:
        print(f"KEY auth error with {key_path}: {type(e).__name__}: {e}")
    finally:
        try:
            client.close()
        except Exception:
            pass
    return False

def run_cmds(client):
    cmds = ["whoami", "hostname", "uname -a", "pwd", "cat /etc/os-release | head -5"]
    results = []
    for c in cmds:
        stdin, stdout, stderr = client.exec_command(c, timeout=20)
        out = stdout.read().decode(errors="replace").strip()
        err = stderr.read().decode(errors="replace").strip()
        results.append((c, out, err))
    return results

if __name__ == "__main__":
    print(f"Py: {sys.version.split()[0]}")
    print(f"paramiko: {paramiko.__version__}")
    print(f"Target: {USER}@{HOST}:{PORT}")
    print("--- TCP/banner test ---")
    try:
        s = socket.create_connection((HOST, PORT), timeout=15)
        s.settimeout(10)
        banner = s.recv(256)
        print("TCP OK, banner:", banner.decode(errors="replace").strip())
        s.close()
    except Exception as e:
        print("TCP FAILED:", type(e).__name__, e)
        sys.exit(1)

    print("--- auth methods ---")
    try:
        probe_auth_methods()
    except Exception as e:
        print("probe failed:", type(e).__name__, e)

    print("--- key auth attempts ---")
    home = os.path.expanduser("~")
    for kp in [os.path.join(home, ".ssh", "id_rsa")]:
        if os.path.exists(kp):
            if try_key(kp):
                break
        else:
            print("missing:", kp)
