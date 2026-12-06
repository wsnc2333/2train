import socket, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PORTS = [14132, 14188, 14189, 14190, 14191, 14192, 14193, 14194]
HOSTS = ["223.109.239.11", "180.127.11.169"]

for host in HOSTS:
    print(f"\n=== {host} ===")
    for p in PORTS:
        s = socket.socket()
        s.settimeout(6)
        try:
            s.connect((host, p))
            try:
                s.settimeout(4)
                data = s.recv(64)
                tag = data.decode(errors="replace").strip()[:40] or "(no banner)"
            except Exception:
                tag = "(open, no banner)"
            print(f"  {p:>6} OPEN   {tag}")
        except ConnectionRefusedError:
            print(f"  {p:>6} REFUSED")
        except socket.timeout:
            print(f"  {p:>6} TIMEOUT/filtered")
        except Exception as e:
            print(f"  {p:>6} ERR {type(e).__name__}")
        finally:
            s.close()
