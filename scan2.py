import socket, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HOST = "223.109.239.30"
PORTS = list(range(21625, 21650)) + [14188, 14189, 8800, 5900, 3389]

for p in PORTS:
    s = socket.socket()
    s.settimeout(3)
    try:
        s.connect((HOST, p))
        try:
            s.settimeout(3)
            data = s.recv(64)
            tag = data.decode(errors="replace").strip()[:40] or "(open, no banner)"
        except Exception:
            tag = "(open, no banner)"
        print(f"  {p:>6} OPEN   {tag}")
    except ConnectionRefusedError:
        pass
    except socket.timeout:
        print(f"  {p:>6} TIMEOUT")
    except Exception as e:
        print(f"  {p:>6} ERR {type(e).__name__}")
    finally:
        s.close()
print("scan done")
