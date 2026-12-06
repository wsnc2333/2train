"""End-to-end RFB probe: verify the public port mapping reaches x11vnc."""
import socket, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

TARGETS = [
    ("223.109.239.11", 14189),   # 移动
    ("180.127.11.169", 14189),   # 电信
]

for host, port in TARGETS:
    print(f"\n=== {host}:{port} ===")
    try:
        s = socket.create_connection((host, port), timeout=12)
        s.settimeout(12)
        banner = s.recv(64)
        print("server banner:", banner.decode(errors="replace").strip())
        if not banner.startswith(b"RFB"):
            print("NOT a VNC server")
            s.close()
            continue
        s.sendall(b"RFB 003.008\n")
        n = s.recv(1)
        count = n[0] if n else 0
        types = s.recv(count) if count else b""
        names = {1: "None", 2: "VncAuth", 16: "Tight", 18: "TLS", 19: "VeNCrypt", 5: "RA2", 6: "RA2ne"}
        print("security types offered:", [(t, names.get(t, "?")) for t in types])
        print("RESULT: reachable + VNC protocol OK")
        s.close()
    except Exception as e:
        print("FAILED:", type(e).__name__, e)
