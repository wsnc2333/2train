import socket, struct, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

try:
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
    TripleDES = algorithms.TripleDES
except (AttributeError, ImportError):
    from cryptography.hazmat.decrepit.ciphers.algorithms import TripleDES
    from cryptography.hazmat.primitives.ciphers import Cipher, modes

PASSWORD = "Gealous_114514"
TARGETS = [
    ("223.109.239.30", 21688, "移动"),
    ("180.127.11.167", 21688, "电信"),
]


def reverse_bits(b):
    b = (b & 0xF0) >> 4 | (b & 0x0F) << 4
    b = (b & 0xCC) >> 2 | (b & 0x33) << 2
    b = (b & 0xAA) >> 1 | (b & 0x55) << 1
    return b


def vnc_response(password, challenge):
    key = bytes(reverse_bits(c) for c in password.encode().ljust(8, b"\x00")[:8])
    enc = Cipher(TripleDES(key), modes.ECB()).encryptor()
    return enc.update(challenge) + enc.finalize()


for host, port, label in TARGETS:
    print(f"\n=== {label} {host}:{port} ===")
    try:
        s = socket.create_connection((host, port), timeout=12)
        s.settimeout(12)
        banner = s.recv(12)
        print("1. banner      :", banner.decode(errors="replace").strip())
        if not banner.startswith(b"RFB"):
            print("   NOT VNC"); s.close(); continue
        s.sendall(b"RFB 003.008\n")
        n = s.recv(1)[0]
        types = list(s.recv(n))
        print("2. sec types   :", types)
        if 2 not in types:
            print("   no VncAuth"); s.close(); continue
        s.sendall(bytes([2]))
        ch = b""
        while len(ch) < 16:
            ch += s.recv(16 - len(ch))
        s.sendall(vnc_response(PASSWORD, ch))
        res = struct.unpack(">I", s.recv(4))[0]
        print("3. auth        :", "SUCCESS" if res == 0 else f"FAILED ({res})")
        if res != 0:
            s.close(); continue
        s.sendall(b"\x01")
        init = b""
        while len(init) < 24:
            init += s.recv(24 - len(init))
        w, h = struct.unpack(">HH", init[:4])
        nl = struct.unpack(">I", init[20:24])[0]
        name = s.recv(nl).decode(errors="replace") if nl else ""
        print(f"4. framebuffer : {w}x{h}")
        print(f"5. desktop     : {name!r}")
        s.close()
    except Exception as e:
        print("FAILED:", type(e).__name__, e)
