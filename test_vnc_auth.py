"""Full VNC auth handshake against the public endpoint, using VNC's DES challenge scheme."""
import socket, struct, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

host, port = "223.109.239.11", 14188
PASSWORD = b"Food2026"

# --- DES (VNC uses single-DES; TripleDES with 8-byte key == DES) ---
try:
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
    TripleDES = algorithms.TripleDES
except AttributeError:
    from cryptography.hazmat.decrepit.ciphers.algorithms import TripleDES
    from cryptography.hazmat.primitives.ciphers import Cipher, modes


def reverse_bits(b):
    b = (b & 0xF0) >> 4 | (b & 0x0F) << 4
    b = (b & 0xCC) >> 2 | (b & 0x33) << 2
    b = (b & 0xAA) >> 1 | (b & 0x55) << 1
    return b


def vnc_response(password, challenge):
    key = bytes(reverse_bits(c) for c in password.ljust(8, b"\x00")[:8])
    enc = Cipher(TripleDES(key), modes.ECB()).encryptor()
    out = b""
    for i in range(0, 16, 8):
        out += enc.update(challenge[i:i + 8])
    return out + enc.finalize()


s = socket.create_connection((host, port), timeout=15)
s.settimeout(15)

banner = s.recv(12)
print("1. banner          :", banner.decode(errors="replace").strip())
s.sendall(b"RFB 003.008\n")

n = s.recv(1)[0]
types = list(s.recv(n))
print("2. security types  :", types)

if 2 not in types:
    print("!! VncAuth not offered"); sys.exit(1)

s.sendall(bytes([2]))  # choose VncAuth
challenge = b""
while len(challenge) < 16:
    chunk = s.recv(16 - len(challenge))
    if not chunk:
        break
    challenge += chunk
print("3. challenge len   :", len(challenge))

s.sendall(vnc_response(PASSWORD, challenge))
result = struct.unpack(">I", s.recv(4))[0]
print("4. auth result     :", "SUCCESS (0)" if result == 0 else f"FAILED ({result})")

if result == 0:
    s.sendall(b"\x01")  # ClientInit: shared
    init = b""
    while len(init) < 24:
        init += s.recv(24 - len(init))
    w, h = struct.unpack(">HH", init[:4])
    namelen = struct.unpack(">I", init[20:24])[0]
    name = s.recv(namelen).decode(errors="replace") if namelen else ""
    print(f"5. framebuffer     : {w}x{h}")
    print(f"6. desktop name    : {name!r}")
    print("\n==> VNC 认证成功，桌面可远程访问")
s.close()
