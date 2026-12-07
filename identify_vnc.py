"""Identify which public port maps to our x11vnc (desktop name 'ubuntu22-vipuser')."""
import socket, struct, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

try:
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
    TripleDES = algorithms.TripleDES
except (AttributeError, ImportError):
    from cryptography.hazmat.decrepit.ciphers.algorithms import TripleDES
    from cryptography.hazmat.primitives.ciphers import Cipher, modes

HOST = "223.109.239.30"
PORTS = [21627, 21635]
PASSWORDS = ["Food2026", "Gealous_114514"]


def reverse_bits(b):
    b = (b & 0xF0) >> 4 | (b & 0x0F) << 4
    b = (b & 0xCC) >> 2 | (b & 0x33) << 2
    b = (b & 0xAA) >> 1 | (b & 0x55) << 1
    return b


def vnc_response(password, challenge):
    pw = password.encode() if isinstance(password, str) else password
    key = bytes(reverse_bits(c) for c in pw.ljust(8, b"\x00")[:8])
    enc = Cipher(TripleDES(key), modes.ECB()).encryptor()
    return enc.update(challenge) + enc.finalize()


def probe(port, password):
    s = socket.create_connection((HOST, port), timeout=10)
    s.settimeout(10)
    banner = s.recv(12)
    s.sendall(b"RFB 003.008\n")
    n = s.recv(1)[0]
    types = list(s.recv(n))
    if 2 not in types:
        s.close()
        return f"sec types {types} (no VncAuth)"
    s.sendall(bytes([2]))
    ch = b""
    while len(ch) < 16:
        ch += s.recv(16 - len(ch))
    s.sendall(vnc_response(password, ch))
    res = struct.unpack(">I", s.recv(4))[0]
    if res != 0:
        s.close()
        return f"auth FAILED ({res}) with {password}"
    s.sendall(b"\x01")
    init = b""
    while len(init) < 24:
        init += s.recv(24 - len(init))
    w, h = struct.unpack(">HH", init[:4])
    nl = struct.unpack(">I", init[20:24])[0]
    name = s.recv(nl).decode(errors="replace") if nl else ""
    s.close()
    return f"AUTH OK pw={password}  {w}x{h}  name={name!r}"


for port in PORTS:
    for pw in PASSWORDS:
        try:
            print(f"[{port}] {probe(port, pw)}")
        except Exception as e:
            print(f"[{port}] {type(e).__name__}: {e}")
