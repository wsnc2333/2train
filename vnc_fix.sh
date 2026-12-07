#!/usr/bin/env bash
# Make x11vnc reachable on BOTH internal 8800 (IPv4) and 5900 (IPv4),
# and keep the redirect across reboots via the unit's ExecStartPre.
set -uo pipefail

PORT=8800
ALT=5900
UNIT=/etc/systemd/system/x11vnc.service

echo "=== 1. IPv4 redirect ${ALT} -> ${PORT} ==="
iptables -t nat -C PREROUTING -p tcp --dport "$ALT" -j REDIRECT --to-port "$PORT" 2>/dev/null \
  || iptables -t nat -A PREROUTING -p tcp --dport "$ALT" -j REDIRECT --to-port "$PORT"
iptables -t nat -L PREROUTING -n | head -5

echo "=== 2. persist in unit ==="
if grep -q "dport ${ALT}" "$UNIT"; then
  echo "already present"
else
  python3 - "$UNIT" "$ALT" "$PORT" <<'PY'
import sys
path, alt, port = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(path).read()
pre = (f"ExecStartPre=-/usr/sbin/iptables -t nat -C PREROUTING -p tcp --dport {alt} -j REDIRECT --to-port {port}\n"
       f"ExecStartPre=-/usr/sbin/iptables -t nat -A PREROUTING -p tcp --dport {alt} -j REDIRECT --to-port {port}\n")
s = s.replace("ExecStart=/usr/bin/x11vnc", pre + "ExecStart=/usr/bin/x11vnc", 1)
open(path, "w").write(s)
print("unit patched")
PY
fi

echo "=== 3. restart ==="
systemctl daemon-reload
systemctl restart x11vnc
sleep 3
systemctl is-active x11vnc
ss -tln | grep -E ":(8800|5900)"
echo "=== 4. local sanity (IPv4 5900 should now answer RFB) ==="
timeout 5 bash -c 'exec 3<>/dev/tcp/127.0.0.1/5900; head -c 12 <&3' 2>&1 || echo "5900 no answer"
