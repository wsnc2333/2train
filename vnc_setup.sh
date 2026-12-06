#!/usr/bin/env bash
# Configure x11vnc sharing the real console display :0 (lightdm session) on ubuntu22.
set -uo pipefail

PORT="${1:-8800}"
VNCUSER=vipuser
HOMEDIR=/home/$VNCUSER
PW="Food2026"

echo "=== 1. VNC password ==="
mkdir -p "$HOMEDIR/.vnc"
x11vnc -storepasswd "$PW" "$HOMEDIR/.vnc/passwd" >/dev/null 2>&1
chown -R "$VNCUSER:$VNCUSER" "$HOMEDIR/.vnc"
chmod 600 "$HOMEDIR/.vnc/passwd"
ls -l "$HOMEDIR/.vnc/passwd"

echo "=== 2. stop any previous x11vnc ==="
pkill -f "x11vnc .*-rfbport" >/dev/null 2>&1
systemctl stop x11vnc >/dev/null 2>&1
sleep 1

echo "=== 3. systemd unit ==="
cat > /etc/systemd/system/x11vnc.service <<EOF
[Unit]
Description=x11vnc - share console display :0 over VNC
After=lightdm.service
Wants=lightdm.service

[Service]
Type=simple
ExecStart=/usr/bin/x11vnc -display :0 -auth guess -rfbauth $HOMEDIR/.vnc/passwd -rfbport $PORT -listen 0.0.0.0 -forever -shared -noxdamage -repeat -desktop "ubuntu22-vipuser" -o /var/log/x11vnc.log
Restart=always
RestartSec=3
User=root

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable x11vnc >/dev/null 2>&1
systemctl restart x11vnc
sleep 3

echo "=== 4. status ==="
systemctl is-active x11vnc
systemctl --no-pager status x11vnc 2>&1 | head -14

echo "=== 5. listening ==="
ss -tlnp 2>/dev/null | grep ":$PORT" || echo "PORT $PORT NOT LISTENING"

echo "=== 6. log tail ==="
tail -12 /var/log/x11vnc.log 2>&1
