# 2026train 服务器 VNC 连接说明

> 2026-12-07 服务器重启后实例地址变更，本文档已更新。

## 连接信息

| 项目 | 值 |
|---|---|
| 移动线路 | `223.109.239.30:21688` |
| 电信线路 | `180.127.11.167:21688` |
| VNC 密码 | `Gealous_114514` |
| 桌面用户 | `vipuser` / 密码 `Gealous_114514` |
| SSH | `vipuser@223.109.239.30:21632`，密码 `Gealous_114514` |
| 分辨率 | 1024x768 |

**RealVNC Viewer** 地址栏填 `223.109.239.30:21688`，认证框输入 `Gealous_114514`。

> ⚠️ 连上后是 **Ubuntu 登录界面**（lightdm greeter），这是正常的——共享的是真实控制台 `:0`。
> 输入 `vipuser` / `Gealous_114514` 进桌面。

> ⚠️ VNC 协议密码**只有前 8 位有效**。`Gealous_114514` 实际生效的是 `Gealous_`，
> 后面 6 位不参与认证。想提高强度请设满 8 位的随机串（如 `Kx7mP2qR`）。

## 端口映射（2026-12-07 新表）

平台给的是「**外网号 : 内网号**」：

```
21688 → 8800    21689 → 8801    21690 → 8802
21691 → 8803    21692 → 8804    21693 → 8805
```

本机 x11vnc 监听内网 **8800**，对外是 **21688**。

> 旧实例（`223.109.239.11:14188`）重启后已失效，不要再使用。

## 服务架构

- 服务端：`x11vnc 0.9.16`
- 方式：共享真实控制台 `:0`（lightdm 的 X 会话）
- systemd 单元：`/etc/systemd/system/x11vnc.service`，已 `enable`，开机自启、崩溃自动重启
- 认证：VncAuth，密码文件 `/home/vipuser/.vnc/passwd`
- 日志：`/var/log/x11vnc.log`

### 常用运维命令

```bash
sudo systemctl status x11vnc      # 查看状态
sudo systemctl restart x11vnc     # 重启
tail -f /var/log/x11vnc.log       # 实时日志
sudo x11vnc -storepasswd 新密码 /home/vipuser/.vnc/passwd && sudo systemctl restart x11vnc
```

### 关于内网 5900

x11vnc 启动时除了 `-rfbport 8800`，还会**默认在 IPv6 的 5900** 上监听。
为防止平台把外部端口映射到内网 5900（IPv4 会无人监听），已加了一条 IPv4 转发：

```
iptables -t nat PREROUTING: tcp dport 5900 -> REDIRECT to 8800
```

该规则同时写进了 unit 的 `ExecStartPre`，重启后自动恢复。
当前映射表用不到它，如需清理：删掉 unit 里两行 `ExecStartPre` 并执行
`sudo iptables -t nat -D PREROUTING -p tcp --dport 5900 -j REDIRECT --to-port 8800`。

## 已验证

- 移动 `223.109.239.30:21688`：`RFB 003.008` → VncAuth **SUCCESS** → 桌面 `ubuntu22-vipuser` 1024x768 ✅
- 电信 `180.127.11.167:21688`：同上 ✅
- 服务重启后自动恢复，开机自启已启用 ✅
