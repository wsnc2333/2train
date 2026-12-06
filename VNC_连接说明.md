# 2026train 服务器 VNC 连接说明

## 连接信息

| 项目 | 值 |
|---|---|
| 移动线路 | `223.109.239.11:14188` |
| 电信线路 | `180.127.11.169:14188` |
| VNC 密码 | `Food2026` |
| 桌面用户 | `vipuser` / 密码 `ae9ooyoo` |
| 分辨率 | 1024x768 |

**RealVNC Viewer** 地址栏直接填 `223.109.239.11:14188`（或 `223.109.239.11:14188` 对应的电信 IP），回车后输入 VNC 密码 `Food2026`。

> ⚠️ 连上后看到的是 **Ubuntu 登录界面**（lightdm greeter），这是正常的——共享的是真实控制台 `:0`。
> 在登录框输入 `vipuser` / `ae9ooyoo` 才会进入桌面。这与平台原来提供的 VNC 行为一致。

## 端口映射（关键）

平台给的映射是「**外网号 : 内网号**」：

```
14188 → 8800    14189 → 8801    14190 → 8802
14191 → 8803    14192 → 8804    14193 → 8805
```

本机 x11vnc 监听在内网 **8800**，所以对外是 **14188**（不是 14189）。

## 服务架构

- 服务端：`x11vnc 0.9.16`（`apt install x11vnc`）
- 方式：共享真实控制台 `:0`（lightdm 的 X 会话），不是新建虚拟桌面
- systemd 单元：`/etc/systemd/system/x11vnc.service`，已 `enable`，开机自启、崩溃自动重启
- 认证：VNC 原生 VncAuth，密码文件 `/home/vipuser/.vnc/passwd`
- 日志：`/var/log/x11vnc.log`

### 常用运维命令

```bash
sudo systemctl status x11vnc      # 查看状态
sudo systemctl restart x11vnc     # 重启
sudo systemctl stop x11vnc        # 停止
tail -f /var/log/x11vnc.log       # 看实时日志
sudo x11vnc -storepasswd 新密码 /home/vipuser/.vnc/passwd   # 改 VNC 密码
```

## 已验证

- 公网 `223.109.239.11:14188` 返回 `RFB 003.008` ✅
- VncAuth 认证 `SUCCESS`，读到桌面名 `ubuntu22-vipuser`、帧缓冲 1024x768 ✅
- 服务重启后自动恢复，开机自启已启用 ✅

## 安全提示

- VNC 协议密码有效长度只有 **8 位**，且默认明文传输（无加密）。公网暴露时建议：
  - 不用时 `sudo systemctl stop x11vnc`；
  - 或改用 SSH 隧道（`ssh -L 15900:127.0.0.1:8800 -p 14132 vipuser@223.109.239.11`），再把 x11vnc 的 `-listen` 改为 `127.0.0.1`。
- 服务器上另有 `xrdp` 在 3389（未被映射，公网用不到）。

## 可选的后续优化

1. **放大分辨率**：当前 1024x768 偏小，可 `xrandr` 添加 1920x1080 模式。
2. **免登录**：配置 lightdm autologin，连上直接进桌面，省一次输入。
3. 若需要"独立虚拟桌面"（不影响控制台、支持多用户），可改装 TigerVNC + XFCE，监听 `:1`。
