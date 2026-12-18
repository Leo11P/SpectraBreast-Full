# Run the SpectraBreast TUI from another laptop (Windows · Ubuntu · macOS)

This guide sets up a **second laptop** so it drives the same cell (Fairino FR5
robot, Prosilica GC1020C camera, one Ethernet switch) with the same TUI,
the same calibration and the same settings. Day-to-day operation is in
[CELL_GUIDE.md](CELL_GUIDE.md) (also the TUI's **6 Guide** tab).

| | Windows 10/11 | Ubuntu 22.04 / 24.04 | macOS (Apple Silicon) |
|---|---|---|---|
| Camera driver | Vimba X + `vmbpy` | Vimba X + `vmbpy` | Aravis (Homebrew) |
| Network setup | `spectra\scripts\net_up.ps1` (admin) | `sudo spectra/scripts/net_up.sh` | `sudo spectra/scripts/net_up.sh` |
| Terminal for the TUI | **Windows Terminal** | any (GNOME Terminal…) | any; needs *Local Network* permission |

> **One laptop drives the cell at a time.** The robot controller sends its
> real-time state (joints, enable, E-stop…) to **one** client only, and the camera
> streams to one program. Two laptops can stay plugged into the switch, but
> only one may run the TUI / any `spectra` robot or camera command. Quit the
> TUI (**q**) on one before starting it on the other. If the other laptop's
> TUI shows the robot "folded" with joints at 0, the first one still holds the robot.

---

## 1. What is shared and what is per laptop

Shared through git (identical on every laptop):

- the code, the TUI and the self-tests;
- `configs/default.yaml` (sample, stages, acquisition poses, robot speed…);
- the **camera calibration** of the GC1020C on the flange:
  `DATA/camera_calibration_gc1020c/output/` (hand-eye `cam2gripper.txt`,
  `intrinsics/intrinsics_opencv.json`). Same camera on the same bracket, so it
  stays valid. Re-calibrate only if the camera or its mounting changes, and
  commit the new files;
- the Fairino SDK (`spectra/acquisition/fairino/Robot.py`).

Per laptop (not in git):

- the Python environment (`.venv`), made by `uv sync` (§3);
- the FR5 URDF + meshes, downloaded by a script (§5);
- the camera driver (§4) and the network setup (§6);
- `spectra/scripts/net.local.env`: this laptop's addresses on the cell network (§6.1);
- the Mufasa SSH key `~/.ssh/id_spectra_mufasa` (§7);
- acquired images and results (`DATA/input_vision/…`, `RESULTS/`). Copy them
  if the other laptop needs them.

---

## 2. Get the code

Install **git** first (Windows: <https://git-scm.com/download/win>, keep the
defaults; Ubuntu: `sudo apt install git`; macOS: `xcode-select --install`).

```bash
git clone https://github.com/Leo11P/SpectraBreast-Full.git SpectraBreast
cd SpectraBreast
```

Until the pull request with the TUI is merged, take it from the fork:

```bash
git remote add alberto https://github.com/alberto-rota/SpectraBreast-Full.git
git fetch alberto
git checkout -b tui alberto/tui
```

Every command below runs **from this folder** (the repo root). On Windows, use
PowerShell in Windows Terminal. Paths are written `spectra/scripts/...`; PowerShell
accepts them too.

---

## 3. Python environment (uv)

`uv` installs the right Python (3.12) and every package from `uv.lock`, so all
laptops get the same versions.

**Windows** (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
# close and reopen the terminal, then:
uv sync --extra acquisition
```

**Ubuntu**:

```bash
sudo apt install -y curl
curl -LsSf https://astral.sh/uv/install.sh | sh
exec $SHELL -l                      # reload PATH
uv sync --extra acquisition
```

**macOS**:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
brew install aravis gobject-introspection pkg-config
PKG_CONFIG_PATH=/opt/homebrew/lib/pkgconfig uv sync --extra acquisition
```

`--extra acquisition` adds what the robot laptop needs: camera SDKs, collision
checks (`python-fcl`, `trimesh`), Rerun. No torch and no GPU: vision and
registration run on Mufasa (§7). Always pass the extra. A plain `uv sync`
removes those packages again.

Check:

```bash
uv run spectra selftest --group offline
```

All lines should be `PASS` except `urdf` / `collision` (until §5) and `mufasa` (until §7).

---

## 4. Camera driver (GC1020C)

`acquisition.camera.gc1020c.driver: auto` picks **vimba** when `vmbpy` is
installed (Windows / Ubuntu), else **aravis** (macOS).

### Windows

1. Download **Vimba X** for Windows from Allied Vision
   (<https://www.alliedvision.com/en/products/software/vimba-x-sdk/>) and
   install it. In the installer keep the **GigE transport layer**. If it offers
   the **GigE filter driver**, install it for the adapter you plug into the
   switch: it lowers the CPU load of the stream.
2. `vmbpy` is already in the environment (§3). It finds the camera through
   the transport layer that Vimba X registers (`GENICAM_GENTL64_PATH`). Open a
   **new** terminal after installing so it sees that variable.
3. After the network setup (§6), **Vimba X Viewer** must list the camera
   (192.168.1.121). Close the viewer again: only one program can stream from the camera.

### Ubuntu

1. Download **Vimba X** for Linux (x86_64) from the same page, extract it
   (e.g. to `/opt`), then register its transport layers and log out and in again:

   ```bash
   sudo tar -xzf VimbaX_Setup-*-Linux64.tar.gz -C /opt
   cd /opt/VimbaX_*/cti && sudo ./Install_GenTL_Path.sh
   ```

2. `vmbpy` is already in the environment (§3).
3. After §6, `/opt/VimbaX_*/bin/VimbaXViewer` must list the camera. Close it again.

### macOS

Aravis comes from Homebrew (§3). The terminal app needs **System Settings →
Privacy & Security → Local Network**. Without it every connection fails with
*No route to host*.

### On every OS

- USB-Ethernet adapters run at MTU 1500. If frames arrive incomplete, set
  `acquisition.camera.gc1020c.packet_size: 1500` (Aravis caps it automatically).
- Check: `uv run spectra selftest net-camera cam-stream cam-aruco` (after §6).

---

## 5. Robot model (URDF + meshes)

Used by the collision checks and the 3D robot in Rerun. One command, the same on
every OS:

```bash
uv run python spectra/scripts/get_fairino_urdf.py
```

It downloads the FR5 v6 URDF and meshes from Fairino's official repository at a
**pinned commit**: the exact files this cell was validated with (self-test
`robot-fk`: URDF vs controller 0.02 mm). Then it builds the painted copy for
the 3D view. Offline: `--zip` takes them from the repo's older
`fairino_description.zip` (only the inertial values differ).

---

## 6. Network

The laptop needs one address on **each** of the cell's two subnets, on the
wired adapter plugged into the switch:

| Device | Address | This laptop gets |
|---|---|---|
| Robot (web UI, RPC, state) | `192.168.58.2` | `ROBOT_ALIAS` (default `192.168.58.50`) |
| Camera (GigE Vision) | `192.168.1.121` | `CAMERA_ALIAS` (default `192.168.1.50`) |

No gateway is set, so internet keeps going through Wi-Fi. The TUI's **⇅ NetSet**
button runs the same script with the system's administrator prompt
(Windows UAC, Ubuntu `pkexec`, macOS password).

### 6.1 Second laptop: use other addresses

Two laptops plugged in **at the same time** must not share an address. On the
second laptop, create `spectra/scripts/net.local.env` (not committed):

```
CAMERA_ALIAS=192.168.1.51
ROBOT_ALIAS=192.168.58.51
```

All three scripts below read it. Pick any free `.2–.254` except `.2`
(robot), `.121` (camera) and the other laptop's.

### 6.2 Windows

Plug the adapter into the switch, then in **PowerShell as administrator**
(right click → *Run as administrator*), from the repo folder:

```powershell
powershell -ExecutionPolicy Bypass -File spectra\scripts\net_up.ps1
# more than one wired adapter? name it:
powershell -ExecutionPolicy Bypass -File spectra\scripts\net_up.ps1 -Interface "Ethernet 2"
```

It turns DHCP off **on that adapter only** and adds the two addresses. It also adds a
firewall rule, *SpectraBreast robot cell*, that lets traffic in from those two
subnets only: the robot state arrives over UDP, the camera stream over GigE
Vision. The settings stay until you undo them:

```powershell
powershell -ExecutionPolicy Bypass -File spectra\scripts\net_down.ps1    # DHCP back on, rule removed
```

If Windows Firewall still asks about `python.exe` on the first run, allow it.

### 6.3 Ubuntu

```bash
sudo spectra/scripts/net_up.sh               # or: sudo spectra/scripts/net_up.sh enx00e04c680001
```

With NetworkManager (Ubuntu desktop) it creates and activates a connection
profile **spectra-cell** on the wired adapter, with both addresses, no gateway
and autoconnect off. The same adapter used elsewhere still gets DHCP. Next time it only re-activates the profile.
Without NetworkManager it adds the addresses with `ip addr` (gone on unplug).
It also raises `net.core.rmem_max` for the camera stream. Undo:

```bash
sudo spectra/scripts/net_down.sh
```

`ufw` is off on a stock Ubuntu. If you enabled it:
`sudo ufw allow from 192.168.1.0/24` and `sudo ufw allow from 192.168.58.0/24`.

### 6.4 macOS

```bash
sudo spectra/scripts/net_up.sh       # adds ROBOT_ALIAS; the camera subnet comes from a saved network service
sudo spectra/scripts/net_down.sh
```

If the adapter has no `192.168.1.x` address, create a network service for it in
System Settings → Network (manual, `192.168.1.50` / `255.255.255.0`, no router).

### 6.5 Check

```bash
uv run spectra selftest net-robot net-camera rpc robot-status
```

Robot web UI: <http://192.168.58.2>.

---

## 7. Mufasa (vision / registration on the cluster)

`configs/default.yaml` has `mufasa.ssh_key_path: ~/.ssh/id_spectra_mufasa`.
`~` is each laptop's home folder (`C:\Users\<you>` on Windows), so put the key
there on every laptop:

- copy the existing key into `~/.ssh/` (Windows: `C:\Users\<you>\.ssh\`), or
  make a new one and add it on Mufasa:

  ```bash
  # Ubuntu / macOS
  ssh-keygen -t ed25519 -f ~/.ssh/id_spectra_mufasa
  ssh-copy-id -i ~/.ssh/id_spectra_mufasa.pub <user>@10.79.23.96
  ```

  ```powershell
  # Windows (OpenSSH is built in; there is no ssh-copy-id)
  ssh-keygen -t ed25519 -f "$HOME\.ssh\id_spectra_mufasa"
  type "$HOME\.ssh\id_spectra_mufasa.pub" | ssh <user>@10.79.23.96 "cat >> ~/.ssh/authorized_keys"
  ```

- Mufasa is reachable from the Polimi LAN or VPN only.
- Ubuntu / macOS: `chmod 600 ~/.ssh/id_spectra_mufasa`.

Check: the **MUFASA** pill turns green, or `uv run spectra selftest mufasa`.

---

## 8. Start the TUI

```bash
uv run spectra tui
```

- **Windows**: start it in **Windows Terminal** (the old blue *Windows
  PowerShell* console window draws the TUI badly). The Rerun window opens by itself.
- **Ubuntu**: any terminal. The Rerun viewer needs a desktop session (X11 or Wayland).
- **macOS**: the terminal app needs the Local Network permission (§4).

Within a few seconds the **ROBOT** and **CAMERA** pills turn green and Rerun shows
the arm and the live image. Then:

1. **4 Tests → Safe (no motion)**: every check that does not move the arm.
   Results are also saved in `DATA/logs/selftest_*.json`.
2. With the E-stop at hand and the arm clear: **4 Tests → Robot motion…**
   (`move-j6` … `move-j1`, `move-square`, `move-jog-smooth`, `move-stop`).
   The joint tests skip, and nothing moves, when a joint is parked at its limit
   or the path would collide.
3. Operate from [CELL_GUIDE.md](CELL_GUIDE.md).

The 6 Guide tab starts with a live readiness table of **this** laptop: network,
SDK, URDF, camera driver, calibration, Mufasa key. Each NO comes with its fix.

---

## 9. Keep it the same as the other laptops

```bash
git pull
uv sync --extra acquisition
```

Do not commit per-laptop edits to `configs/default.yaml` (other people's paths,
test values). The TUI's Setup tab saves a backup of each change in
`configs/.backup/` (not committed).

---

## 10. Troubleshooting by OS

| Symptom | Windows | Ubuntu | macOS |
|---|---|---|---|
| ROBOT / CAMERA pill red "no address on its subnet" | re-run `net_up.ps1` as admin (adapter re-plugged?) | `sudo spectra/scripts/net_up.sh` | `sudo spectra/scripts/net_up.sh` |
| "Cannot pick the switch adapter" | pass `-Interface "<name>"` (names: `Get-NetAdapter`) | pass the name (`ip link`) | pass it: `sudo spectra/scripts/net_up.sh en7` |
| robot answers ping but the pill stays amber | another laptop / program holds the robot: quit it | same | same |
| camera "no camera found" | Vimba X installed? new terminal? Vimba X Viewer closed? | `Install_GenTL_Path.sh` + re-login? | Local Network permission |
| camera incomplete frames | `packet_size: 1500` | `packet_size: 1500` | automatic |
| `UnicodeEncodeError` / garbled Chinese lines | should not happen (UTF-8 is forced); otherwise set `PYTHONUTF8=1` once: `setx PYTHONUTF8 1` | – | – |
| TUI looks broken | use Windows Terminal | try another terminal / bigger window | – |
| NetSet does nothing | UAC refused; run the script by hand | no `pkexec` (server install): run `sudo` by hand | password dialog cancelled |
| MUFASA red | VPN; key in `C:\Users\<you>\.ssh\` | VPN; key + `chmod 600` | VPN; key + `chmod 600` |

Everything else: [CELL_GUIDE.md §5](CELL_GUIDE.md#5-troubleshooting).
