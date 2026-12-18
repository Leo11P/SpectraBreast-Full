# SpectraBreast cell — operator guide

Robot (Fairino FR5), camera (Prosilica GC1020C) and this laptop are wired to one
switch. Everything below is run from the repo root (`~/SpectraBreast`) in a
terminal — herdr / hsl panes are fine.

**Another laptop** (Windows, Ubuntu or macOS)? Set it up once with
[SETUP_NEW_PC.md](SETUP_NEW_PC.md). Commands below are shown for macOS / Ubuntu;
on Windows use the `.ps1` script it names. One laptop drives the cell at a time.

While the robot works, only two windows need to be open: **the TUI**
(`uv run spectra tui`) and **one Rerun window**, which the TUI opens by itself.

**Top bar** (always visible, refreshed every second):

- **ROBOT** · **CAMERA** · **RERUN** · **MUFASA** pills: **green** = working ·
  **amber** = reachable but not ready (device silent or booting, agent
  connecting, SSH key missing) · **red** = no network path / unreachable /
  alarm. Hover a pill for the full reason. When the robot is connected, its
  pill shows enabled / mode / global speed / alarms.
- **■ STOP ROBOT**: stops any motion **and** Ctrl-C's the running command.
  Always works, from every tab.
- Second line: when idle, the sample, model, `full` stages, view count and where
  vision runs; while a command runs, its name, elapsed time and current step.

**Tabs** (digits **1–6**, F1–F6, or click):

| Tab | What for |
|---|---|
| **1 Run** | every pipeline, with readiness chips (robot, camera, calibration, images, vision result), its options, **its parameters** (see §4), the exact command line, ▶ Run, a **Progress** card (steps ✔ ● ○, bar for pose k/N, Mufasa job state) and an **Activity** log |
| **2 Robot** | live status, power & mode, drag teach, **global speed**, joint jog, Cartesian (IK) jog pad, saved poses |
| **3 Setup** | the main parameters of `configs/default.yaml` (sample, stages, model and its variant, Mufasa, registration, acquisition, layers of poses) |
| **4 Tests** | small self-tests (offline, connectivity, camera, robot, motion, viewer, pipelines): pick one or more, run, read the outcome. Selecting: space / click one row · **shift+↑↓** (shift+Home/End) a range · or select the first and last test and press **v** · **g** the whole group · **a** all / none · **r** runs just the highlighted test |
| **5 Logs** | the full output of every command, the robot agent and the viewer, with a source selector and a filter. The input line at the bottom answers a command's prompt (Esc leaves it) |
| **6 Guide** | this page, with a live readiness check of this PC |

Global keys: **h** run the hardware self-tests · **o** open this sample's
results in Rerun · **v** restart the live viewer · **ctrl+l** live camera in
Rerun on/off (off by default: the TUI then leaves the camera free for commands,
Vimba X Viewer and other tools) · **x** stop the running
command · **ctrl+s** camera snapshot · **ctrl+w** robot web UI · **q** quit
(asks first if something is running). Letter keys inside the jog pad (W A S D …)
only act while the pad has the focus.

Behind the scenes the TUI runs two helpers that reconnect by themselves, so it
can be started before the robot or the camera is on:

- the **robot agent** (`python -m spectra.hw agent`): one persistent connection,
  status twice a second, the commands of the Robot tab;
- the **live viewer** (`spectra/live_viewer.py`): robot + camera + ArUco into
  Rerun, always on. A command that needs the camera (acquisition, calibration,
  camera tests) gets it automatically: the viewer releases it, and takes it back
  when the command ends (also on failure or STOP). The robot keeps streaming.

---

## 1. Turn ON

1. **Robot**: main switch on the control cabinet. The controller needs about
   1–2 minutes to boot. Release the E-stop.
2. **Camera**: power it (its own supply). The link LED on the switch turns green.
3. **Laptop**: plug the USB-Ethernet adapter from the switch (it is `en7`).
4. **Network** (once per plug-in / reboot), in any terminal, or **⇅ NetSet** in the TUI:

   ```
   sudo spectra/scripts/net_up.sh                                              # macOS / Ubuntu
   powershell -ExecutionPolicy Bypass -File spectra\scripts\net_up.ps1         # Windows, as administrator
   ```

   Puts the laptop on the robot subnet (`192.168.58.50` → robot `192.168.58.2`)
   and the camera subnet (`192.168.1.50` → camera `192.168.1.121`; on this Mac a
   saved network service). A second laptop uses other addresses:
   [SETUP_NEW_PC.md §6.1](SETUP_NEW_PC.md#61-second-laptop-use-other-addresses).
5. **Start the TUI**: `uv run spectra tui`. Within a few seconds the ROBOT and
   CAMERA pills turn green and Rerun shows the arm and the live image. For a
   deeper check press **h** (or **4 Tests → Safe (no motion)**).

> First time on a new terminal app: **System Settings → Privacy & Security →
> Local Network** → allow it (Ghostty). Start `hsl` / herdr **from that app**.
> Without it every connection fails with *No route to host*.

## 2. Turn OFF

1. Stop any running command (**x**), quit the TUI (**q**).
2. Robot: bring it to a safe rest pose (web UI or pendant), then switch off the
   control cabinet.
3. Camera: unplug its power.
4. Network back to normal:

   ```
   sudo spectra/scripts/net_down.sh                                            # macOS / Ubuntu
   powershell -ExecutionPolicy Bypass -File spectra\scripts\net_down.ps1       # Windows, as administrator
   ```

   (On macOS unplugging the adapter or rebooting does the same.)

## 3. Robot controls (TUI) and web UI

The **2 Robot** tab does what the web UI is used for day to day. Buttons that
need the robot are greyed out (reason in the tooltip) while it is not connected,
and motion buttons while a pipeline owns the arm. **STOP never is.**

| Control | What it does |
|---|---|
| **Robot status** | live: enabled, mode, motion state, drag, E-stop, collision, error codes, tool / wobj, joints, TCP, global speed |
| Enable / Disable | servo power on / off (brakes engage when disabled) |
| Auto / Manual | controller mode. Pipelines run in **auto** (they switch it themselves); drag teach and jogging use **manual** |
| Drag ON / OFF | drag teach: manual + enabled, the arm is free to move by hand (asks first). Hold the arm |
| Reset errors | clears controller errors (also after an E-stop has been released) |
| **Global speed** | −5 / +5, presets 5–100 %, or type a value + Enter. Above 30 % it asks first. The value read back from the controller is shown |
| Joint jog | frame (joint / base / tool), axis 1–6, step (≤ 10° or ≤ 20 mm), **−** / **+**: one step at 10 % speed |
| Saved poses | type a name → **Save here** stores the current joints in `DATA/poses.json`; **Go to** plans a MoveJ at 10 %, collision-checks the whole path, then asks before moving |

### Cartesian jog (move the camera with IK)

The pad on the right moves the camera head one step per key / button, in one of
three frames (**t** cycles). **The keys act only while the pad has the focus**:
click it (or Tab into it) and its banner turns amber — *JOG KEYS ACTIVE*.
Opening the Robot tab never arms it by itself. Esc or a click elsewhere disarms.

- **camera** (default): along / around the camera's own axes — up/down/left/right
  as seen in the image, forward/back along the optical axis, roll around it.
- **tool**: the same around the flange (tool 0).
- **base**: up/down = Z, left/right = Y, forward/back = X of the robot base;
  rotations about the base axes through the flange point.

| Key | Move | Key | Move |
|---|---|---|---|
| ↑ ↓ | up / down | W S | forward / back |
| ← → | left / right | A D | roll − / + |
| I K | pitch up / down | J L | yaw left / right |
| **[ ]** | step 1/0.5 … 20 mm/10° | **, .** | speed 5–30 % |
| **space** | STOP | | |

Every step is planned before anything moves: target pose → inverse kinematics
nearest to the current joints → refused if a joint would jump > 25° (singularity
or posture flip) → URDF collision check with the camera box → linear move.
Refusals are shown in red and nothing moves. Keys pressed while a step is
running are dropped (no queue). The robot must be enabled and not in drag mode.

Everything else (programming, teaching points, tool / user frames, payload,
IO and safety configuration, collision sensitivity, firmware) stays in the
**web UI**: **ctrl+w** or `http://192.168.58.2` (the browser also needs
the Local Network permission). Do not jog from the web UI and the TUI at the
same time — one controller of the arm at a time.

---

## 3b. Rerun viewer (one window for everything)

There is **one** Rerun window for the whole cell, opened by the TUI's live
viewer and reused by everything else (**v** restarts the viewer; closing the
Rerun window is harmless, it is reopened).

- **Always**: the robot (URDF following the real joints), the camera on the
  flange (hand-eye) with its frustum and live image, and the **Live camera +
  ArUco** view (one colour per marker id, also drawn in 3D).
- **Console** (bottom right, next to **Status**): every message the TUI shows —
  command output, robot agent, live viewer, self-tests — under
  `/console/<source>` (`cmd` = the running command and the self-tests, `robot` = the robot agent, `viewer`, `tui`), with a level
  (ERROR / WARN / INFO) the view can filter. Messages printed before the Rerun
  window was up are sent as soon as it is. `SPECTRA_RERUN_CONSOLE=0` turns the
  mirror off.
- **Acquisition** (run / preview / verify) adds, in the same recording and the
  same layout: planned poses, target cube, collision boxes, a coloured border per
  phase on the live image (yellow moving, blue centring, orange settling, white
  flash + "CAPTURE n/N", green saved) and a **Last capture** view. When it ends
  the layout goes back to the cell view.
- **Calibration**: the chessboard preview is mirrored into the Live camera view.
- **Vision** run on this PC streams live into the same window as its own
  recording. **Vision / Registration / Validation** results (also from Mufasa:
  the `.rrd` files are downloaded) are opened with **o** / *Open results in
  Rerun* (or `uv run spectra show-results`), each as its own recording: pick
  it in the viewer's recording list (left panel). *Cell layout* returns to the
  live cell view.
- Memory: live images are half-resolution JPEG, the robot is logged only when it
  moves, and the viewer drops the oldest data past its memory cap.

## 4. Pipelines

Run them from **1 Run** (or with the commands shown).

**Parameters of a pipeline**: select it in 1 Run and its settings are listed
under its options, filled in from `configs/default.yaml` — e.g. for Vision:
sample, date, Mufasa on/off, model and its variant / conditioning, ArUco
dictionary and marker size, scale source, bundle adjustment, surface grid and
resolution; then collapsed **Advanced** sections with every other key of the
selected model, ArUco, surface, … (built from the code, so a new key shows up by
itself). A changed row turns amber and:

- normally applies to the **next runs only**: it is passed as `--set key=value`
  (visible in the command line) and the YAML is not touched;
- rows tagged **→ yaml** are written to `default.yaml` before the run (a diff is
  shown first, Cancel runs nothing): the acquisition settings (the acquisition
  reads its section from the file), the ArUco marker size (it sets the scale:
  `--set` refuses it on purpose) and everything of Calibration.

Changes are shared by the pipelines (the model chosen under Vision is the one
Registration and Full use). **↺ Reset** goes back to the saved values,
**Save as defaults…** writes the changes to `default.yaml`.

Settings come from `configs/default.yaml`; the general ones (and the layers of
poses of the acquisition) are also edited in **3 Setup**: change the
fields (changed rows turn amber), **Check**, then **Save…** shows the diff and
writes the file (only the changed lines, comments kept, a backup in
`configs/.backup/`). Commands always use the **saved** file. **Edit YAML**
opens the whole file in `$EDITOR`; the Setup tab reloads it when it changes.

| Button | Command | Robot moves? | Needs |
|---|---|---|---|
| Camera calibration | `spectra calibrate` | **you** move it (drag mode) | robot + camera, chessboard fixed on the table |
| Acquisition | `spectra acquire` | **yes** | calibration done, URDF + meshes, markers around the sample |
| Preview of poses | `spectra acquire preview` | no | as Acquisition |
| Vision | `spectra vision` | no | acquired sample, GPU (Mufasa or CUDA here) |
| Registration | `spectra registration` | no | vision results + HSI cube |
| Validation | `spectra validate` | no | vision (+ registration) of a phantom sample |
| Validation summary | `spectra validate summary` | no | previous validations |
| Full pipeline | `spectra full` | if `acquisition` is in `stages` | everything of its stages |
| Quick look (HF Space) | `spectra space` | no | acquired sample, internet; images go to a **public** server |

### Quick look on the Hugging Face Space (no GPU, no Mufasa)

`spectra space` sends `DATA/input_vision/<sample>/rgb/` to the public
VGGT-Omega demo (huggingface.co/spaces/facebook/vggt-omega, same checkpoint as
`vision.backend: vggt_omega`) and shows the result in Rerun: about 30 s for a
dozen images. The demo only returns a viewer file (GLB): a filtered coloured
point cloud and the cameras. The camera poses are recovered exactly from it,
and the scene is put in the robot base frame in metres (Sim3 fitted to the
robot's camera centres). The fit errors (mm, deg) are printed and saved in
`summary.json`, which gives a rough check of the acquisition.

It is **a visual check only**: no depth maps or intrinsics come back, so there
is no ArUco scale, no surface and no registration. Results go to
`RESULTS/<date>/<sample>/vggt_omega-space/` (`scene.glb`, `cameras.npz`,
`scene.rrd`, `summary.json`). The images stay on Meta's server, so only send
data that is allowed to leave the institution.

In the TUI (1 Run → *Quick look*): a **"☁ Data leaves this PC"** dialog
says how many images of which sample go to which Space, before anything is
sent (Cancel is the default). While it runs, the **Progress** card shows each
step — connect · upload · reconstruct on HF · read result · align to robot ·
Rerun · done — with notifications when the images leave and when the result is
back. The result appears in the Rerun window as its own recording.
**Last HF result** re-shows the newest result of the sample in Rerun
without uploading anything. From the terminal, `spectra space` asks the same
question (`--yes` skips it). Useful options: `--max-views N`,
`--conf 30` (keep more points), `--glb file.glb` (re-show a downloaded result
without uploading), `--space you/your-copy` (a private duplicate of the Space).
Needs `uv sync --inexact --extra space` once.

### Camera calibration (once per camera mounting)

Hand-eye (camera → flange) + intrinsics, then validation. The controller's
active tool must be `acquisition.robot.tool` (0 = bare flange). The chessboard
must not move from the first to the last view.

- ~30 views: move the robot by hand, frame the board, keep still,
  **Enter** saves, **q/Esc** ends — in the **OpenCV window** (click it first).
  The same preview is mirrored in Rerun; the Progress card counts the views.
- Vary orientation a lot: tilt in every direction + roll around the optical axis.
- Then intrinsics → hand-eye → ~20 NEW validation views, automatically.
- Output: `DATA/camera_calibration_gc1020c/output/` (`cam2gripper.txt`,
  `intrinsics/intrinsics_opencv.json`). Good: reprojection < 1 px, hand-eye
  std of a few mm.

### Acquisition (the robot moves)

Recommended order:

1. **Live camera** (always in Rerun) — set the focus ring to the maximum `focus` value.
2. `spectra acquire verify` — after changing calibration, Euler convention or
   marker size (robot still).
3. **Preview of poses** — planned poses in Rerun, robot still.
4. **Acquisition** — speed `acquisition.robot.vel` (keep it low), E-stop at hand.

Output: `DATA/input_vision/<sample>/` (images, flange poses, camera parameters).
If the camera drops, the run waits up to 10 min and resumes at the same pose.

### Vision / Registration / Validation

- With `mufasa.enabled: true` they run on the Mufasa cluster: needs SSH access
  (`mufasa.host`, `mufasa.user`, `mufasa.ssh_key_path` **on this laptop**) and
  the repo set up there. Results are downloaded to `RESULTS/<date>/<sample>/`.
- With `mufasa.enabled: false` they run here and need a CUDA GPU (not available
  on a Mac): keep Mufasa on.
- Registration needs the vision outputs and the HSI cube of the sample.
- Validation works on phantom samples (`T1_…`, `T2_…`) against
  `DATA/validation/`.

### Full pipeline

Runs the stages in `stages:` on `sample_name`. Before the robot moves it checks
that the rest can run (Mufasa login or GPU). Remove `acquisition` from `stages`
to re-run vision/registration on a sample already acquired.

---

## 5. Troubleshooting

| Symptom | Fix |
|---|---|
| *No route to host* | Local Network permission of the terminal app; restart hsl/herdr from it |
| net/robot red | `sudo spectra/scripts/net_up.sh` / `spectra\scripts\net_up.ps1` (adapter re-plugged or reboot) |
| net/camera red | the "GC1020C Camera" network service must be active on the adapter |
| robot red, port 20003 | controller still booting, or cable; check its LED on the switch |
| safety code ≠ 0 | clear errors in the web UI, or `spectra acquire reset` |
| camera: incomplete frames | `acquisition.camera.gc1020c.packet_size: 1500` |
| camera busy | another program streams from it (Vimba/arv viewer, another TUI command) |
| collision / viz missing URDF | `uv run python spectra/scripts/get_fairino_urdf.py` (pinned files from Fairino's GitHub) |
| ROBOT amber "agent connecting…" for long | the controller answers ping but not RPC: still booting, or another program holds it; see 5 Logs → agent |
| CAMERA stays amber after a command | the viewer could not take the camera back: **v** restarts it |
| MUFASA red | Polimi LAN / VPN, and `mufasa.ssh_key_path` must exist **on this PC** |
| buttons greyed out in 2 Robot | hover them: robot not connected, or a pipeline owns the arm (stop it with **x**) |
| what works / what doesn't? | **4 Tests**: *Safe (no motion)* runs every check that does not move the arm; results are saved in `DATA/logs/selftest_*.json` |

- **Robot joints read 0 / the robot looks folded in Rerun**: the controller sends
  its live state to one program only. SpectraBreast shares it between its own
  processes (`spectra/robot_link.py`), but another PC or program connected to
  the robot (e.g. a second laptop) takes it: disconnect that one. Commands that
  need the state refuse to start without it.
- **⇅ NetSet** (top bar) runs the network script with administrator rights
  (macOS password dialog, Ubuntu `pkexec`, Windows UAC): use it after plugging
  the switch adapter.
