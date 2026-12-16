// Unified control web front-end — plain JS, no build step (same philosophy
// as docs/index.html; this is course material students read and run).
//
// Everything here goes through the ONE call surface, ControlService, via
// the JSON-over-WebSocket transport in legged_gym/control/transport.py.
// This file never talks to RobotAdapter/PolicySupervisor directly — see
// HANDOFF_control_web.md §5 for why that boundary matters.

let ws = null;
let latestStatus = null;
let lastStatusJSON = null; // dedupe key — status() pushes at ~10Hz whether or not anything changed
let msgId = 1;
let keymap = {};
let keyByPolicy = {}; // policy name -> shortcut key, recomputed on every render from LIST POSITION
let policyByKey = {}; // inverse of keyByPolicy, for keydown dispatch — see recomputePolicyShortcuts()
let renderedPolicyNames = null; // policies list actually painted into the DOM right now
let policyListExpanded = false; // false = only the first POLICY_VISIBLE_COUNT rows are shown;
                                 // toggled by the "Show all" button, survives re-renders (drag
                                 // reorder, status pushes) until the user collapses it again
let metricListExpanded = false; // same idea as policyListExpanded, but for the Result panel's
                                 // metric list — survives stepping between policies with ↑/↓
let renderedTrainingJobsKey = null; // like renderedPolicyNames — dedupe key excluding elapsed_s
                                     // (elapsed_s would otherwise change on every ~10Hz status
                                     // push while a job is running and force a DOM rebuild every tick)
let trainingCatalog = null; // {tasks, base_policies} — fetched once per connection via training_catalog
let keysArmed = true; // true whenever no drawer is open over the simulator —
                       // keyboard shortcuts must not fire while reading Docs
                       // (e.g. arrow-key scrolling shouldn't drive the
                       // robot); see openDrawer()/closeDrawer() below

// ---- Simulator is a permanent base layer ----
// Two earlier approaches both failed here: (1) tab-switching the Simulator
// out of view left its viser <iframe> alive and rendering forever in the
// background — the CPU/GPU contention from that is what originally made the
// page unresponsive; (2) destroying/recreating that iframe on tab switch (to
// fix #1) backfired worse — tearing down a live WebGL context synchronously
// froze the renderer hard (~180% CPU, unresponsive 40+ seconds) under real
// host load. DO NOT hide, resize, or remove the Simulator's iframe on
// navigation. It is mounted once at boot and never touched again. Docs (and,
// later, Real-robot) are drawers that slide in OVER it instead — see
// index.html's .drawer CSS — so the simulator view itself never changes.
let viserPort = null; // filled in from /config at boot

let simMounted = false;
let serverGone = false; // set on a lost socket: the next hello reloads the 3D view and the lab
function mountSimIframe() {
  if (!viserPort || simMounted) return;
  simMounted = true;
  const iframe = document.createElement('iframe');
  // ?darkMode forces viser's own color scheme client-side. Its Python-side
  // equivalent (ViserServer.gui.configure_theme(dark_mode=True)) is also set
  // server-side (see viser_viewer.py) but is a persisted *message* the client
  // applies asynchronously after connecting — this URL flag is read at first
  // paint, so the panel never flashes light before flipping dark.
  iframe.src = `http://localhost:${viserPort}/?darkMode`;
  $('#view-sim').appendChild(iframe);
}

const $ = (sel) => document.querySelector(sel);
const panel = $('#panel');
const footer = $('#footer');
const connDot = $('#conn-dot');
const activeLabel = $('#active-label');
function escapeHtml(v) {
  return String(v).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
activeLabel.addEventListener('click', async (e) => {
  const span = e.target.closest('.policy-copy');
  if (!span) return;
  const name = span.dataset.name;
  try {
    await navigator.clipboard.writeText(name);
  } catch {
    // Non-secure context (page opened by LAN IP, not localhost): the
    // Clipboard API is unavailable there, fall back to a hidden textarea.
    const ta = document.createElement('textarea');
    ta.value = name; ta.style.position = 'fixed'; ta.style.opacity = '0';
    document.body.appendChild(ta); ta.select(); document.execCommand('copy'); ta.remove();
  }
  policyCopiedAt = performance.now();
  span.insertAdjacentHTML('afterend', '<span class="copied-flash">copied ✓</span>');
});
const policyList = $('#policy-list');

const chkPush = $('#chk-push');
const chkAutoCmd = $('#chk-auto-cmd');
const chkLocalControl = $('#chk-local-control');
const simPushDir = $('#sim-push-dir');
const chkEpisodeTimeout = $('#chk-episode-timeout');
const episodeTimeoutRow = $('#episode-timeout-row');
const episodeTimeoutS = $('#episode-timeout-s');
const commandSection = document.querySelector('section[data-section="command"]');
const stimuliSection = document.querySelector('section[data-section="stimuli"]');
const motionSection = document.querySelector('section[data-section="motion"]');
// Whether THIS backend has a velocity command at all — see applyStatus().
// Starts true so nothing is gated before the first status arrives (every
// Genesis/real backend supports it; only mjlab's tracking task doesn't).
let commandSupported = true;
// Starts false (opposite of commandSupported's default): most sessions
// (Genesis, real) don't support motion clips at all, and this only flips
// true once a status push actually says so — see applyStatus() below.
let motionSupported = false;
const hudVx = $('.hud-vx');
const hudVy = $('.hud-vy');
const hudYaw = $('.hud-yaw');
const speedLimitSlider = $('#speed-limit-slider');
const speedLimitVal = $('#speed-limit-val');
const speedLimitWarning = $('#speed-limit-warning');
const heightCommandRow = $('#height-command-row');
const heightSlider = $('#height-slider');
const heightVal = $('#val-height');
// Fourth command channel (target base height, m). null on tasks whose
// command term has no height channel (every Genesis task, mjlab tracking,
// and the plain velocity tasks) — the slider row stays hidden and
// set_command is sent with the original three fields.
let commandHeight = null;
// Crouch/stand keys (keymap.json 'height' actions): a tap sets this target
// to one end of the trained height range and frame() glides commandHeight
// toward it at HEIGHT_GLIDE_RATE, then it STAYS there (a latch, like a
// shooter's crouch toggle). null = no glide in progress.
let heightRange = null;
let heightTarget = null;
const HEIGHT_GLIDE_RATE = 0.35; // m/s: 0.72 -> 0.40 m in ~0.9 s
// Click-to-copy on the active policy name (Status block): when the copy
// happened, so the ~10 Hz label re-render keeps showing the confirmation.
let policyCopiedAt = 0;
// Fifth/sixth channels: [left, right] hand closure (Rugiar-G1Edu-Hands).
// null on tasks without a grip channel, so set_command never carries it.
const gripCommandRow = $('#grip-command-row');
const gripSliders = [$('#grip-left-slider'), $('#grip-right-slider')];
const gripVals = [$('#val-grip-left'), $('#val-grip-right')];
let commandGrip = null;

// ---- transition overlay: family switch / fresh local training start ----
// Both can make viser stall or drop its WS connection for several seconds
// (see the module docstring reference to Genesis's global once-per-process
// state) with otherwise zero visual cue besides the footer/console. One
// card, two modes (see index.html's block comment on #transition-overlay):
// showLoadingOverlay() is purely informational for something already in
// flight (a family switch's reconnect, or a training run that already
// started) — single "Got it" dismiss, no way to undo something that
// already happened. showConfirmOverlay() (Switch/Cancel, nothing sent
// until confirmed) exists for a future disruptive-but-cancelable action
// that needs an explicit "yes, do it" gate — family switch used to be one,
// but that just meant clicking through two stacked modals (ask, then load)
// for one action; the loading overlay's own full-page block (see its CSS)
// already covers "don't let me fat-finger this" well enough on its own.
const transitionOverlay = $('#transition-overlay');
const transitionMessage = $('#transition-message');
const transitionSpinner = $('#transition-spinner');
const transitionAccept = $('#transition-accept');
const transitionCancel = $('#transition-cancel');
let transitionAutoHideTimer = null;
let transitionOnConfirm = null; // set only while the CONFIRM mode is up

function showConfirmOverlay(message, onConfirm) {
  transitionMessage.textContent = message;
  transitionSpinner.hidden = true;
  transitionCancel.hidden = false;
  transitionAccept.hidden = false;
  transitionAccept.textContent = 'Switch';
  transitionOnConfirm = onConfirm;
  transitionOverlay.hidden = false;
}

// dismissible=false hides the "Got it" button entirely -- for something
// that WILL close itself once actually done (e.g. a family switch's
// reconnect, via hideTransitionOverlay() in connect()'s ws.onopen), letting
// the operator dismiss it manually just exposes the raw, ungated mid-switch
// UI (footer reconnecting, panel updating piecemeal) that this overlay
// exists to hide in the first place -- there's nothing useful to do here
// but wait. Defaults to true for actually-informational-only loads (e.g.
// distillation started in the background) that have nothing left to wait
// for on THIS page.
function showLoadingOverlay(message, dismissible = true) {
  transitionMessage.textContent = message;
  transitionSpinner.hidden = false;
  transitionCancel.hidden = true;
  transitionAccept.hidden = !dismissible;
  transitionAccept.textContent = 'Got it';
  transitionOnConfirm = null;
  transitionOverlay.hidden = false;
}

function hideTransitionOverlay() {
  transitionOverlay.hidden = true;
  transitionOnConfirm = null;
  if (transitionAutoHideTimer) { clearTimeout(transitionAutoHideTimer); transitionAutoHideTimer = null; }
}

// Reconnect for the Simulator view (Family panel's ↻ button, and the
// post-family-switch auto-reload below) — viser's own WS connection can be
// left dead with no automatic way to recover it (viser doesn't retry a
// fully-dead connection on its own). Reloading it is a real WebGL
// teardown/rebuild that competes with the sim for the SAME CPU (Genesis
// runs on CPU here, see system_info) — doing this WHILE the new process is
// still mid-startup once visibly degraded the robot's control loop (steps
// starting, then stalling) on a loaded host. That's why the family-switch
// auto-reload below waits for our own WS to have already reconnected AND
// settled (config re-fetched) before firing, instead of doing this the
// instant the switch is requested — by then the new process is confirmed
// up and serving, not still mid-boot.
function reloadSimViewer() {
  const simIframe = document.querySelector('#view-sim iframe');
  if (simIframe && viserPort) simIframe.src = `http://localhost:${viserPort}/?darkMode`;
}
$('#btn-reload-sim').addEventListener('click', reloadSimViewer);

transitionAccept.addEventListener('click', () => {
  // In LOADING mode this is just "Got it" (transitionOnConfirm is null)
  // — dismiss and nothing else. In CONFIRM mode, run the action THEN
  // dismiss, rather than leaving the confirm buttons up while it runs.
  const confirmed = transitionOnConfirm;
  hideTransitionOverlay();
  if (confirmed) confirmed();
});
transitionCancel.addEventListener('click', hideTransitionOverlay);
let draggingCommand = false; // true while the user has a command HUD grabbed —
                              // suppresses syncing FROM status() pushes so the
                              // drag doesn't fight the server echo

let commandRanges = null; // {vx:[lo,hi], vy:[lo,hi], yaw:[lo,hi]} from /config — the
                           // exact envelope this policy was trained across (see
                           // SimAdapter.set_command); ramping/mouse-look never drive
                           // past these bounds

// Sign→direction conventions (body frame, ROS REP-103: x fwd, y left, z up):
//   +vx = forward (w),  +vy = strafe LEFT (a),  +yaw = turn LEFT/CCW (ArrowLeft)
// HUD fills: vx up=+, vy left=+, yaw CCW=+. Verified against keymap.json signs
// and app.js mouse-look comment ("yaw+ means turn left").

// ---- WASD + mouse-look "cruise" movement ----
// GTA-style analog feel from digital keyboard input: holding a movement key
// accelerates that axis toward whichever end of its trained range the key
// points at; releasing it decelerates smoothly back to zero, like letting
// go of the stick/gas rather than holding a set speed. Both use frame-rate-
// independent exponential decay so the feel is identical regardless of
// refresh rate. Only active in manual mode — while "Random Movement" is on,
// the server drives these axes itself and the HUDs are a read-only display
// (see the `auto` check in frame() and applyStatus()).
const ACCEL_RATE = 6.0; // 1/s — approach rate toward a held target (higher = snappier build-up)
const DECEL_RATE = 4.0; // 1/s — coast-down rate toward zero after release
let lastFrameT = null;
let lastSendT = 0;
let cmdDirty = false;
const heldMoveKeys = new Set(); // keys currently held down, not tapped
let cruiseVx = 0, cruiseVy = 0, cruiseYaw = 0; // the single source of truth for
                                                // the manual command — HUDs,
                                                // WASD, and mouse-look all read
                                                // and write these same three
let mouseLookActive = false;
// When false, this page stops driving the velocity command at all — no
// keyboard/drag/mouse-look input is applied, and the "sync from server"
// path in applyStatus() always wins (see its activelyDriving check) instead
// of racing another client's command against this page's own decel-to-zero
// coast. Flip off whenever a different client (MCP server, gamepad, a
// home-made controller) is the one actually driving.
let localControlEnabled = true;
// True while the velocity command on the server came from ANOTHER client
// (agility_pilot.py, the rugiar MCP, a second tab) and this page has not
// touched it since. The local decel-to-zero coast must not run then: it
// would ramp that client's command to zero and fight it every frame.
let commandFromElsewhere = false;

function send(method, params = {}) {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  // A restart teleports the robot back to its spawn pose — whatever race is
  // in flight (countdown or timed run) no longer means anything against the
  // new position. Covers the user's own Restart click, the automatic
  // restart connect() fires after a family switch, AND armRace()'s own
  // re-home — see onRestartTriggered()'s docstring for why re-arming a
  // fresh countdown lives here instead of being duplicated per call site.
  if (method === 'restart') onRestartTriggered();
  ws.send(JSON.stringify({ method, params, id: msgId++ }));
}

// send() is fire-and-forget (its reply is ignored — the next status push is
// the source of truth, per the comment at the bottom of onmessage). The
// Create Policy form needs an actual reply (the catalog to render the form,
// or a job id / error from starting training), so it gets its own
// promise-based call() that tracks replies by id.
let pendingCalls = {}; // id -> {resolve, reject}

function call(method, params = {}) {
  return new Promise((resolve, reject) => {
    if (!ws || ws.readyState !== WebSocket.OPEN) { reject(new Error('not connected')); return; }
    const id = msgId++;
    pendingCalls[id] = { resolve, reject };
    ws.send(JSON.stringify({ method, params, id }));
  });
}

// Bits of /config that can differ after a family switch relaunches the
// server for a different task — called once at boot() and again after any
// reconnect that followed a family switch (see connect()'s ws.onopen).
function applyRuntimeConfig(config) {
  // Clamp the HUDs (and, via commandRanges, the arrow keys) to the exact
  // velocity envelope this policy was trained across (env_cfg.commands.ranges
  // — see SimAdapter.set_command), not an arbitrary UI guess.
  if (config.command_ranges) {
    commandRanges = config.command_ranges;
  }

  // Height is optional even within a velocity-command task: only the
  // height-capable env publishes a `height` range (see
  // _command_ranges() in rugiar_driver_mjlab.py). Hide the slider row
  // rather than showing a control the server would reject.
  heightRange = config.command_ranges?.height || null;
  heightCommandRow.hidden = !heightRange;
  updateKeyLegend();
  if (!heightRange) heightTarget = null;
  if (heightRange) {
    heightSlider.min = heightRange[0];
    heightSlider.max = heightRange[1];
    if (commandHeight == null) commandHeight = heightRange[1];
    commandHeight = Math.max(heightRange[0], Math.min(heightRange[1], commandHeight));
    if (document.activeElement !== heightSlider) {
      heightSlider.value = commandHeight;
      heightVal.textContent = commandHeight.toFixed(2);
    }
  } else {
    commandHeight = null;
  }

  const gripRange = config.command_ranges?.grip || null;
  gripCommandRow.hidden = !gripRange;
  if (gripRange) {
    if (commandGrip == null) commandGrip = [gripRange[0], gripRange[0]];
    gripSliders.forEach((s, i) => {
      s.min = gripRange[0];
      s.max = gripRange[1];
      if (document.activeElement !== s) s.value = commandGrip[i];
      gripVals[i].textContent = Number(commandGrip[i]).toFixed(2);
    });
  } else {
    commandGrip = null;
  }

  const cameraSection = $('#camera-section');
  const cameraFeed = $('#camera-feed');
  if (config.camera_enabled) {
    // Cache-bust: a family switch relaunches the whole server process (see
    // switch_family()'s docstring), which kills the old MJPEG connection
    // this <img> was reading from. Browsers don't retry a broken
    // multipart/x-mixed-replace stream on their own, so without a fresh
    // src (even pointing at the same URL) the feed stays frozen/broken
    // forever after switching families — this is what fixes that.
    cameraFeed.src = `/camera.mjpg?t=${Date.now()}`;
    cameraSection.hidden = false;
  } else {
    // The new family may not have been launched with --camera even if the
    // old one was — hide the section rather than leave a dead <img> up.
    cameraSection.hidden = true;
    cameraFeed.removeAttribute('src');
  }

  const depthCameraSection = $('#depth-camera-section');
  const depthCameraFeed = $('#depth-camera-feed');
  if (config.depth_camera_enabled) {
    depthCameraFeed.src = `/depth.mjpg?t=${Date.now()}`;
    depthCameraSection.hidden = false;
  } else {
    depthCameraSection.hidden = true;
    depthCameraFeed.removeAttribute('src');
  }

  initRaceMode(config);
}

function connect() {
  // When --token is set on the server (see swap_experiment.py --real / -h),
  // it's never served up automatically — the operator shares a link like
  // http://<host>:<port>/?token=... out of band (same mechanism a
  // home-made controller uses, see docs/index.html §13), and this page
  // just forwards its own query string onto the socket.
  const token = new URLSearchParams(location.search).get('token');
  const url = `ws://${location.host}/ws${token ? `?token=${encodeURIComponent(token)}` : ''}`;
  ws = new WebSocket(url);
  ws.onopen = () => {
    footer.textContent = 'connected'; connDot.className = 'ok';
    // Covers BOTH a family switch and a motion switch — both relaunch the
    // whole server process (see switch_family()'s and switch_motion()'s
    // docstrings) and share this one in-flight flag/overlay on purpose,
    // see the Motion panel's own comment block above familyButtonRow's
    // motion counterpart, motionButtonRow().
    const wasSwitchingFamily = familySwitchInFlight;
    familySwitchInFlight = false;
    sayHello();
    refreshTrainingCatalog();
    refreshSystemInfo();
    refreshKaggleQuota();
    refreshFamilyList();
    if (motionSupported) refreshMotionList();
    // A family/motion switch relaunches the whole server process (see
    // switch_family()'s/switch_motion()'s docstrings) — command ranges and
    // camera availability can differ for it, and the camera feed needs a
    // fresh src to reconnect (see applyRuntimeConfig()), and the Motion
    // panel's `current` clip needs re-fetching (motionSupported alone
    // doesn't flip on a same-backend switch, so applyStatus()'s own
    // refetch-on-flip wouldn't otherwise catch this). A routine reconnect
    // (network hiccup, same process still running) has nothing new to
    // fetch here, so this only runs after an actual switch.
    if (wasSwitchingFamily) {
      // The new process's active policy defaults to whichever local
      // checkpoint happens to load first
      // and hasn't taken a single control step yet — restart() (env.reset())
      // puts the robot at a known-good default pose/episode state instead of
      // wherever the sim happened to spawn it, and now also resyncs viser's
      // camera tracking on the backend (see resync_camera_tracking()) — the
      // "have to press R / toggle Track robot after switching" reported
      // after this same reconnect used to require both by hand.
      send('restart');
      fetch('/config').then((r) => r.json()).then(applyRuntimeConfig)
        .catch((e) => console.warn('config refresh after family switch failed:', e.message))
        .finally(() => {
          hideTransitionOverlay();
          // See reloadSimViewer()'s docstring for why this waits until here
          // (WS reconnected + config settled) instead of firing the instant
          // the switch was requested. A further short delay past that point
          // gives the new process a beat to finish its own first few sim
          // steps before also paying the WebGL teardown/rebuild cost.
          setTimeout(reloadSimViewer, 1500);
        });
    }
  };
  ws.onclose = () => {
    footer.textContent = 'disconnected — retrying…';
    connDot.className = 'bad';
    // A relaunch (another training stage, family or clip) or a dropped server: say so over the
    // panel until the new server has answered hello again.
    const stage = latestStatus && latestStatus.relaunching_for_stage;
    if (!serverGone) {
      serverGone = true;
      const ov = document.getElementById('boot-overlay');
      if (ov) {
        ov.querySelector('.boot-title').textContent = stage
          ? `Rebuilding the simulator for stage ${stage}…` : 'Reconnecting to the robot…';
        bootStep('socket', 'run'); bootStep('state', 'wait', 'Robot state'); bootStep('train', 'wait');
        ov.hidden = false;
      }
    }
    setTimeout(connect, 1000);
  };
  ws.onerror = () => { connDot.className = 'bad'; };
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id != null && pendingCalls[msg.id]) {
      const { resolve, reject } = pendingCalls[msg.id];
      delete pendingCalls[msg.id];
      if ('error' in msg) reject(new Error(msg.error)); else resolve(msg.result);
      return;
    }
    if (msg.method === 'status') {
      // status() pushes at ~10Hz REGARDLESS of whether anything changed —
      // most ticks are identical to the last one. Skip all DOM work on a
      // dupe: this loop is what keeps the page usable even when the host
      // is under heavy CPU/memory pressure (see HANDOFF_control_web.md).
      const json = ev.data;
      if (json !== lastStatusJSON) {
        lastStatusJSON = json;
        applyStatus(msg.result);
      }
    } else if ('error' in msg) {
      console.error('ControlService error:', msg.error);
    }
    // Command replies (id-keyed) aren't otherwise handled — the next
    // status push (≤100ms later) is the source of truth for UI state.
  };
}

function policyButtonRow(name, active) {
  const row = document.createElement('div');
  row.className = 'policy-row';
  row.dataset.policy = name;

  const handle = document.createElement('span');
  handle.className = 'drag-handle';
  handle.setAttribute('aria-label', 'Reorder');
  handle.title = 'Drag to reorder — shortcut keys follow position (top = 0)';
  handle.textContent = '⋮⋮';
  row.appendChild(handle);

  const btn = document.createElement('button');
  btn.className = 'policy-btn' + (name === active ? ' active' : '');
  const label = document.createElement('span');
  label.textContent = name;
  btn.appendChild(label);
  const key = keyByPolicy[name];
  if (key) {
    const cap = document.createElement('span');
    cap.className = 'keycap';
    cap.textContent = key;
    btn.appendChild(cap);
  }
  btn.onclick = () => send('request_switch', { name });
  row.appendChild(btn);

  // Opens the rich info popup (§ policy info) — everything this session
  // knows about how `name` came to exist: the exact command, what it was
  // cloned from, entropy_coef/reward weight overrides, file paths, and (for
  // anything trained through this UI) the parsed noise-std/reward/episode-
  // length trend. This is the pivot the "Done" training-job cards used to
  // half-cover — see renderTrainingJobs()'s docstring for why those cards
  // no longer stick around once a policy exists.
  const info = document.createElement('button');
  info.className = 'policy-info-btn';
  info.type = 'button';
  info.textContent = '⚙';
  info.title = `Neuro lab — "${name}": its neurons live, stimuli, experiments, training`;
  // The ⚙ opens the neuro lab (web/lab.js): the whole page, control on top. Its
  // header's Config button still opens this dock for rename and provenance.
  info.onclick = (e) => { e.stopPropagation(); if (window.openLab) window.openLab(name); else openPolicyInfo(name); };
  row.appendChild(info);

  // No keyboard shortcut, no auto-confirm — discarding a policy deletes its
  // checkpoint file, and this UI already deliberately dropped its one
  // irreversible keybinding once before (the E-STOP key). Disabled for the
  // active policy client-side too (not just server-side, which also
  // enforces it) so the reason it's unavailable is visible, not a
  // surprise error after clicking.
  const del = document.createElement('button');
  del.className = 'policy-delete-btn';
  del.type = 'button';
  del.textContent = '✕';
  del.title = name === active
    ? "Can't delete the active policy — switch to another one first"
    : `Delete "${name}" — removes it from this list and deletes its checkpoint file. Cannot be undone.`;
  del.disabled = name === active;
  del.onclick = (e) => {
    e.stopPropagation();
    if (!window.confirm(`Delete policy "${name}"? This removes it from the list and deletes its checkpoint file on disk — cannot be undone.`)) return;
    del.disabled = true;
    call('delete_policy', { name }).then(() => {
      // The Policies list itself refreshes from the next status push
      // (status.policies already won't include `name`); the Clone-from
      // catalog is a separate fetch that isn't part of that push, so it
      // needs its own refresh or it'd keep offering a deleted checkpoint.
      refreshTrainingCatalog();
    }).catch((err) => {
      del.disabled = false;
      window.alert(`Couldn't delete "${name}": ${err.message}`);
    });
  };
  row.appendChild(del);

  return row;
}

// ---- policy order + shortcut assignment ----
// Shortcuts are NOT tied to a policy's name (keymap.json used to do that) —
// they're tied to POSITION in this drag-reorderable list, so reordering is
// the rebind UI: top slot is always '0', then '9' down to '1' for the rest.
// Capped at 10 policies for now (one digit key per slot); anything beyond
// that just has no shortcut.
const POLICY_ORDER_KEY = 'giar.policyOrder.v1';
const POLICY_SHORTCUT_KEYS = ['0', '9', '8', '7', '6', '5', '4', '3', '2', '1'];

// Collapsed by default to match the shortcut cap above — the first 10 slots
// are the only ones with a keycap anyway, so anything past that is already
// "extra" and belongs behind "Show all" rather than pushing the Policies
// panel taller than its neighbors (Live Telemetry etc).
const POLICY_VISIBLE_COUNT = 10;

function loadPolicyOrder() {
  const raw = localStorage.getItem(POLICY_ORDER_KEY);
  if (!raw) return null;
  try { return JSON.parse(raw); } catch { return null; }
}

function savePolicyOrder(names) {
  localStorage.setItem(POLICY_ORDER_KEY, JSON.stringify(names));
}


// Renaming a policy must not silently bump it to the bottom of the drag
// order (and therefore lose its shortcut key, which is position-based —
// see the comment above) just because its old name no longer matches
// anything in the saved list. Swap the name in place instead of leaving
// the stale entry for applyPolicyOrder() to filter out and re-append.
function renamePolicyOrder(oldName, newName) {
  const saved = loadPolicyOrder();
  if (!saved) return;
  const idx = saved.indexOf(oldName);
  if (idx === -1) return;
  saved[idx] = newName;
  savePolicyOrder(saved);
}

// Applies the saved drag order on top of the backend's raw name list —
// names the user has never seen before (a fresh --policy) land at the end
// in backend order; names the user deleted just drop out here for free.
// Newest first (José, 2026-12-09: "ordena las policies por antigüedad, las más nuevas arriba"):
// status.policy_created gives each policy's creation time; the saved drag order only breaks ties
// and places the ones with no known date, after the dated ones.
function applyPolicyOrder(rawNames, created) {
  const byDrag = savedPolicyOrder(rawNames);
  if (!created) return byDrag;
  const rank = new Map(byDrag.map((n, i) => [n, i]));
  const t = (n) => (created[n] == null ? -Infinity : created[n]);
  return [...rawNames].sort((a, b) => (t(b) - t(a)) || (rank.get(a) - rank.get(b)));
}

function savedPolicyOrder(rawNames) {
  const saved = loadPolicyOrder();
  if (!saved) return rawNames;
  const rawSet = new Set(rawNames);
  const ordered = saved.filter((n) => rawSet.has(n));
  const orderedSet = new Set(ordered);
  for (const name of rawNames) {
    if (!orderedSet.has(name)) ordered.push(name);
  }
  return ordered;
}

function recomputePolicyShortcuts(names) {
  keyByPolicy = {};
  policyByKey = {};
  names.forEach((name, i) => {
    const key = POLICY_SHORTCUT_KEYS[i];
    if (!key) return;
    keyByPolicy[name] = key;
    policyByKey[key] = name;
  });
}

function renderPolicyList(names, active) {
  recomputePolicyShortcuts(names);
  policyList.innerHTML = '';
  const visibleCount = policyListExpanded ? names.length : POLICY_VISIBLE_COUNT;
  names.slice(0, visibleCount).forEach((name) => {
    policyList.appendChild(policyButtonRow(name, active));
  });

  const hiddenCount = names.length - POLICY_VISIBLE_COUNT;
  if (hiddenCount > 0) {
    const toggle = document.createElement('button');
    toggle.type = 'button';
    toggle.className = 'policy-show-all-btn';
    toggle.textContent = policyListExpanded ? 'Show fewer' : `Show all (${names.length})`;
    toggle.onclick = () => {
      policyListExpanded = !policyListExpanded;
      renderPolicyList(names, latestStatus?.active);
    };
    policyList.appendChild(toggle);
  }

  // Ordered by age when the server sends dates: a drag would snap back at the next refresh.
  if (!latestStatus?.policy_created) initPolicyDrag();
}

const familyList = $('#family-list');
let familySwitchInFlight = false;
let familyListExpanded = false; // "Show all" toggle -- see renderFamilyList()

// A family switch kills THIS process and relaunches a new one for the
// chosen task (see ControlService.switch_family()'s docstring — Genesis
// can't rebuild its scene in-process). Row click uses send() (fire-and-
// forget), never call(): the switch itself drops the socket, so a
// call() awaiting a reply would hang forever (pendingCalls aren't
// cleaned up on close).
function familyButtonRow(name, current, hasPolicies) {
  const row = document.createElement('div');
  row.className = 'policy-row';
  const btn = document.createElement('button');
  btn.className = 'policy-btn' + (name === current ? ' active' : '');
  btn.textContent = name;
  // The race track (start/finish lines, spawn rotation — see
  // default_race_props()/RACE_SPAWN_ROT in legged_gym/utils/props.py) and
  // rough_terrain's paver field (default_rough_terrain_props(), same spawn
  // rotation) have only been set up and tested against g1 so far; block
  // switching away from either while active rather than risk landing on
  // scenery that doesn't match the new family.
  const raceBlocked = (currentScenario === 'race' || currentScenario === 'rough_terrain') && name !== 'g1';
  btn.disabled = name === current || familySwitchInFlight || !hasPolicies || raceBlocked;
  if (!hasPolicies) btn.title = `No trained policies for '${name}' yet — train one first`;
  else if (raceBlocked) btn.title = "Race/rough terrain mode is g1-only for now";
  btn.onclick = () => {
    // Used to confirm ("Switch to family X?") THEN show a separate loading
    // overlay -- two modals back to back for one action. A family switch is
    // reversible (switch again if it was a misclick) and the loading overlay
    // already blocks the whole page (see its CSS comment), so the confirm
    // step wasn't preventing much -- go straight to the one loading overlay.
    familySwitchInFlight = true;
    // Not dismissible: this closes itself once the switch is actually done
    // (hideTransitionOverlay() in connect()'s ws.onopen) -- see
    // showLoadingOverlay()'s docstring for why a manual dismiss here would
    // just expose the raw mid-switch UI instead of skipping anything real.
    showLoadingOverlay(
      `Switching to family "${name}"… reconnecting (10-20s). This page reconnects and reloads the simulator view on its own once it's back.`,
      false);
    send('switch_family', { task: name });
  };
  row.appendChild(btn);
  return row;
}

function renderFamilyList(families) {
  if (!families) return;
  familyList.innerHTML = '';
  // Collapsed (default): only tasks with at least one trained local policy
  // -- switch_family() itself rejects the rest server-side, and this repo
  // registers ~20 tasks across several unrelated robot bodies (G1, Go2, K1,
  // Tron1), so showing the full list by default is mostly noise, not
  // options. "Show all" reveals every registered task anyway (disabled/
  // greyed for the ones with no policy yet) -- useful for seeing what's
  // available to train next, per the Create Policy panel's own task list.
  const withPolicies = families.tasks.filter((name) =>
    name === families.current || (families.policies_per_task[name] || []).length > 0);
  const names = familyListExpanded ? families.tasks : withPolicies;
  names.forEach((name) => {
    const hasPolicies = name === families.current || (families.policies_per_task[name] || []).length > 0;
    familyList.appendChild(familyButtonRow(name, families.current, hasPolicies));
  });

  const hiddenCount = families.tasks.length - withPolicies.length;
  if (hiddenCount > 0) {
    const toggle = document.createElement('button');
    toggle.type = 'button';
    toggle.className = 'policy-show-all-btn';
    toggle.textContent = familyListExpanded ? 'Show fewer' : `Show all (${families.tasks.length})`;
    toggle.onclick = () => {
      familyListExpanded = !familyListExpanded;
      renderFamilyList(families);
    };
    familyList.appendChild(toggle);
  }
}

function refreshFamilyList() {
  call('list_families').then(renderFamilyList).catch((e) => {
    console.warn('list_families unavailable:', e.message);
  });
}

// ---- Motion panel (mjlab's Rugiar-G1-Mimic only — see applyStatus()'s
// capabilities.motion gate above) ----
// A motion switch is a process relaunch, exactly like a family switch (see
// ControlService.switch_motion()'s docstring) -- so it deliberately reuses
// familySwitchInFlight/the SAME loading overlay/reconnect handling
// (connect()'s ws.onopen 'wasSwitchingFamily' branch) rather than a second,
// parallel in-flight flag and transition mechanism. That branch's restart()
// + /config refresh + sim-viewer reload apply just as much after a motion
// switch (fresh env, robot back at a known pose) as after a family switch.
const motionList = $('#motion-list');

function motionButtonRow(clip, current) {
  const row = document.createElement('div');
  row.className = 'policy-row';
  const btn = document.createElement('button');
  const isCurrent = clip.path === current;
  btn.className = 'policy-btn' + (isCurrent ? ' active' : '');
  btn.disabled = isCurrent || familySwitchInFlight;
  // Deliberately NOT gated on clip.has_policy — unlike familyButtonRow's
  // hasPolicies disable, previewing a policy-less clip's reference-motion
  // ghost (against whatever's active, even 'damping') is the whole point
  // of this panel, see HANDOFF_mimic_motion_library_ux.md item 2.
  btn.textContent = clip.name;
  if (!clip.has_policy) {
    const badge = document.createElement('span');
    badge.className = 'tele-badge no_policy';
    badge.textContent = 'no policy';
    badge.title = `No local policy trained against '${clip.name}' yet — preview it anyway; the `
      + `reference-motion ghost plays regardless of what's driving the robot.`;
    btn.appendChild(document.createTextNode(' '));
    btn.appendChild(badge);
  }
  btn.onclick = () => {
    familySwitchInFlight = true;
    showLoadingOverlay(
      `Switching to motion "${clip.name}"… reconnecting (10-20s). This page reconnects and reloads `
      + `the simulator view on its own once it's back.`,
      false);
    send('switch_motion', { path: clip.path });
  };
  row.appendChild(btn);
  return row;
}

function renderMotionList(data) {
  if (!data) return;
  motionList.innerHTML = '';
  (data.clips || []).forEach((clip) => {
    motionList.appendChild(motionButtonRow(clip, data.current));
  });
  if (!data.clips || data.clips.length === 0) {
    const empty = document.createElement('p');
    empty.className = 'field-hint';
    empty.textContent = 'No reference-motion clips found under resources/reference_motion/unitree_g1/mjlab_run/.';
    motionList.appendChild(empty);
  }
  // Cached and reused by the Create Policy panel's own motion-clip picker
  // (see populateTrainMotionSelect()) — same list_motions() response, no
  // second endpoint needed (S11 explicitly reuses this one).
  motionClipsCache = data.clips || [];
  populateTrainMotionSelect();
}

function refreshMotionList() {
  call('list_motions').then(renderMotionList).catch((e) => {
    console.warn('list_motions unavailable:', e.message);
  });
}

// ---- Create Policy panel's motion-clip picker (S11) — reuses list_motions()
// via motionClipsCache above rather than a second fetch/endpoint. Only shown
// for a task whose task_defaults() reports needs_motion_file (see
// refreshTaskFieldVisibility()), which is what mjlab_train.py itself requires
// (docs/mjlab_training_contract.md §2) — computed generically off the task's
// own cfg.commands, not a name check, so a future tracking task not named
// "Rugiar-G1-Mimic" gets this picker for free too.
let motionClipsCache = [];

function populateTrainMotionSelect() {
  const prev = trainMotion.value;
  trainMotion.innerHTML = '<option value="">&mdash; pick a clip &mdash;</option>';
  for (const clip of motionClipsCache) {
    const opt = document.createElement('option');
    opt.value = clip.path;
    opt.textContent = clip.has_policy ? clip.name : `${clip.name} (no policy trained yet)`;
    trainMotion.appendChild(opt);
  }
  if (motionClipsCache.some((c) => c.path === prev)) trainMotion.value = prev;
}

function onPolicyReorder() {
  // While collapsed, only the visible rows exist in the DOM to drag — any
  // names hidden behind "Show all" aren't part of this drag at all, so
  // splice them back in (in their prior relative order) rather than let
  // them silently fall out of the saved order.
  const visibleNames = [...policyList.querySelectorAll('.policy-row')].map((r) => r.dataset.policy);
  const rawNames = latestStatus?.policies || [];
  const visibleSet = new Set(visibleNames);
  const hiddenNames = applyPolicyOrder(rawNames, latestStatus?.policy_created).filter((n) => !visibleSet.has(n));
  const names = [...visibleNames, ...hiddenNames];
  savePolicyOrder(names);
  // Re-render (rather than patch in place) so the keycaps painted on each
  // row immediately reflect the new position -> key assignment.
  renderPolicyList(names, latestStatus?.active);
}

function initPolicyDrag() {
  makeSortable(policyList, '.policy-row', ':scope > .drag-handle', onPolicyReorder);
}

// ---- Factory remote panel ----
// A drawing of the robot's factory remote (Unitree G1 wireless remote) with
// what each control does for the ACTIVE policy, from web/remote_profiles.json
// (by_policy -> by_task -> default). Lets you learn the remote in sim before
// holding the real one. Drawn from a photo of the real remote (see
// remoteSvg()).
let remoteProfiles = null;
let remoteRenderedKey = null;
const REMOTE_ORDER = ['left_stick', 'right_stick_x', 'right_stick_y', 'Y', 'X', 'A', 'B',
  'L1', 'L2', 'R1', 'R2', 'up', 'down', 'left', 'right', 'start', 'select', 'F1', 'F2'];
const REMOTE_NAMES = {
  left_stick: 'L stick', right_stick_x: 'R stick ↔', right_stick_y: 'R stick ↕',
  up: 'D-pad ↑', down: 'D-pad ↓', left: 'D-pad ←', right: 'D-pad →', start: 'START', select: 'SELECT',
  F2: 'F3',
};

function remoteSvg() {
  // Traced from a front photo of the real remote (José, 2026-12-05): a
  // wide handheld whose middle is a black ribbed tray holding the
  // button-combo sticker. Left grip: stick on top, D-pad below it, SELECT
  // and F1 under the D-pad, PG/ST LEDs. Right grip: stick on top, X/Y/A/B
  // diamond below it, BT/DL LEDs, F3 and START. L1/L2 and R1/R2 sit on the
  // top edge (drawn peeking above it). The SDK names the F3 key's bit F2
  // (deploy_real/common/remote_controller.py), so its control id stays F2.
  const key = (id, cx, cy, w, h, text) =>
    `<g data-ctl="${id}"><rect class="ctl" x="${cx - w / 2}" y="${cy - h / 2}" width="${w}" height="${h}" rx="${Math.min(w, h) / 2.6}"/><text class="ctl-text" x="${cx}" y="${cy}">${text}</text><title></title></g>`;
  const face = (id, cx, cy) =>
    `<g data-ctl="${id}"><circle class="ctl" cx="${cx}" cy="${cy}" r="10"/><text class="ctl-text face" x="${cx}" y="${cy}">${id}</text><title></title></g>`;
  const pill = (id, cx, cy, label) =>
    `<g data-ctl="${id}"><rect class="ctl" x="${cx - 12}" y="${cy - 5.5}" width="24" height="11" rx="5.5"/><title></title></g>
     <text class="remote-print" x="${cx}" y="${cy + 15}">${label}</text>`;
  const shoulder = (id, x, y, w, text) =>
    `<g data-ctl="${id}"><rect class="ctl" x="${x}" y="${y}" width="${w}" height="13" rx="5"/><text class="ctl-text" x="${x + w / 2}" y="${y + 6.5}">${text}</text><title></title></g>`;
  const stick = (cx, cy, idX, idY) => `
    <circle cx="${cx}" cy="${cy}" r="25" fill="#262c31" stroke="#15191c"/>
    <circle cx="${cx}" cy="${cy}" r="21" fill="#1c2125"/>
    <g data-ctl="${idX}"><line class="axis" x1="${cx - 19}" y1="${cy}" x2="${cx + 19}" y2="${cy}"/><title></title></g>
    <g data-ctl="${idY}"><line class="axis" x1="${cx}" y1="${cy - 19}" x2="${cx}" y2="${cy + 19}"/><title></title></g>
    <circle cx="${cx}" cy="${cy}" r="8" fill="#0f1215" stroke="#3a434b" stroke-dasharray="1.5 1.2" pointer-events="none"/>
    <circle cx="${cx}" cy="${cy}" r="3" fill="#2a3138" pointer-events="none"/>`;
  const led = (x, y, label, left) =>
    `<rect x="${x}" y="${y - 1}" width="8" height="2" rx="1" fill="#8fb6cc" opacity=".7"/>
     <text class="remote-print small" x="${left ? x - 4 : x + 12}" y="${y}" text-anchor="${left ? 'end' : 'start'}">${label}</text>`;
  const sticker = [0, 1, 2, 3, 4, 5, 6, 7].map((i) =>
    `<line x1="138" y1="${62 + i * 9}" x2="${194 - (i % 3) * 8}" y2="${62 + i * 9}" stroke="#7c858d" stroke-width="1.6"/>
     <line x1="${206}" y1="${62 + i * 9}" x2="${260 - (i % 2) * 10}" y2="${62 + i * 9}" stroke="#7c858d" stroke-width="1.6"/>`).join('');
  const ribs = Array.from({ length: 12 }, (_, i) =>
    `<line x1="${119 + i * 1.1}" y1="34" x2="${119 + i * 1.1}" y2="150" stroke="#2a2f33" stroke-width=".6"/>
     <line x1="${269 + i * 1.1}" y1="34" x2="${269 + i * 1.1}" y2="150" stroke="#2a2f33" stroke-width=".6"/>`).join('');
  return `<svg viewBox="0 0 400 210" role="img" aria-label="Unitree G1 remote">
    <defs>
      <linearGradient id="remote-shell-grad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0" stop-color="#5d656c"/><stop offset=".6" stop-color="#4b5359"/><stop offset="1" stop-color="#3b4248"/>
      </linearGradient>
      <marker id="remote-arrow" viewBox="0 0 6 6" refX="3" refY="3" markerWidth="4" markerHeight="4" orient="auto-start-reverse">
        <path d="M0,0 L6,3 L0,6 z" fill="currentColor"/></marker>
    </defs>
    ${shoulder('L2', 30, 2, 58, 'L2')}${shoulder('L1', 40, 13, 58, 'L1')}
    ${shoulder('R2', 312, 2, 58, 'R2')}${shoulder('R1', 302, 13, 58, 'R1')}
    <path class="shell" d="M52,24 H348 C378,24 392,40 392,74 V150 C392,190 376,206 348,206 C322,206 308,190 294,172 C286,163 278,160 266,160 H134 C122,160 114,163 106,172 C92,190 78,206 52,206 C24,206 8,190 8,150 V74 C8,40 22,24 52,24 Z"/>
    <rect x="114" y="30" width="172" height="124" rx="5" fill="#141719" stroke="#0b0d0e"/>
    ${ribs}
    <rect x="132" y="46" width="136" height="90" rx="2" fill="#0a0c0d" stroke="#8a939a" stroke-width=".8"/>
    <line x1="200" y1="50" x2="200" y2="132" stroke="#8a939a" stroke-width=".6"/>
    <rect x="138" y="51" width="40" height="3" fill="#c9d0d6"/><rect x="206" y="51" width="44" height="3" fill="#c9d0d6"/>
    ${sticker}
    <g fill="#9aa3aa">${[0, 1, 2, 3].map((i) => `<circle cx="${170 + i * 7}" cy="168" r="1.2"/>`).join('')}</g>
    <rect x="200" y="164" width="16" height="7" rx="3" fill="#b8473f" stroke="#5e1e1a"/>
    ${stick(58, 64, 'left_stick', 'left_stick')}
    ${stick(342, 72, 'right_stick_x', 'right_stick_y')}
    ${key('up', 78, 104, 15, 13, '▲')}${key('down', 78, 136, 15, 13, '▼')}${key('left', 61, 120, 15, 13, '◀')}${key('right', 95, 120, 15, 13, '▶')}
    ${led(106, 144, 'PG', true)}${led(106, 152, 'ST', true)}
    ${pill('select', 46, 160, 'SELECT')}${pill('F1', 82, 166, 'F1')}
    ${face('Y', 330, 112)}${face('X', 311, 128)}${face('B', 349, 128)}${face('A', 330, 144)}
    ${led(286, 146, 'BT', false)}${led(286, 154, 'DL', false)}
    ${pill('F2', 318, 170, 'F3')}${pill('start', 354, 176, 'START')}
  </svg>`;
}

function resolveRemoteProfile(status) {
  if (!remoteProfiles) return null;
  const id = remoteProfiles.by_policy?.[status.active]
    || remoteProfiles.by_task?.[status.current_task] || remoteProfiles.default;
  const prof = remoteProfiles.profiles?.[id];
  return prof ? { id, ...prof } : null;
}

function remoteHighlight(ctl, on) {
  document.querySelectorAll(`#remote-pad [data-ctl="${ctl}"] .ctl, #remote-pad [data-ctl="${ctl}"] .axis`)
    .forEach((el) => el.classList.toggle('hot', on));
  document.querySelectorAll(`#remote-legend li[data-ctl="${ctl}"]`).forEach((el) => el.classList.toggle('hot', on));
}

function renderRemotePanel(status) {
  const pad = document.getElementById('remote-pad');
  if (!pad || !remoteProfiles || !status) return;
  const key = `${status.current_task}|${status.active}`;
  if (key === remoteRenderedKey) return;
  remoteRenderedKey = key;
  const prof = resolveRemoteProfile(status);
  if (!pad.firstChild) {
    pad.innerHTML = remoteSvg();
    pad.querySelectorAll('[data-ctl]').forEach((g) => {
      g.addEventListener('mouseenter', () => remoteHighlight(g.dataset.ctl, true));
      g.addEventListener('mouseleave', () => remoteHighlight(g.dataset.ctl, false));
    });
  }
  const title = document.getElementById('remote-title');
  const real = document.getElementById('remote-real');
  const legend = document.getElementById('remote-legend');
  if (!prof) { title.textContent = 'No remote mapping for this policy.'; real.textContent = ''; legend.innerHTML = ''; return; }
  title.textContent = prof.title || prof.id;
  const realText = { wired: 'on the robot', planned: 'planned', sim_only: 'sim only' }[prof.real] || prof.real;
  real.innerHTML = `<span class="badge ${escapeHtml(prof.real)}">${escapeHtml(realText)}</span>`
    + escapeHtml(prof.real === 'wired' ? `Runner: ${prof.runner || 'deploy_real/'}` : (prof.real_note || ''));
  const controls = { ...prof.controls };
  const runner = (prof.real === 'wired' || prof.real === 'planned') ? (remoteProfiles.runner || {}) : {};
  for (const [k, v] of Object.entries(runner)) if (!controls[k]) controls[k] = { ...v, runner: true };
  // Reset every control, then light the mapped ones.
  pad.querySelectorAll('[data-ctl]').forEach((g) => {
    const c = controls[g.dataset.ctl];
    g.querySelectorAll('.ctl, .axis').forEach((el) => {
      el.classList.toggle('on', !!c && !c.danger);
      el.classList.toggle('danger', !!c && !!c.danger);
    });
    const t = g.querySelector('title');
    if (t) t.textContent = c ? `${REMOTE_NAMES[g.dataset.ctl] || g.dataset.ctl}: ${c.label} — ${c.detail}${c.keys ? ` (keyboard: ${c.keys})` : ''}` : `${REMOTE_NAMES[g.dataset.ctl] || g.dataset.ctl}: unused by this policy`;
  });
  legend.innerHTML = '';
  for (const id of REMOTE_ORDER) {
    const c = controls[id];
    if (!c) continue;
    const li = document.createElement('li');
    li.dataset.ctl = id;
    if (c.danger) li.classList.add('danger');
    if (c.runner) li.classList.add('runner');
    li.title = c.detail || '';
    li.innerHTML = `<span class="rl-ctl">${escapeHtml(REMOTE_NAMES[id] || id)}</span>`
      + `<span class="rl-label">${escapeHtml(c.label)}</span>`
      + (c.keys ? `<span class="rl-keys">${escapeHtml(c.keys)}</span>` : '');
    li.addEventListener('mouseenter', () => remoteHighlight(id, true));
    li.addEventListener('mouseleave', () => remoteHighlight(id, false));
    legend.appendChild(li);
  }
  if (!legend.children.length) legend.innerHTML = '<li>The sticks and buttons do nothing with this policy.</li>';
}

fetch('/remote_profiles.json').then((r) => r.json()).then((j) => {
  remoteProfiles = j;
  if (latestStatus) renderRemotePanel(latestStatus);
}).catch((e) => console.warn('remote_profiles.json unavailable:', e.message));

function applyStatus(status) {
  // Captured before latestStatus is overwritten below — used just after to
  // detect an active-policy change from ANY source (row click, keyboard
  // shortcut, another connected client) and follow it in the info dock.
  const previousActive = latestStatus?.active;
  latestStatus = status;
  ingestLiveRewards(status);
  renderRemotePanel(status);

  // Loading a page never changes the robot (docs/web_architecture_review.md 6.1): the policy
  // that is driving is the server's, not this browser's memory of it.
  applyFamilyProfile(status.current_task);

  let color = status.ramping ? '🟡' : '🟢';
  if (status.safety_tripped) color = '🔴';
  // Shows FAMILY (task) + active policy together — the family is the more
  // useful at-a-glance fact (which family/experiment is running), and the
  // active policy is already highlighted in the Policies list below (see
  // policyButtonRow's `.active` class), but repeating it here removes any
  // doubt during/after a family switch or a fresh page load, when the
  // Policies list may take a moment to paint or be scrolled out of view.
  let text = `${color} ${escapeHtml(status.current_task ?? '—')}`;
  if (status.active) {
    // Click to copy: policy names are long and hard to spell, and they are
    // what you paste into a chat/issue to say "start from this one".
    text += ` · <span class="policy-copy" data-name="${escapeHtml(status.active)}" title="Click to copy the policy name">${escapeHtml(status.active)}</span>`;
    if (performance.now() - policyCopiedAt < 1500) text += '<span class="copied-flash">copied ✓</span>';
  }
  if (status.paused) text += ' (paused)';
  activeLabel.innerHTML = `<span id="conn-dot" class="${connDot.className}"></span>${text}`;

  // The policy list itself rarely changes (only when --policy set or the
  // active/pending name changes) — rebuilding it from scratch every push
  // is wasted DOM churn, so only touch it when the visible set changed.
  // Display order (and therefore shortcut assignment) is the user's saved
  // drag order, not the raw backend order — see applyPolicyOrder().
  const rawNames = status.policies || [];
  const namesKey = rawNames.join(' ') + ' ' + status.active;
  if (namesKey !== renderedPolicyNames) {
    renderedPolicyNames = namesKey;
    renderPolicyList(applyPolicyOrder(rawNames, status.policy_created), status.active);
  }

  // Keep the info dock following the active policy: if it's open and was
  // showing whatever used to be active, and the switch happened (row
  // click, keyboard shortcut, another client — anything, not just the
  // dock's own ↑/↓ nav, which already does this itself via stepPolicyInfo),
  // reload it onto the new active policy. Doesn't fire if the dock is
  // pinned to inspect a DIFFERENT, non-active policy opened via its ⓘ
  // button — that stays put, matching the existing "inspecting != running"
  // behavior documented on stepPolicyInfo().
  if (policyInfoOpen && status.active !== previousActive && policyInfoCurrentName === previousActive) {
    openPolicyInfo(status.active);
  }

  $('#btn-pause').firstChild.textContent = status.paused ? 'Resume ' : 'Pause ';
  const power = $('#robot-power');
  power.disabled = false;
  power.classList.toggle('stopped', !!status.paused);
  power.textContent = status.paused ? '▶ PLAY ROBOT' : '■ STOP ROBOT';
  power.title = status.paused ? 'The robot is frozen and nothing is computed. Go on from here.'
    : 'Freeze the robot: no simulation, no network, almost no computer use. A training goes on (it has its own STOP).';

  const restartAvailable = status.capabilities?.restart !== false;
  const restartBtn = $('#btn-restart');
  restartBtn.disabled = !restartAvailable;
  restartBtn.title = restartAvailable ? '' : `not available on backend "${status.backend}"`;

  // episode_timeout_s is absent on adapters that don't support it (e.g. a
  // not-yet-built RealAdapter path) — hide the whole control rather than
  // showing a toggle that would just NotImplementedError on click.
  const timeoutSupported = 'episode_timeout_s' in status;
  chkEpisodeTimeout.closest('.toggle-row').style.display = timeoutSupported ? '' : 'none';
  if (timeoutSupported) {
    const enabled = status.episode_timeout_s != null;
    chkEpisodeTimeout.checked = enabled;
    episodeTimeoutRow.hidden = !enabled;
    if (enabled && document.activeElement !== episodeTimeoutS) {
      episodeTimeoutS.value = status.episode_timeout_s;
    }
  }


  // operator_speed_limit is absent on adapters that don't support it (e.g.
  // RealAdapter — see ControlService.set_operator_speed_limit's docstring
  // on why that's deliberate, not a gap to fill). speedLimitFraction (used
  // by smoothAxis's ramp target, see there) is kept in sync here on every
  // status push — this is a MIRROR of the server's own enforced value, not
  // a second source of truth: set_command() re-clamps server-side
  // regardless of what this page displays.
  const speedLimitSupported = 'operator_speed_limit' in status;
  speedLimitSlider.closest('.field-row').style.display = speedLimitSupported ? '' : 'none';
  if (speedLimitSupported) {
    speedLimitFraction = status.operator_speed_limit;
    speedLimitWarning.hidden = speedLimitFraction <= 1.0;
    if (document.activeElement !== speedLimitSlider) {
      speedLimitSlider.value = Math.round(speedLimitFraction * 100);
      speedLimitVal.textContent = `${Math.round(speedLimitFraction * 100)}%`;
    }
  }

  const realTab = document.querySelector('nav button[data-drawer="real"]');
  const realPlaceholder = $('#real-placeholder');
  if (status.backend === 'real') {
    realTab.disabled = false;
    realPlaceholder.textContent = '';
  } else {
    realTab.disabled = true;
    realTab.title = `backend is "${status.backend}" — connect a real robot to enable this view`;
    realPlaceholder.textContent = `Real-robot view unavailable: current backend is "${status.backend}".`;
  }

  // Same "absent means this adapter doesn't support it" convention as
  // episode_timeout_s / operator_speed_limit above (see
  // ControlService.status(), which only emits these keys when the adapter
  // itself exposes them). A motion-TRACKING backend — mjlab's
  // Rugiar-G1-Mimic via MjlabAdapter — has no velocity command and no
  // domain-randomization stimuli at all: the "command" IS the reference
  // motion clip baked into the loaded policy. Hide those two panels rather
  // than leave live-looking HUDs that would answer every drag with a
  // NotImplementedError. Nothing here is backend-NAME-specific: any future
  // adapter that omits the same keys gets the same treatment for free.
  commandSupported = 'command' in status;
  commandSection.hidden = !commandSupported;
  stimuliSection.hidden = !('random_events' in status);
  applyTwoSticks(status);

  // Same "absent/false means unsupported" convention as command/
  // random_events above, but read from status.capabilities (adapter-
  // declared, see MjlabAdapter.capabilities' docstring) rather than a
  // top-level status key — list_motions()/switch_motion() are an
  // mjlab-only concept (Genesis has no reference-motion command term at
  // all), so this is what gates the whole Motion panel's visibility.
  const motionSupportedNow = status.capabilities?.motion === true;
  motionSection.hidden = !motionSupportedNow;
  if (motionSupportedNow && !motionSupported) {
    // Flipped on (fresh connect, or a family switch landed on a
    // motion-capable task) — fetch the clip list now rather than waiting
    // for something else to trigger it.
    refreshMotionList();
  }
  motionSupported = motionSupportedNow;

  let auto = false;
  if (status.random_events) {
    chkPush.checked = status.random_events.push_robots;
    if (document.activeElement !== simPushDir) simPushDir.value = status.random_events.push_dir || '';
    auto = status.random_events.auto_commands;
    chkAutoCmd.checked = auto;
  }
  // While auto, the HUDs are a read-only display of what the sim is doing on
  // its own; while a race countdown is locking movement (raceControlsLocked()
  // — see armRace() in the race-mode block below), they're locked so a false
  // start isn't possible; while manual, they're live input controls. Runs
  // unconditionally (not just inside the random_events branch above) so the
  // race lock still applies on backends that don't support random_events.
  [hudVx, hudVy, hudYaw].forEach((el) => { el.classList.toggle('disabled', auto || raceControlsLocked()); });
  // Only sync FROM the server when nothing is actively driving the command
  // right now — otherwise this would fight a held key, an in-progress drag,
  // the mouse-look pad, or (in manual mode) the local decel-to-zero coast
  // with a ~100ms-stale echo of what we just sent. This sync is
  // intentionally immediate (no damping) — direct drag and server echo
  // must both feel 1:1, with no added lag; only accel/decel get smoothing.
  const activelyDriving = localControlEnabled &&
    (draggingCommand || heldMoveKeys.size > 0 || mouseLookActive || (!auto && !isSettled() && !commandFromElsewhere));
  if (status.command && !activelyDriving) {
    if (status.command.vx !== cruiseVx || status.command.vy !== cruiseVy || status.command.yaw !== cruiseYaw) {
      commandFromElsewhere = true;
    }
    cruiseVx = status.command.vx;
    cruiseVy = status.command.vy;
    cruiseYaw = status.command.yaw;
    if (status.command.height != null) {
      commandHeight = status.command.height;
      if (document.activeElement !== heightSlider) {
        heightSlider.value = commandHeight;
        heightVal.textContent = commandHeight.toFixed(2);
      }
    }
    if (status.command.grip != null) {
      commandGrip = status.command.grip.slice();
      gripSliders.forEach((s, i) => {
        if (document.activeElement !== s) s.value = commandGrip[i];
        gripVals[i].textContent = Number(commandGrip[i]).toFixed(2);
      });
    }
    updateCommandUI();
  }

  followWatchedRun(status.training_jobs || []);
  renderTrainingJobs(status.training_jobs || []);
  renderTelemetry(status.telemetry);
  onRaceTelemetry();
  onRoughTerrainFall(status);
  onObstacleCourseFall(status);
  onAgilityCourseFall(status);
}

// ---- live telemetry panel ----
// See ControlService._telemetry()'s own docstring: each entry already
// carries its own source/label/note/unit, so this is pure rendering, no
// per-variable knowledge duplicated here — a new telemetry field just
// shows up automatically.
const telemetryBody = $('#telemetry-body');

// Fixed decimal places (toFixed) already keeps digit COUNT constant; the
// remaining source of horizontal jitter is the sign — "-0.033" is one
// character wider than "0.033" — so a value crossing zero was shifting
// everything after it in the row. Reserving a sign column (a leading
// space for non-negative numbers) keeps every number the same width
// regardless of sign.
function padNum(v) {
  const s = v.toFixed(3);
  return v < 0 ? s : ` ${s}`;
}

function formatTeleValue(value, unit) {
  if (value == null) return '–';
  if (Array.isArray(value)) return `[${value.map(padNum).join(', ')}] ${unit}`;
  return `${padNum(value)} ${unit}`;
}

function renderTelemetry(telemetry) {
  if (!telemetry) {
    telemetryBody.innerHTML = '<p class="field-hint">Waiting for data&hellip;</p>';
    return;
  }
  // Update existing rows/cells in place rather than rebuilding the DOM —
  // the label/badge/note text never changes tick to tick, only the value,
  // so only the value node's textContent needs to touch the layout at all.
  // (One-time: clear the "Waiting for data…" placeholder on first arrival.)
  if (!telemetryBody.dataset.ready) {
    telemetryBody.innerHTML = '';
    telemetryBody.dataset.ready = '1';
  }
  for (const [key, t] of Object.entries(telemetry)) {
    let row = telemetryBody.querySelector(`.tele-row[data-key="${key}"]`);
    if (!row) {
      row = document.createElement('div');
      row.className = 'tele-row';
      row.dataset.key = key;
      const labelRow = document.createElement('div');
      labelRow.className = 'tele-label-row';
      const label = document.createElement('span');
      label.className = 'tele-label';
      label.textContent = t.label;
      const badge = document.createElement('span');
      badge.className = `tele-badge ${t.source}`;
      badge.textContent = t.source === 'sensor' ? 'sensor' : 'sim';
      labelRow.append(label, badge);
      const val = document.createElement('span');
      val.className = 'tele-val';
      row.appendChild(labelRow);
      row.appendChild(val);
      if (t.note) {
        const note = document.createElement('p');
        note.className = 'tele-note';
        note.textContent = t.note;
        row.appendChild(note);
      }
      telemetryBody.appendChild(row);
    }
    row.querySelector('.tele-val').textContent = formatTeleValue(t.value, t.unit);
  }
}

// ---- race mode: "321 Ready!" countdown, timer, finish-line detection ----
// The button itself shows/auto-arms per readyButtonVisible, which any
// scenario can opt into (see Scenario.ready_button_visible/
// ready_button_armed_by_default in legged_gym/utils/scenarios.py) — only
// finish-line detection is actually race-specific (raceTrackLength is only
// ever non-null when /config's scenario is "race" — see
// default_race_props()/RACE_TRACK_LENGTH in
// legged_gym/utils/props.py for the start/finish line geometry this
// mirrors, and RACE_FAIL_HOLD_S there for why hitting the crash mat no
// longer snaps the robot back to spawn on its own — see check_termination()
// in legged_robot.py). The countdown/footer/finish-party live in an HTML
// overlay painted over the simulator (#race-hud) rather than inside
// viser's own scene — viser's <iframe> is a different origin (see
// mountSimIframe()), so this page has no DOM access into it. #race-hud
// itself is always in the DOM (never hidden); only its children toggle
// independently — see the CSS comment on #race-hud for why a bare
// #id{display:...} rule on a hidden-toggled element is a trap (it silently
// beats [hidden]).
//
// State is split in two, deliberately: `raceArmed` (the "321 Ready!"
// toggle — does R currently re-arm a fresh countdown or just reset the
// robot?) and `raceState` (idle/countdown/running/finished — what THIS one
// run is doing right now). Armed survives across runs; raceState resets
// every run. This is also the seam for other scenarios later (per-scenario
// rules will replace what armRace()/startRaceCountdown()/finishRace() do,
// not how the arm toggle or the restart hook work) — see armRace()'s
// docstring.
//
// Distance is measured from wherever the robot is when "GO" fires (not
// from the world-origin start line itself) so a race still times correctly
// even in the odd case the robot wasn't actually re-homed — normally it
// always is, since arming sends a restart first (see armRace()).
// RACE_TRACK_LENGTH meters of progress along -x (the track's own axis, see
// RACE_SPAWN_ROT) is what counts as reaching the finish line, matching how
// far the start and finish props are actually placed apart. The robot
// keeps moving/simulating past that point — only the clock and distance
// readout stop.

let currentScenario = null; // 'default' | 'ball' | 'race' | 'rough_terrain' | null, from /config's "scenario"

// Mirrors legged_gym/control/run_recorder.py's RECORDED_SCENARIOS — the three
// scenarios INNOVATON actually grades. Gates the start_run/end_run RPC calls below
// so a dev/demo scenario never opens a run directory; the server independently
// no-ops on the same set (see RunRecorder.start()), this is just to skip the
// pointless round-trip, not the actual enforcement.
const RECORDED_SCENARIOS = new Set(['race', 'obstacle_course', 'agility_course']);
// Whether the "321 Ready!" button shows at all -- per-scenario, from /config's
// "ready_button.visible" (see Scenario.ready_button_visible in legged_gym/utils/scenarios.py).
// The countdown/timer/lock mechanism itself isn't race-specific (finish-line detection
// already no-ops without a track -- see finishRace()'s raceTrackLength != null guard), so
// every gate below keys off THIS, not off currentScenario === 'race' directly.
let readyButtonVisible = false;
let raceTrackLength = null; // meters, from /config's scenario_options.track_length; null for any scenario that doesn't set one
let raceScenarioProps = []; // from /config's scenario_props -- box obstacles the Replay overlay draws top-down, see initReplay() in playReplay()
let raceArmed = false; // the "321 Ready!" toggle: does Restart re-arm a countdown?
let raceState = 'idle'; // 'idle' | 'countdown' | 'running' | 'finished' | 'fallen' — THIS run
let raceStartX = null;
let raceStartTime = null;
let raceCountdownTimer = null;
let racePartyTimer = null;
let roughTerrainFallTimer = null; // rough_terrain only — see onRoughTerrainFall()
let obstacleCourseFallTimer = null; // obstacle_course only — see onObstacleCourseFall()
let agilityCourseFallTimer = null; // agility_course only — see onAgilityCourseFall()

const raceReadyBtn = $('#btn-race-ready');
const raceReadyResult = $('#race-btn-result');
const raceCountdownWrap = $('#race-countdown-wrap');
const raceCountdownText = $('#race-countdown-text');
const raceFooter = $('#race-footer');
const raceFooterStatus = $('#race-footer-status');
const raceFooterClock = $('#race-footer-clock');
const raceFooterDist = $('#race-footer-dist');
const raceParty = $('#race-party');
const racePartyTitle = $('#race-party-title');
const raceConfetti = $('#race-confetti');
const scenarioBanner = $('#scenario-banner');
const scenarioBannerTitle = $('#scenario-banner-title');
let scenarioBannerTimer = null;
// rough_terrain's terrain is deliberately built to become unwalkable well before the
// finish line (see ROUGH_TERRAIN_MAX_STEP in legged_gym/utils/props.py) — the actual
// game there is "how far did you get, how fast", scored at the moment of a fall, not
// at a finish line nobody is expected to reach. Falls onward, this long, are held
// visible before auto-restarting: long enough to read the result, short enough to
// keep the POC's runs coming.
const ROUGH_TERRAIN_FALL_HOLD_MS = 5000;
// A second, client-side "did it fall" check alongside status.safety_tripped (see
// roughTerrainHasFallen() below) -- NOT the same test SafetyGovernor uses
// (projected_gravity.z >= threshold, see legged_gym/control/safety.py), which only
// catches tipping backward/upside-down: z stays near 0 -- not near its own upright
// value of -1, but also not near +1 -- for a fall to either SIDE or face-down, so
// that check alone was reported live as still missing real falls on rough_terrain's
// terrain (which trips a robot in every direction, not just backward). The direction-
// agnostic version: the HORIZONTAL magnitude of projected_gravity (its x/y components
// combined) is ~0 upright and grows towards ~1 lying flat, in ANY direction --
// "detectar que el ángulo de la base está muy horizontal".
const ROUGH_TERRAIN_FALL_TILT_THRESHOLD = 0.7;
// rough_terrain's scenario_options (see legged_gym/utils/scenarios.py's web_options
// for this scenario) -- null until initRaceMode() sees them, which is enough to mirror
// rough_terrain_baseline_height() client-side in roughTerrainHeightAtDistance() below.
let roughTerrainCurve = null;

// Movement inputs (WASD/arrows, HUD drags, mouse-look) check this — see
// their pointerdown/keydown guards. Restart/Pause/the 321 toggle itself are
// NOT gated by it: only driving is blocked, and only during the countdown
// (a false start shouldn't be possible), never during/after the run itself.
function raceControlsLocked() {
  return raceState === 'countdown';
}

// Movement keycaps (Move/Turn clusters only — Policy/System stay live, R
// and P must keep working during a countdown) and the mouse-look pad get a
// dimmed, unclickable look while locked. The HUD drag pads (hudVx/vy/yaw)
// use the SAME '.disabled' class but are handled inside applyStatus()
// instead — that toggle already runs on every ~10Hz status push (for the
// unrelated "auto commands" mode) and folds raceControlsLocked() into the
// same call, so a second, separately-timed toggle here would just race it.
const raceMoveClusters = document.querySelectorAll(
  '.kbd-cluster[data-label="Move"], .kbd-cluster[data-label="Turn"]');

function applyRaceControlsLockVisual() {
  const locked = raceControlsLocked();
  raceMoveClusters.forEach((el) => el.classList.toggle('race-locked', locked));
  lookPad.classList.toggle('disabled', locked);
}

function initRaceMode(config) {
  currentScenario = config.scenario ?? null;
  const btnCfg = config.ready_button || {};
  readyButtonVisible = !!btnCfg.visible;
  // Scenario-agnostic on purpose (see the comment on raceTrackLength's declaration) --
  // rough_terrain sets scenario_options.track_length exactly like race does, and
  // reuses this whole countdown/distance-HUD/finish mechanism for free. Its finish
  // line just essentially never gets reached, by design (the game there is "how far
  // did you get", not "did you finish").
  raceTrackLength = config.scenario_options?.track_length ?? null;
  raceScenarioProps = config.scenario_props ?? [];
  roughTerrainCurve = (currentScenario === 'rough_terrain' && config.scenario_options)
    ? config.scenario_options : null;
  raceReadyBtn.hidden = !readyButtonVisible;
  // Independent of readyButtonVisible -- rough_terrain/factory_*/etc also show
  // "321 Ready!" but aren't in RECORDED_SCENARIOS, so they get no Replay button.
  raceReplayBtn.hidden = !RECORDED_SCENARIOS.has(currentScenario);
  if (!readyButtonVisible) { disarmRace(); return; }
  // Property assignment (not addEventListener) so re-running this after a
  // family-switch reconnect can't stack a second handler.
  raceReadyBtn.onclick = onRaceReadyClick;
  // Scenarios like race start pre-armed (see Scenario.ready_button_armed_by_default) --
  // armRace() re-homes the robot and starts a countdown on its own, same as a manual
  // click. Scenarios that just show the button (e.g. ball) start disarmed, as before.
  if (btnCfg.armed_by_default) armRace(); else disarmRace();
}

function onRaceReadyClick() {
  if (!readyButtonVisible) return;
  if (raceArmed) disarmRace(); else armRace();
}

// "321 Ready!" arms race mode — a toggle, not a one-shot button (per
// request: "que quede apretada"). Arming re-homes the robot first (the
// track has an exact, known length — a countdown from anywhere else isn't
// a real race) and that restart is what actually starts the countdown: see
// onRestartTriggered() below, which fires for EVERY restart (this one, a
// manual R press, or the post-crash one after Restart is finally pressed)
// and starts a fresh countdown whenever raceArmed is still true. That's
// "R repite el experimento" — one flag, one hook, no separate "restart
// during a race" special case to keep in sync.
function armRace() {
  raceArmed = true;
  raceReadyBtn.classList.add('armed');
  raceReadyBtn.setAttribute('aria-pressed', 'true');
  raceReadyResult.textContent = '';
  sendRestartOnceConnected();
}

// boot() calls applyRuntimeConfig(config) -- and so initRaceMode(), and so armRace()
// for any scenario with ready_button_armed_by_default (race, rough_terrain) -- BEFORE
// it calls connect(), which is what actually creates `ws`. A plain send('restart')
// here would hit send()'s own "not connected yet" early return and silently do
// nothing: the countdown that's supposed to auto-start on page load never would,
// which surfaced as "the fall detector never detects anything" for rough_terrain --
// not a fall-detection bug, the run itself just never started. Retries briefly until
// connect()'s WebSocket is actually open, rather than firing once and giving up.
function sendRestartOnceConnected(attemptsLeft = 50) {
  if (ws && ws.readyState === WebSocket.OPEN) { send('restart'); return; }
  if (attemptsLeft <= 0) return;
  setTimeout(() => sendRestartOnceConnected(attemptsLeft - 1), 200);
}

function disarmRace() {
  raceArmed = false;
  raceReadyBtn.classList.remove('armed');
  raceReadyBtn.setAttribute('aria-pressed', 'false');
  resetRaceRun();
}

// How long the scenario-name flash stays up before it fades itself out.
const SCENARIO_BANNER_HOLD_MS = 5000;

// 'factory_handling' -> 'FACTORY HANDLING' — the scenario's own key from /config's
// "scenario" (see legged_gym/utils/scenarios.py::SCENARIOS), not a separate display
// name to keep in sync.
function formatScenarioName(name) {
  return name.replace(/_/g, ' ').toUpperCase();
}

// Flashes the current scenario's name, big and rainbow-shimmering (same treatment as
// the race countdown/finish-line title), for every scenario, not just race — requested
// directly: "cuando cargamos un scenario ... veremos en texto multicolor el nombre
// del scenario un ratito y luego se va". Hooked from onRestartTriggered() below so it
// fires on every restart (R / button / family switch / armRace's re-home), which is
// also the only moment "loading a scenario" actually shows up client-side.
function showScenarioBanner() {
  if (!currentScenario) return;
  scenarioBannerTitle.textContent = formatScenarioName(currentScenario);
  scenarioBanner.hidden = false;
  clearTimeout(scenarioBannerTimer);
  scenarioBannerTimer = setTimeout(() => { scenarioBanner.hidden = true; }, SCENARIO_BANNER_HOLD_MS);
}

// Hooked from send()'s 'restart' branch — covers the user's own Restart
// click, the automatic restart after a family switch, AND armRace()'s own
// re-home above, uniformly.
function onRestartTriggered() {
  showScenarioBanner();
  resetRaceRun();
  if (readyButtonVisible && raceArmed) {
    // A beat for the teleport to actually land server-side (and for a
    // stale pre-restart telemetry reading to age out) before the countdown
    // — and the movement-controls lock that comes with it — starts.
    raceCountdownTimer = setTimeout(startRaceCountdown, 300);
  }
}

// Clears everything about THIS run without touching raceArmed/the button's
// pressed state — armed survives a reset, that's the whole point of it.
function resetRaceRun() {
  clearTimeout(raceCountdownTimer);
  raceCountdownTimer = null;
  clearTimeout(racePartyTimer);
  racePartyTimer = null;
  // A manual Restart during the post-fall achievement hold shouldn't leave a stale
  // auto-restart timer pending — this run is already being reset.
  clearTimeout(roughTerrainFallTimer);
  roughTerrainFallTimer = null;
  clearTimeout(obstacleCourseFallTimer);
  obstacleCourseFallTimer = null;
  clearTimeout(agilityCourseFallTimer);
  agilityCourseFallTimer = null;
  // A restart landing mid-run (raceState 'countdown'/'running') means someone
  // interrupted this attempt before it finished or fell — close the open
  // recording as 'aborted' rather than leaving manifest.json's ended_at null
  // forever (finishRace()/onObstacleCourseFall()/onAgilityCourseFall() already
  // closed it themselves for the finish/fall cases, so this only fires on a
  // genuine interruption). No-op server-side if nothing's actually open.
  if (RECORDED_SCENARIOS.has(currentScenario) && (raceState === 'countdown' || raceState === 'running')) {
    send('end_run', { outcome: 'aborted' });
    markReplayPending();
  }
  raceState = 'idle';
  raceStartX = null;
  raceStartTime = null;
  raceCountdownWrap.hidden = true;
  raceFooter.hidden = true;
  raceParty.hidden = true;
  applyRaceControlsLockVisual();
}

// Restarts the .pop punch animation on every digit — just re-adding the
// class wouldn't retrigger a CSS animation already applied, hence the
// remove/reflow/re-add dance (the shimmer gradient keeps running
// underneath regardless, it's a second, always-on animation — see CSS).
function setCountdownText(text) {
  raceCountdownText.textContent = text;
  raceCountdownText.classList.remove('pop');
  void raceCountdownText.offsetWidth;
  raceCountdownText.classList.add('pop');
}

function startRaceCountdown() {
  if (!readyButtonVisible || !raceArmed || raceState === 'countdown' || raceState === 'running') return;
  raceState = 'countdown';
  raceFooter.hidden = true;
  raceParty.hidden = true;
  raceCountdownWrap.hidden = false;
  applyRaceControlsLockVisual();

  const steps = ['3', '2', '1', 'GO!'];
  let i = 0;
  setCountdownText(steps[i]);
  const step = () => {
    i += 1;
    if (i >= steps.length) { raceCountdownWrap.hidden = true; beginRace(); return; }
    setCountdownText(steps[i]);
    raceCountdownTimer = setTimeout(step, 800);
  };
  raceCountdownTimer = setTimeout(step, 800);
}

function beginRace() {
  raceState = 'running';
  raceStartTime = performance.now();
  // May come back null for a tick if telemetry hasn't pushed yet —
  // onRaceTelemetry() below re-baselines off the first non-null reading.
  raceStartX = raceCurrentX();
  raceFooterStatus.textContent = 'Racing';
  raceFooter.hidden = false;
  applyRaceControlsLockVisual();
  updateRaceFooter(0, 0);
  // The "GO!" moment — every countdown that reaches here for a graded scenario
  // opens a run recording (see legged_gym/control/run_recorder.py). team_id comes
  // from the VM's own RUGIAR_TEAM_ID env var server-side, not from this client.
  if (RECORDED_SCENARIOS.has(currentScenario)) send('start_run', { scenario: currentScenario });
}

function raceCurrentX() {
  const v = latestStatus?.telemetry?.base_pos_xy?.value;
  return Array.isArray(v) ? v[0] : null;
}

// Called from applyStatus() on every ~10Hz status push while a race is running.
function onRaceTelemetry() {
  if (raceState !== 'running') return;
  const x = raceCurrentX();
  if (x == null) return; // RealAdapter (no world-frame position), or telemetry not up yet
  if (raceStartX == null) { raceStartX = x; return; }
  const distance = raceStartX - x; // the track runs along -x from the start line
  const elapsed = (performance.now() - raceStartTime) / 1000;
  updateRaceFooter(elapsed, distance);
  if (raceTrackLength != null && distance >= raceTrackLength) finishRace(elapsed);
}

function updateRaceFooter(elapsed, distance) {
  raceFooterClock.textContent = `${elapsed.toFixed(2)}s`;
  raceFooterDist.textContent = raceTrackLength != null
    ? `${Math.max(0, distance).toFixed(1)} / ${raceTrackLength.toFixed(1)} m`
    : '';
}

// The robot keeps running/simulating past the finish line (it's headed for
// the crash mat right after it, on purpose — see RACE_FAIL_HOLD_S) — only
// the clock and distance readout actually stop, right here.
function finishRace(elapsed) {
  raceState = 'finished';
  raceFooterStatus.textContent = '\u{1F3C1} Finished';
  raceFooterDist.textContent = raceTrackLength != null
    ? `${raceTrackLength.toFixed(1)} / ${raceTrackLength.toFixed(1)} m` : '';
  raceReadyResult.textContent = `(${elapsed.toFixed(2)}s)`;
  celebrateFinish();
  if (RECORDED_SCENARIOS.has(currentScenario)) {
    send('end_run', { outcome: 'finished', metrics: { elapsed_s: elapsed, distance_m: raceTrackLength } });
    markReplayPending();
  }
}

const CONFETTI_COLORS = ['#ff3cac', '#784ba0', '#2b86c5', '#00e5a0', '#ffd93d', '#ff5e5e', '#4fd1c1'];

// `title`/`holdMs` let rough_terrain's per-fall "how far, how fast" achievement (see
// onRoughTerrainFall() below) reuse the exact same party/confetti overlay a real race
// finish uses, instead of a second parallel UI for what's visually the same moment —
// just with a different headline and a longer hold (it's the actual scoring moment
// there, not a bonus animation after scoring already happened in the footer).
function celebrateFinish(title = 'FINISHED!', holdMs = 3200) {
  racePartyTitle.textContent = title;
  raceConfetti.innerHTML = '';
  const frag = document.createDocumentFragment();
  for (let i = 0; i < 80; i++) {
    const piece = document.createElement('div');
    piece.className = 'confetti-piece';
    piece.style.left = `${Math.random() * 100}%`;
    piece.style.background = CONFETTI_COLORS[i % CONFETTI_COLORS.length];
    piece.style.animationDuration = `${1.8 + Math.random() * 1.4}s`;
    piece.style.animationDelay = `${Math.random() * 0.5}s`;
    frag.appendChild(piece);
  }
  raceConfetti.appendChild(frag);
  raceParty.hidden = false;
  clearTimeout(racePartyTimer);
  racePartyTimer = setTimeout(() => { raceParty.hidden = true; }, holdMs);
}

// Mirrors legged_gym/utils/props.py's rough_terrain_baseline_height() using the
// scenario_options this scenario's web_options exposes (see scenarios.py) — an
// approximation (it treats the row index as continuous instead of the real discrete
// tile grid) good enough to report which rough height band a fall happened in,
// without needing a server round-trip for it.
function roughTerrainHeightAtDistance(distance) {
  if (!roughTerrainCurve) return null;
  const { start_gap: startGap, track_length: trackLength, max_step: maxStep,
    curve_k: curveK, base_height: baseHeight } = roughTerrainCurve;
  const usable = trackLength - startGap;
  if (!(usable > 0)) return null;
  const frac = Math.min(1, Math.max(0, (distance - startGap) / usable));
  const extra = maxStep * (Math.exp(curveK * frac) - 1) / (Math.exp(curveK) - 1);
  return baseHeight + extra;
}

// Was status.safety_tripped alone; also ORs in a direct, direction-agnostic tilt
// check against the live telemetry as a second path to the same conclusion, per
// request ("por la inclinación, el ángulo de la base, deberíamos saber que cayó") —
// catches a fall the instant the base goes horizontal, even on a tick where
// safety_tripped hasn't latched yet, and regardless of which way it went down (see
// ROUGH_TERRAIN_FALL_TILT_THRESHOLD's own comment on why this isn't just gravity.z).
function roughTerrainHasFallen(status) {
  if (status.safety_tripped) return true;
  const g = status.telemetry?.projected_gravity?.value;
  if (!g) return false;
  const horizontalTilt = Math.hypot(g[0], g[1]); // ~0 upright, ~1 lying flat, any direction
  return horizontalTilt >= ROUGH_TERRAIN_FALL_TILT_THRESHOLD;
}

// rough_terrain's own scoring moment: the run ends the instant a fall is detected
// (see roughTerrainHasFallen()), not at a finish line the terrain is deliberately
// built to make unreachable (see ROUGH_TERRAIN_MAX_STEP's docstring in
// legged_gym/utils/props.py). Freezes distance/height/time as the "how far, how high,
// how fast" result, holds it on screen, then auto-restarts — a fresh attempt without
// anyone having to press Restart, since the whole point of this scenario is repeated
// attempts against a track that only gets harder to reason about with more tries
// watched, not fewer.
function onRoughTerrainFall(status) {
  if (currentScenario !== 'rough_terrain') return;
  if (raceState !== 'running') return;
  if (!roughTerrainHasFallen(status)) return;
  const elapsed = raceStartTime != null ? (performance.now() - raceStartTime) / 1000 : 0;
  const x = raceCurrentX();
  const distance = (raceStartX != null && x != null) ? Math.max(0, raceStartX - x) : 0;
  const height = roughTerrainHeightAtDistance(distance);
  const heightPart = height != null ? `, ${(height * 100).toFixed(0)}cm tiles` : '';
  raceState = 'fallen';
  raceFooterStatus.textContent = 'Fell';
  raceReadyResult.textContent = `(${distance.toFixed(2)}m${heightPart}, ${elapsed.toFixed(2)}s)`;
  celebrateFinish(`${distance.toFixed(2)}m${heightPart} in ${elapsed.toFixed(2)}s`,
    ROUGH_TERRAIN_FALL_HOLD_MS - 200);
  clearTimeout(roughTerrainFallTimer);
  roughTerrainFallTimer = setTimeout(() => { send('restart'); }, ROUGH_TERRAIN_FALL_HOLD_MS);
}

// obstacle_course's own scoring moment, same rules as rough_terrain's
// onRoughTerrainFall() above (requested directly: "las mismas reglas que hicimos
// para rough_terrain") -- the run ends the instant a fall is detected, not at the
// (very real, ~46m-away) finish line, since a fall against one of the 10 real
// obstacles is the far more likely outcome. Freezes distance/time as the "how far,
// how fast" result, holds it on screen, then auto-restarts — no need to press
// Restart between attempts. No height readout here (unlike rough_terrain): there's
// no monotonic difficulty curve to report a height for, just 10 fixed obstacles.
function onObstacleCourseFall(status) {
  if (currentScenario !== 'obstacle_course') return;
  if (raceState !== 'running') return;
  if (!roughTerrainHasFallen(status)) return;
  const elapsed = raceStartTime != null ? (performance.now() - raceStartTime) / 1000 : 0;
  const x = raceCurrentX();
  const distance = (raceStartX != null && x != null) ? Math.max(0, raceStartX - x) : 0;
  raceState = 'fallen';
  raceFooterStatus.textContent = 'Fell';
  raceReadyResult.textContent = `(${distance.toFixed(2)}m, ${elapsed.toFixed(2)}s)`;
  celebrateFinish(`${distance.toFixed(2)}m in ${elapsed.toFixed(2)}s`, ROUGH_TERRAIN_FALL_HOLD_MS - 200);
  send('end_run', { outcome: 'fell', metrics: { elapsed_s: elapsed, distance_m: distance } });
  markReplayPending();
  clearTimeout(obstacleCourseFallTimer);
  obstacleCourseFallTimer = setTimeout(() => { send('restart'); }, ROUGH_TERRAIN_FALL_HOLD_MS);
}

// agility_course's own scoring moment, same rules as obstacle_course's
// onObstacleCourseFall() above -- requested directly ("cuando se cae, tal como en
// el de obstacles, lo detectemos y terminemos la partida como game over"): the run
// ends the instant a fall is detected (curve wall, dodge object, or the duck bar),
// not only at the finish line. Reaching the finish line still fires the generic
// finishRace()/celebrateFinish("FINISHED!") path via onRaceTelemetry() above --
// that part needs no scenario-specific code, raceTrackLength already covers it.
function onAgilityCourseFall(status) {
  if (currentScenario !== 'agility_course') return;
  if (raceState !== 'running') return;
  if (!roughTerrainHasFallen(status)) return;
  const elapsed = raceStartTime != null ? (performance.now() - raceStartTime) / 1000 : 0;
  const x = raceCurrentX();
  const distance = (raceStartX != null && x != null) ? Math.max(0, raceStartX - x) : 0;
  raceState = 'fallen';
  raceFooterStatus.textContent = 'Fell';
  raceReadyResult.textContent = `(${distance.toFixed(2)}m, ${elapsed.toFixed(2)}s)`;
  celebrateFinish(`Game Over — ${distance.toFixed(2)}m in ${elapsed.toFixed(2)}s`,
    ROUGH_TERRAIN_FALL_HOLD_MS - 200);
  send('end_run', { outcome: 'fell', metrics: { elapsed_s: elapsed, distance_m: distance } });
  markReplayPending();
  clearTimeout(agilityCourseFallTimer);
  agilityCourseFallTimer = setTimeout(() => { send('restart'); }, ROUGH_TERRAIN_FALL_HOLD_MS);
}

// ---- run replay: top-down replay of one recorded attempt ----
//
// Not a re-drive of the sim or the real robot -- purely client-side, from
// legged_gym/control/run_recorder.py's trajectory.jsonl (pos/gravity/t),
// fetched fresh on every click via the driver's /runs and /run-files routes
// (see rugiar_driver.py). Only offered for RECORDED_SCENARIOS -- same three
// scenarios INNOVATON grades, see run_recorder.py's own RECORDED_SCENARIOS.
//
// Deliberately a 2D dot-on-track animation, not a 3D replay of the robot
// itself: trajectory.jsonl only has base_pos_xy/projected_gravity, not
// joint angles or full orientation, so there's nothing to drive a humanoid
// mesh with yet. Reconstructing the actual walk would mean recording
// dof_pos/base_quat too and adding a driver-side "replay into viser" mode --
// a real follow-up, not something this overlay fakes.
const raceReplayBtn = $('#btn-race-replay');
const raceReplayBtnMeta = $('#race-replay-btn-meta');
const raceReplay = $('#race-replay');
const raceReplayCanvas = $('#race-replay-canvas');
const raceReplayCtx = raceReplayCanvas.getContext('2d');
const raceReplayClose = $('#race-replay-close');
const raceReplayStatus = $('#race-replay-status');
const raceReplayDist = $('#race-replay-dist');
const raceReplayTime = $('#race-replay-time');
const raceReplaySeek = $('#race-replay-seek');
const raceReplayRewind = $('#race-replay-rewind');
const raceReplayPlayPause = $('#race-replay-playpause');
const raceReplayForward = $('#race-replay-forward');
const raceReplaySpeedSel = $('#race-replay-speed');
const replayCameraButtons = document.querySelectorAll('#replay-camera-toggle button');
let replayRafId = null;

// Movie-style playback state -- a single "playhead" (replayT, seconds into
// the recorded run) that the rAF loop advances by real-time*speed while
// playing, and that rewind/forward/seek/speed all just reassign directly.
// RV (set fresh by playReplay() per run) holds everything derived ONCE from
// that run's rows/manifest (colors, track transform) so the loop itself
// only ever touches replayT -- requested directly: "camara rapida y para
// poder ir para atras o para adelante... como si fuera una pelicula".
let RV = null;
let replayT = 0;
let replaySpeed = 1;
let replayPlaying = false;
let replayLastFrameTime = null;
// 'full' (whole track, x/y independently scaled to fit — a cartogram, not
// a true top-down zoom) or 'follow' (fixed real-world scale, camera pans
// to keep the robot centered in both axes) -- requested directly: "otra
// camara que sea centrada en el punto que se mueve... el mapa se desplace
// o scrollee en 2D con el centro en la cabeza del robot".
let replayCamera = 'full';

raceReplayBtn.onclick = onReplayClick;
raceReplayClose.onclick = closeReplay;
raceReplayPlayPause.onclick = () => setReplayPlaying(!replayPlaying);
raceReplayRewind.onclick = () => seekReplayTo(replayT - 2);
raceReplayForward.onclick = () => seekReplayTo(replayT + 2);
raceReplaySpeedSel.onchange = () => { replaySpeed = parseFloat(raceReplaySpeedSel.value) || 1; };
raceReplaySeek.oninput = () => seekReplayTo(parseFloat(raceReplaySeek.value) || 0);
replayCameraButtons.forEach((btn) => {
  btn.onclick = () => {
    replayCamera = btn.dataset.cam;
    replayCameraButtons.forEach((b) => b.classList.toggle('active', b === btn));
    renderReplayFrame();
  };
});

function setReplayPlaying(playing) {
  replayPlaying = playing;
  raceReplayPlayPause.innerHTML = playing ? '&#10074;&#10074;' : '&#9654;';
  if (playing) replayLastFrameTime = performance.now();
}

function seekReplayTo(t) {
  if (!RV) return;
  replayT = Math.max(0, Math.min(RV.duration, t));
  renderReplayFrame();
}

// "93" -> "1:33", for the control bar's YouTube-style "0:13 / 1:45" readout.
function fmtClock(s) {
  s = Math.max(0, s);
  const m = Math.floor(s / 60), sec = Math.floor(s % 60);
  return `${m}:${String(sec).padStart(2, '0')}`;
}

// Called right after every send('end_run', ...) for a recorded scenario --
// "titile" cue requested directly: a just-finished attempt should visibly
// invite a look, not sit there looking identical to "nothing new". Cleared
// the moment Replay is actually opened (onReplayClick), not on a timer --
// it's "have you looked at this yet", not a decoration.
function markReplayPending() {
  raceReplayBtn.classList.add('pending');
}

async function onReplayClick() {
  if (!RECORDED_SCENARIOS.has(currentScenario)) return;
  raceReplayBtn.classList.remove('pending');
  raceReplayBtnMeta.textContent = '…';
  let runs;
  try {
    runs = await (await fetch(`/runs/${currentScenario}`)).json();
  } catch {
    raceReplayBtnMeta.textContent = '';
    return;
  }
  raceReplayBtnMeta.textContent = '';
  if (!runs.length) {
    RV = null;
    raceReplayStatus.textContent = 'No recorded attempts yet';
    raceReplayTime.textContent = '';
    raceReplayDist.textContent = '';
    raceReplayCtx.clearRect(0, 0, raceReplayCanvas.width, raceReplayCanvas.height);
    raceReplay.hidden = false;
    return;
  }
  const manifest = runs[0]; // /runs/<scenario> is already sorted newest-first
  const path = `${manifest.scenario}/${manifest.team_id}/${manifest.run_id}`;
  let rows;
  try {
    const text = await (await fetch(`/run-files/${path}/trajectory.jsonl`)).text();
    rows = text.split('\n').filter(Boolean).map((line) => JSON.parse(line));
  } catch {
    return;
  }
  playReplay(manifest, rows);
}

function closeReplay() {
  if (replayRafId != null) cancelAnimationFrame(replayRafId);
  replayRafId = null;
  RV = null;
  raceReplay.hidden = true;
}

// Fixed real-world zoom for 'follow' camera (px per meter, BOTH axes --
// unlike 'full' map, this is a true undistorted top-down zoom, not a
// cartogram). 60 px/m puts a couple of meters on either side of the robot
// in view on a 960px-wide frame, enough to see the next obstacle coming.
const FOLLOW_PX_PER_M = 60;
const REPLAY_MARGIN = 24;

// Binary search: the last row whose t <= target (rows are chronological by
// construction -- RunRecorder writes them in tick order). Needed because
// seeking can jump backward, unlike the old always-forward trail loop.
function rowIndexAt(rows, t) {
  let lo = 0, hi = rows.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (rows[mid].t <= t) lo = mid; else hi = mid - 1;
  }
  return lo;
}

// A projector maps (distance-from-start, lateral-offset) meters to canvas
// pixels, plus meters->pixels scale helpers for drawing prop rectangles at
// the right size. 'full' fits the WHOLE track into the frame (x scaled by
// trackLength, y by a flat px/m -- independently, so it's a cartogram, not
// a true zoom) and never moves. 'follow' is a true fixed zoom centered on
// wherever the robot currently is, in BOTH axes -- built fresh every frame
// since its center moves with replayT, unlike 'full' which is frame-
// invariant. Requested directly: "el mapa se desplace o scrollee en 2D con
// el centro en la cabeza del robot".
function makeProjector(mode, w, h, trackLength, centerDist, centerLat) {
  if (mode === 'follow') {
    return {
      project: (dist, lat) => [
        w / 2 + (dist - centerDist) * FOLLOW_PX_PER_M,
        h / 2 - (lat - centerLat) * FOLLOW_PX_PER_M,
      ],
      scaleX: (m) => m * FOLLOW_PX_PER_M,
      scaleY: (m) => m * FOLLOW_PX_PER_M,
    };
  }
  const usableW = w - REPLAY_MARGIN * 2;
  const pxPerMY = Math.min(48, (h - REPLAY_MARGIN * 2) / 4);
  return {
    project: (dist, lat) => [
      REPLAY_MARGIN + Math.max(0, Math.min(1, trackLength ? dist / trackLength : 0)) * usableW,
      h / 2 - lat * pxPerMY,
    ],
    scaleX: (m) => (trackLength ? (m / trackLength) * usableW : 0),
    scaleY: (m) => m * pxPerMY,
  };
}

// row.pos/prop.pos -> (distance-from-start, lateral-offset) meters, the one
// frame every projector above works in. Robot rows are world-frame
// (subtract the run's own start position); prop positions are already
// track-relative (see rugiar_driver.py's /config scenario_props). Distance
// grows down -x, matching every scenario's start/finish convention.
function rowDistLat(row, startX, startY) {
  return [startX - (row.pos?.[0] ?? startX), (row.pos?.[1] ?? startY) - startY];
}
function propDistLat(prop) {
  return [-(prop.pos?.[0] ?? 0), prop.pos?.[1] ?? 0];
}

function propColor(prop) {
  const c = prop.color;
  if (!Array.isArray(c)) return 'rgba(150,150,150,.8)';
  const [r, g, b, a] = c;
  return `rgba(${Math.round(r * 255)},${Math.round(g * 255)},${Math.round(b * 255)},${a ?? 1})`;
}

function playReplay(manifest, rows) {
  raceReplay.hidden = false;
  // Canvas fillStyle/strokeStyle need a resolved color, not a literal
  // "var(--x)" string (unlike a CSS property, the 2D context never
  // evaluates custom properties) -- read the current theme's values once.
  const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const trailColor = cssVar('--accent2') || '#2b86c5';
  const dotColor = cssVar('--accent') || '#ff3cac';
  const trackLength = raceTrackLength || 1;
  const startX = rows[0]?.pos?.[0] ?? 0;
  const startY = rows[0]?.pos?.[1] ?? 0;

  RV = {
    manifest, rows, trailColor, dotColor, startX, startY, trackLength,
    duration: rows[rows.length - 1]?.t ?? 0,
  };
  raceReplaySeek.max = String(RV.duration || 1);
  replayT = 0;
  raceReplaySpeedSel.value = '1';
  replaySpeed = 1;
  replayCamera = 'full';
  replayCameraButtons.forEach((b) => b.classList.toggle('active', b.dataset.cam === 'full'));
  // The outcome is already known from the manifest fetch -- no need to wait
  // for playback to reach the end before showing the "video title", same
  // as a real broadcast VAR replay opens already knowing what it's about
  // to show. Styled to read that way -- see #race-replay-status's CSS.
  const outcomeLabel = {
    finished: '\u{1F3C1} FINISHED', fell: 'FELL', timeout: 'TIMED OUT', aborted: 'ABORTED',
  }[manifest.outcome] || manifest.outcome?.toUpperCase();
  raceReplayStatus.textContent = `${outcomeLabel}${manifest.score != null ? ` — SCORE ${manifest.score.toFixed(1)}` : ''}`;
  setReplayPlaying(true);
  renderReplayFrame();
  if (replayRafId == null) replayRafId = requestAnimationFrame(replayLoop);
}

// Renders the CURRENT replayT against RV -- called every rAF tick (whether
// playing or paused, so a seek/rewind/forward/camera-switch while paused
// still redraws) and directly by seekReplayTo(). No animation state lives
// in here; it only ever reads replayT/replayCamera and RV, all mutated
// elsewhere (the loop, the controls).
function renderReplayFrame() {
  if (!RV) return;
  const { rows, startX, startY, trackLength, trailColor, dotColor, duration } = RV;
  const idx = rowIndexAt(rows, replayT);
  const row = rows[idx];
  const [rowDist, rowLat] = rowDistLat(row, startX, startY);
  const w = raceReplayCanvas.width, h = raceReplayCanvas.height;
  const proj = makeProjector(replayCamera, w, h, trackLength, rowDist, rowLat);

  raceReplayCtx.clearRect(0, 0, w, h);

  // Lane centerline + start/finish ticks -- three points in the SAME
  // (dist, lat) frame as everything else, so they scroll/zoom identically
  // under 'follow' instead of needing separate camera-aware math.
  const [sx, sy] = proj.project(0, 0);
  const [fx, fy] = proj.project(trackLength, 0);
  raceReplayCtx.strokeStyle = 'rgba(255,255,255,.25)';
  raceReplayCtx.lineWidth = 2;
  raceReplayCtx.beginPath();
  raceReplayCtx.moveTo(sx, sy);
  raceReplayCtx.lineTo(fx, fy);
  raceReplayCtx.stroke();
  raceReplayCtx.fillStyle = 'rgba(255,255,255,.4)';
  raceReplayCtx.fillRect(sx - 1, sy - 14, 2, 28);
  raceReplayCtx.fillRect(fx - 1, fy - 14, 2, 28);

  raceScenarioProps.forEach((prop) => {
    const [pd, pl] = propDistLat(prop);
    const [cx, cy] = proj.project(pd, pl);
    const pw = Math.abs(proj.scaleX(prop.size?.[0] ?? 0.3));
    const ph = Math.abs(proj.scaleY(prop.size?.[1] ?? 0.3));
    raceReplayCtx.fillStyle = propColor(prop);
    raceReplayCtx.fillRect(cx - pw / 2, cy - ph / 2, Math.max(2, pw), Math.max(2, ph));
  });

  raceReplayCtx.strokeStyle = trailColor;
  raceReplayCtx.lineWidth = 2;
  raceReplayCtx.beginPath();
  for (let i = 0; i <= idx; i++) {
    const [d, l] = rowDistLat(rows[i], startX, startY);
    const [x, y] = proj.project(d, l);
    i === 0 ? raceReplayCtx.moveTo(x, y) : raceReplayCtx.lineTo(x, y);
  }
  raceReplayCtx.stroke();

  const [cx, cy] = proj.project(rowDist, rowLat);
  const g = row.gravity;
  const fallen = g ? Math.hypot(g[0], g[1]) >= ROUGH_TERRAIN_FALL_TILT_THRESHOLD : false;
  raceReplayCtx.fillStyle = fallen ? '#ff5e5e' : dotColor;
  raceReplayCtx.beginPath();
  raceReplayCtx.arc(cx, cy, 7, 0, Math.PI * 2);
  raceReplayCtx.fill();

  raceReplayTime.textContent = `${fmtClock(replayT)} / ${fmtClock(duration)}`;
  raceReplayDist.textContent = raceTrackLength != null
    ? `${Math.max(0, rowDist).toFixed(1)} / ${raceTrackLength.toFixed(1)} m` : '';
  raceReplaySeek.value = String(replayT);

  if (replayT >= duration) setReplayPlaying(false);
}

// Runs continuously while the overlay is open (not just while playing) so
// rewind/forward/seek/speed-change stay responsive even mid-pause -- only
// replayT's advancement is gated on replayPlaying, the render call isn't.
function replayLoop(now) {
  if (RV) {
    if (replayPlaying) {
      const dt = (now - (replayLastFrameTime ?? now)) / 1000;
      replayT = Math.min(RV.duration, replayT + dt * replaySpeed);
      renderReplayFrame();
    }
    replayLastFrameTime = now;
    replayRafId = requestAnimationFrame(replayLoop);
  } else {
    replayRafId = null;
  }
}

// ---- HUD rendering ----

// Both scaled by speedLimitFraction (kept in sync with the server's own
// enforced operator_speed_limit — see applyStatus()) so the HUD drag
// gesture (bindVerticalHud/bindHorizontalHud/bindDialHud below) can reach
// the same effective max the keyboard hold-to-cruise gesture already can
// (see smoothAxis) — before this, dragging a HUD stayed hard-capped to the
// raw trained range even after raising the speed limit past 100%, the
// "the readout never went past 1.0" bug reported against this exact
// control. Server-side set_command() re-clamps regardless either way.
function axisScale(range) {
  if (!commandRanges || !range) return 1;
  return (Math.max(Math.abs(range[0]), Math.abs(range[1])) || 1) * speedLimitFraction;
}

function scaledRange(range) {
  return range ? [range[0] * speedLimitFraction, range[1] * speedLimitFraction] : range;
}

function setHudVx(value) {
  const t = Math.max(-1, Math.min(1, value / axisScale(commandRanges?.vx)));
  const fill = hudVx.querySelector('.hud-fill-v');
  if (t >= 0) {
    fill.style.bottom = '50%';
    fill.style.top = (50 - t * 50) + '%';
    fill.style.background = 'var(--accent)';
  } else {
    fill.style.top = '50%';
    fill.style.bottom = (50 - Math.abs(t) * 50) + '%';
    fill.style.background = 'var(--accent2)';
  }
}

function setHudVy(value) {
  const t = Math.max(-1, Math.min(1, value / axisScale(commandRanges?.vy)));
  const fill = hudVy.querySelector('.hud-fill-h');
  // +vy = LEFT (see sign-convention comment above) — positive fills leftward.
  if (t >= 0) {
    fill.style.right = '50%';
    fill.style.left = (50 - t * 50) + '%';
    fill.style.background = 'var(--accent)';
  } else {
    fill.style.left = '50%';
    fill.style.right = (50 - Math.abs(t) * 50) + '%';
    fill.style.background = 'var(--accent2)';
  }
}

function polarToCartesian(cx, cy, r, angleDeg) {
  const a = (angleDeg - 90) * Math.PI / 180; // -90 so 0deg = straight up (12 o'clock)
  return { x: cx + r * Math.cos(a), y: cy + r * Math.sin(a) };
}

function describeArc(cx, cy, r, startDeg, endDeg) {
  const start = polarToCartesian(cx, cy, r, endDeg);
  const end = polarToCartesian(cx, cy, r, startDeg);
  const largeArc = Math.abs(endDeg - startDeg) <= 180 ? 0 : 1;
  const sweep = endDeg > startDeg ? 1 : 0;
  return `M ${start.x} ${start.y} A ${r} ${r} 0 ${largeArc} ${sweep} ${end.x} ${end.y}`;
}

function setHudYaw(value) {
  const t = Math.max(-1, Math.min(1, value / axisScale(commandRanges?.yaw)));
  // +yaw = turn LEFT/CCW; SVG rotate() is clockwise-positive, so negate.
  const deg = -t * 135;
  const needle = hudYaw.querySelector('.dial-needle');
  const arc = hudYaw.querySelector('.dial-arc');
  needle.setAttribute('transform', `rotate(${deg} 50 50)`);
  arc.setAttribute('d', describeArc(50, 50, 42, 0, deg));
  arc.style.stroke = t > 0 ? 'var(--accent)' : 'var(--accent2)';
}

function updateCommandUI() {
  setHudVx(cruiseVx);
  setHudVy(cruiseVy);
  setHudYaw(cruiseYaw);
  $('#val-vx').textContent = cruiseVx.toFixed(2);
  $('#val-vy').textContent = cruiseVy.toFixed(2);
  $('#val-yaw').textContent = cruiseYaw.toFixed(2);
  if (commandHeight != null) heightVal.textContent = commandHeight.toFixed(2);
}

// ---- tabs ----

// A drawer (Docs, later Real-robot) slides in OVER the permanently-mounted
// Simulator — see the CSS-level comment in index.html. Only one open at a
// time; clicking the already-open drawer's button retracts it instead of
// re-opening it (the toggle behavior asked for). Keyboard shortcuts are
// armed only while no drawer is open, so reading Docs can't accidentally
// drive the robot.
let openDrawerName = null;
let policyInfoOpen = false; // true while the policy info popup is up — see openPolicyInfo()

function setKeysArmed() {
  // Opening the policy detail dock must NOT disarm robot-control keys —
  // it's a side panel, not something covering the sim view the way a
  // drawer does (see openDrawerName's comment above). It used to also gate
  // on !policyInfoOpen because the dock's own keydown listener hijacked
  // ArrowUp/ArrowDown for policy nav; that hijack is gone (nav is
  // button/click-only now — see the prev/next wiring below), so there's no
  // longer any reason for the dock to touch robot-control arming at all.
  keysArmed = openDrawerName === null;
}

function closeDrawer() {
  if (!openDrawerName) return;
  document.getElementById(`drawer-${openDrawerName}`).classList.remove('open');
  document.querySelector(`#tabs button[data-drawer="${openDrawerName}"]`).classList.remove('active');
  openDrawerName = null;
  setKeysArmed();
}

function openDrawer(name) {
  if (openDrawerName === name) { closeDrawer(); return; }
  // Drawers' heavy content loads on first open (the docs page is ~0.5 MB).
  const lazy = document.querySelector(`#drawer-${name} iframe[data-src]`);
  if (lazy && !lazy.src) lazy.src = lazy.dataset.src;
  closeDrawer();
  document.getElementById(`drawer-${name}`).classList.add('open');
  document.querySelector(`#tabs button[data-drawer="${name}"]`).classList.add('active');
  openDrawerName = name;
  setKeysArmed();
}

document.querySelectorAll('#tabs button[data-drawer]').forEach((btn) => {
  btn.addEventListener('click', () => { if (!btn.disabled) openDrawer(btn.dataset.drawer); });
});

// ---- controls panel buttons ----

$('#robot-power').addEventListener('click', () => send(latestStatus?.paused ? 'resume' : 'pause'));
$('#btn-pause').addEventListener('click', () => {
  send(latestStatus?.paused ? 'resume' : 'pause');
});
$('#btn-restart').addEventListener('click', () => send('restart'));

function sendEpisodeTimeout() {
  const seconds = Math.max(1, Number(episodeTimeoutS.value) || 1);
  send('set_episode_timeout', { seconds: chkEpisodeTimeout.checked ? seconds : null });
}
chkEpisodeTimeout.addEventListener('change', () => {
  episodeTimeoutRow.hidden = !chkEpisodeTimeout.checked;
  sendEpisodeTimeout();
});
episodeTimeoutS.addEventListener('change', () => {
  if (chkEpisodeTimeout.checked) sendEpisodeTimeout();
});

// ---- speed limit (Command panel) ----
// 'input' fires continuously while dragging (immediate visual feedback —
// warning text and the % readout track the thumb, not just the eventual
// value); the actual set_operator_speed_limit call is throttled to
// 'change' (drag release, or an arrow-key nudge) so dragging through the
// slider doesn't flood the socket the way holding a movement key would if
// it weren't already throttled elsewhere (see frame()'s ~10Hz cap).
speedLimitSlider.addEventListener('input', () => {
  const fraction = Number(speedLimitSlider.value) / 100;
  speedLimitVal.textContent = `${speedLimitSlider.value}%`;
  speedLimitWarning.hidden = fraction <= 1.0;
});
speedLimitSlider.addEventListener('change', () => {
  send('set_operator_speed_limit', { fraction: Number(speedLimitSlider.value) / 100 });
});

// ---- height command (Command panel) ----
// Only visible on tasks whose command term has a height channel (see
// applyRuntimeConfig). 'input' updates the local label immediately; 'change'
// sends the new command once, mirroring the speed-limit slider's throttle.
heightSlider.addEventListener('input', () => {
  if (commandHeight == null) return;
  heightTarget = null; // the slider overrides a crouch/stand glide
  commandHeight = Number(heightSlider.value);
  heightVal.textContent = commandHeight.toFixed(2);
});
heightSlider.addEventListener('change', () => {
  if (commandHeight == null) return;
  commandHeight = Number(heightSlider.value);
  heightVal.textContent = commandHeight.toFixed(2);
  sendCruiseCommand();
});

// ---- grip command (Command panel, Rugiar-G1Edu-Hands) ----
gripSliders.forEach((s, i) => {
  s.addEventListener('input', () => {
    if (commandGrip == null) return;
    commandGrip[i] = Number(s.value);
    gripVals[i].textContent = commandGrip[i].toFixed(2);
  });
  s.addEventListener('change', () => {
    if (commandGrip == null) return;
    commandGrip[i] = Number(s.value);
    sendCruiseCommand();
  });
});

// ---- stimuli: random events + manual velocity command ----

function clampToRange(v, range) {
  if (!range) return v;
  return Math.max(range[0], Math.min(range[1], v));
}

function sendCruiseCommand() {
  updateCommandUI();
  // A backend with no velocity command at all (see applyStatus()'s
  // commandSupported) would just answer every one of these with a
  // NotImplementedError — the Command panel is hidden there, but the
  // keyboard bindings are global, so this is the one gate that catches
  // W/A/S/D too.
  if (!commandSupported) return;
  const params = { vx: cruiseVx, vy: cruiseVy, yaw: cruiseYaw };
  // Only include height when this task has a height channel; older
  // servers/adapters would reject an unexpected parameter.
  if (commandHeight != null) params.height = commandHeight;
  if (commandGrip != null) params.grip = commandGrip;
  send('set_command', params);
}

function engageManualIfNeeded() {
  // Taking the stick/keys/mouse takes manual control of the *velocity
  // command* specifically — it does NOT touch the "Random pushes" checkbox,
  // so a training-style shove can still knock you around while you drive.
  if (latestStatus?.random_events?.auto_commands !== false) {
    send('set_random_events', { push_robots: chkPush.checked, auto_commands: false, push_dir: simPushDir.value || null });
  }
}

function heldDirection(axis) {
  let unit = 0;
  for (const key of heldMoveKeys) {
    const b = keymap[key];
    if (b?.action === 'move' && b.axis === axis) unit += b.sign;
  }
  return Math.max(-1, Math.min(1, unit));
}

// Holding a key ramps toward the edge of `range` scaled by
// speedLimitFraction (kept in sync with status.operator_speed_limit — see
// applyStatus() — the server's own enforced cap, see
// SimAdapter.set_operator_speed_limit's docstring for why it lives there
// and not as a client-local constant). This is a MIRROR of the server's
// value for accurate visual feedback (the ramp/HUD should show what will
// actually reach the robot, not overshoot past a limit the server would
// silently clamp anyway) — set_command() re-clamps server-side
// regardless, so a stale/out-of-sync mirror here is a display glitch, not
// a safety gap.
let speedLimitFraction = 1.0;

function smoothAxis(current, dir, range, dt, decelRate) {
  if (dir === 0 || !range) {
    // Released — coast smoothly down to a stop, GTA-style, instead of
    // freezing at whatever value was reached.
    if (Math.abs(current) < 1e-3) return 0;
    return current * Math.exp(-decelRate * dt);
  }
  const target = (dir > 0 ? range[1] : range[0]) * speedLimitFraction;
  const next = target + (current - target) * Math.exp(-ACCEL_RATE * dt);
  const snapped = Math.abs(next - target) < 1e-3 ? target : next;
  const [lo, hi] = scaledRange(range);
  return dir > 0 ? Math.min(snapped, hi) : Math.max(snapped, lo);
}

// ---- two sticks, one per hand (antagonist family) ----
// Tasks whose status carries walk_target.hands are driven by two points, one
// per hand, not by a velocity. Same keys, other meaning: keymap.json's
// `stick: [hand, axis, sign]` replaces `action` while twoSticks is on. The
// server turns stick into point (ControlService.set_sticks -> reach_zones.py);
// the map here only draws what status() reports.
let twoSticks = false;
let sticks = [[0, 0], [0, 0]]; // [left, right] hand, each [ahead, left] -1..1
let sticksDirty = false;
let sticksSentT = 0;
let padWasOn = false;
let figureDrawn = false;
const HANDS = ['left', 'right'];

// Keys that act while held (the rest act on a tap).
function isHeldBinding(b) { return twoSticks ? !!b?.stick : b?.action === 'move'; }

function updateKeyLegend() {
  document.querySelectorAll('.height-key').forEach((el) => {
    el.hidden = twoSticks ? !el.matches('.keycap, .kbd-row') : !heightRange;
  });
  const legend = (id, label, caption) => {
    const el = $(id);
    const cap = el.querySelector('.kbd-caption');
    el._html ??= [el.dataset.label, cap.innerHTML]; // the velocity families' own text
    el.dataset.label = twoSticks ? label : el._html[0];
    if (twoSticks) cap.textContent = caption;
    else if (cap.innerHTML !== el._html[1]) cap.innerHTML = el._html[1];
  };
  legend('#kbd-left', 'Left hand', 'hold: the magenta point goes that way');
  legend('#kbd-right', 'Right hand', 'hold: the orange point goes that way');
}

function releaseSticks() {
  sticks = [[0, 0], [0, 0]];
  sticksDirty = false;
  if (twoSticks) send('set_sticks', { left: sticks[0], right: sticks[1] });
}

// Height of the hands' points (José, 2026-12-09): L1 lowers, R1 raises, like the
// robot's remote; Q / E on the keyboard. The server keeps it (walk_target.point_z).
const POINT_Z_STEP = 0.05;
function nudgePointHeight(sign) {
  if (!localControlEnabled) return;
  const z = latestStatus?.walk_target?.point_z ?? 0.1;
  send('set_point_height', { z: Math.max(0, Math.round((z + sign * POINT_Z_STEP) * 100) / 100) });
}

// A gamepad (browser Gamepad API, standard mapping): left stick = left hand, right
// stick = right hand, L1 (button 4) / R1 (button 5) = the points' height.
const PAD_DEAD = 0.15;
let padButtons = [];
function gamepadSticks() {
  const pad = [...(navigator.getGamepads?.() ?? [])].find((g) => g && g.connected);
  if (!pad) return null;
  const pressed = pad.buttons.map((b) => b.pressed);
  if (pressed[4] && !padButtons[4]) nudgePointHeight(-1);
  if (pressed[5] && !padButtons[5]) nudgePointHeight(1);
  padButtons = pressed;
  const ax = (i) => (Math.abs(pad.axes[i] ?? 0) < PAD_DEAD ? 0 : pad.axes[i]);
  const s = [[-ax(1), -ax(0)], [-ax(3), -ax(2)]]; // up = ahead, left = left
  return s.some((h) => h[0] || h[1]) ? s : null;
}

// In the Training tab the robot is watched, not driven: the orders are the lesson's own.
const teaching = () => { const lab = $('#lab'); return !!lab && !lab.hidden; };

function sticksFrame(now, dt) {
  if (!localControlEnabled) return;
  const want = [[0, 0], [0, 0]];
  for (const key of heldMoveKeys) {
    const s = keymap[key]?.stick;
    if (s) want[s[0]][s[1]] += s[2];
  }
  const pad = teaching() ? null : gamepadSticks();
  if (pad) {
    // The stick's own position, no smoothing on top of the thumb.
    if (pad.some((h, i) => h.some((v, a) => v !== sticks[i][a]))) { sticks = pad; sticksDirty = true; }
    if (sticksDirty && now - sticksSentT >= 50) {
      send('set_sticks', { left: sticks[0], right: sticks[1] });
      sticksDirty = false;
      sticksSentT = now;
    }
    padWasOn = true;
    return;
  }
  if (padWasOn) { padWasOn = false; want.forEach((h, i) => { sticks[i] = [0, 0]; }); sticksDirty = true; }
  for (const h of [0, 1]) {
    for (const a of [0, 1]) {
      const rate = want[h][a] === 0 ? DECEL_RATE * 2 : ACCEL_RATE;
      let v = want[h][a] + (sticks[h][a] - want[h][a]) * Math.exp(-rate * dt);
      if (Math.abs(v - want[h][a]) < 0.02) v = want[h][a];
      if (v !== sticks[h][a]) { sticks[h][a] = v; sticksDirty = true; }
    }
  }
  if (sticksDirty && now - sticksSentT >= 50) {
    send('set_sticks', { left: sticks[0], right: sticks[1] });
    sticksDirty = false;
    sticksSentT = now;
  }
}

function applyTwoSticks(status) {
  const wt = status.walk_target;
  const on = !!wt?.hands;
  if (on !== twoSticks) {
    twoSticks = on;
    heldMoveKeys.clear();
    $('#two-sticks').hidden = !on;
    updateKeyLegend();
  }
  if (!on) return;
  // Map: ahead is up, left is left, 100 units = 1 m.
  const f = wt.figure;
  if (!figureDrawn) {
    figureDrawn = true;
    const bands = [[f.outer, '#3b7bff'], [1, '#4dcc73'], [f.inner, '#d94d4d']];
    $('#sticks-bands').replaceChildren(...bands.map(([lv, fill]) => svgEl('ellipse', {
      rx: f.reach[1] * lv * 100, ry: f.reach[0] * lv * 100, fill, 'fill-opacity': 0.45, stroke: fill,
    })));
    const size = (lv) => `${Math.round(f.reach[0] * lv * 100)} × ${Math.round(f.reach[1] * lv * 100)} cm`;
    $('#figure-sizes').textContent = `From the robot's centre, ahead × sideways. Red (torso): up to ${size(f.inner)}. `
      + `Green (hands reach): up to ${size(1)}. Blue, far (lejano): the robot goes there, faster the farther out, up to ${size(f.outer)}.`;
  }
  if (wt.point_z != null) $('#sticks-z').textContent = `${Math.round(wt.point_z * 100)} cm`;
  drawIso(wt);
  const zoneInput = $(`#stick-zone input[value="${wt.stick_zone}"]`);
  if (zoneInput && Date.now() - zonePickedT > 1000) zoneInput.checked = true; // another client may have changed it
  // walk_v0/v1 do not turn (turn_deg is null for the others).
  const t = wt.turn_deg;
  $('#sticks-turn').textContent = t == null ? 'this policy does not turn'
    : t === 0 ? 'none' : `${Math.abs(t)}° to the ${t > 0 ? 'left' : 'right'}`;
  const zones = { far: 'far (lejano)', reach: 'within reach', torso: 'torso' };
  wt.hands.forEach((p, h) => {
    const dot = $(`.sticks-dot.${HANDS[h]}`);
    const line = $(`.sticks-line.${HANDS[h]}`);
    dot.style.display = line.style.display = p ? '' : 'none';
    $(`#sticks-${HANDS[h]}`).textContent = p ? `${p.x.toFixed(2)}, ${p.y.toFixed(2)} m · ${zones[p.zone]}`
      + (p.size_m ? ` · ball ${Math.round(p.size_m * 200)} cm` : '') + ` · hand at ${Math.round(p.palm_m * 100)} cm` : 'released';
    if (!p) return;
    dot.setAttribute('cx', -p.y * 100); dot.setAttribute('cy', -p.x * 100);
    dot.setAttribute('r', p.size_m ? Math.max(3, p.size_m * 100) : 5); // the same for both hands; the left is a ring
    dot.classList.toggle('ring', h === 0);
    line.setAttribute('x2', -p.y * 100); line.setAttribute('y2', -p.x * 100);
    line.classList.toggle('far', p.magnitude > 0);
  });
}

// The figure as a cylinder of points (José, 2026-12-09), seen from behind and above:
// the bands on the floor, a transparent wall up to the cylinder's height, each hand's
// point at its height on a stem from its shadow. Ahead is up, left is left.
const ISO_S = 60, ISO_FLAT = 0.45, ISO_UP = 0.8; // px per m, floor squash, height scale
let isoHeightDrawn = null;
const iso = (x, y, z = 0) => [-y * ISO_S, -x * ISO_S * ISO_FLAT - z * ISO_S * ISO_UP];
function drawIso(wt) {
  const f = wt.figure;
  const zTop = wt.random?.z_max ?? (Number($('#random-zmax').value) || 1.0);
  if (isoHeightDrawn !== zTop) {
    isoHeightDrawn = zTop;
    const bands = [[f.outer, '#3b7bff'], [1, '#4dcc73'], [f.inner, '#d94d4d']];
    $('#iso-floor').replaceChildren(...bands.map(([lv, fill]) => svgEl('ellipse', {
      rx: f.reach[1] * lv * ISO_S, ry: f.reach[0] * lv * ISO_S * ISO_FLAT, fill, 'fill-opacity': 0.4, stroke: fill,
    })));
    const rx = f.reach[1] * f.outer * ISO_S, ry = f.reach[0] * f.outer * ISO_S * ISO_FLAT, top = -zTop * ISO_S * ISO_UP;
    $('#iso-walls').replaceChildren(
      svgEl('path', { class: 'iso-wall', d: `M${-rx} 0 A${rx} ${ry} 0 0 0 ${rx} 0 L${rx} ${top} A${rx} ${ry} 0 0 1 ${-rx} ${top} Z` }),
      svgEl('ellipse', { class: 'iso-wall', cy: top, rx, ry }),
      svgEl('text', { x: rx + 2, y: top + 3, 'font-size': 7, fill: 'currentColor' }, `${zTop.toFixed(1)} m`),
    );
    $('#iso-body').setAttribute('y2', -1.1 * ISO_S * ISO_UP);
  }
  const pts = [];
  wt.hands.forEach((p, h) => {
    if (!p) return;
    const [fx, fy] = iso(p.x, p.y), [px, py] = iso(p.x, p.y, p.z ?? 0);
    pts.push(svgEl('ellipse', { class: 'iso-shadow', cx: fx, cy: fy, rx: 3, ry: 1.4 }),
      svgEl('line', { class: `iso-stem ${HANDS[h]}`, x1: fx, y1: fy, x2: px, y2: py }),
      // the ball's own size where it has one (point_volume), the same for both hands otherwise;
      // the left one is a ring so both show on the same spot
      svgEl('circle', { class: `iso-dot ${HANDS[h]}${h === 0 ? ' ring' : ''}`, cx: px, cy: py,
        r: p.size_m ? Math.max(2, p.size_m * ISO_S) : 3.5 }));
  });
  $('#iso-points').replaceChildren(...pts);
  const r = wt.random;
  $('#random-points').checked = !!r;
  if (r && document.activeElement !== $('#random-near')) $('#random-near').checked = !!r.near_hands;
  $('#random-info').textContent = r
    ? `point ${r.n} (${r.zone === 'far' ? 'blue' : 'green'}, ${Math.round(r.point[2] * 100)} cm high): `
      + (r.reached_s != null ? `reached in ${r.reached_s} s` : `${r.elapsed_s} s, nearest ${Math.round((r.best_m ?? 0) * 100)} cm`)
      + ` · reached ${r.touched}, missed ${r.missed}` + (r.mean_time_s != null ? `, ${r.mean_time_s} s on average` : '')
      + ` (within ${Math.round(r.touch_m * 100)} cm; this order ${r.order_s} s for ${r.d0} m)`
    : '';
  if (r?.fit) {  // show the server's fit, except in a field being edited
    for (const k of ['a', 'b', 'hold']) {
      const el = $(`#order-${k}`);
      if (document.activeElement !== el) el.value = r.fit[k];
    }
  }
}
$('#random-points').addEventListener('change', (ev) => {
  if (localControlEnabled) send('set_random_points', { on: ev.target.checked, z_max: Number($('#random-zmax').value), near_hands: $('#random-near').checked });
  ev.target.blur();
});
for (const k of ['a', 'b', 'hold']) {
  $(`#order-${k}`).addEventListener('change', (ev) => {
    const v = Number(ev.target.value);
    if (localControlEnabled && Number.isFinite(v)) send('set_order_fit', { [k]: v });
  });
}
$('#random-near').addEventListener('change', (ev) => {
  if (localControlEnabled && $('#random-points').checked) send('set_random_points', { on: true, z_max: Number($('#random-zmax').value), near_hands: ev.target.checked });
  ev.target.blur();
});
$('#random-zmax').addEventListener('change', () => {
  isoHeightDrawn = null;
  if (localControlEnabled && $('#random-points').checked) send('set_random_points', { on: true, z_max: Number($('#random-zmax').value), near_hands: $('#random-near').checked });
});

let zonePickedT = 0;
$('#stick-zone').addEventListener('change', (ev) => {
  zonePickedT = Date.now();
  if (localControlEnabled) send('set_stick_zone', { zone: ev.target.value });
  ev.target.blur(); // the arrow keys are the right hand's stick, not the radio's
});

// A click leaves a point fixed in the world (the keys hold one around the robot).
function mapPoint(ev, hand) {
  ev.preventDefault();
  if (!twoSticks || !localControlEnabled || teaching()) return;
  const svg = $('#sticks-map');
  const p = new DOMPoint(ev.clientX, ev.clientY).matrixTransform(svg.getScreenCTM().inverse());
  send('set_hand_point', { hand, x: -p.y / 100, y: -p.x / 100 });
}
$('#sticks-map').addEventListener('click', (ev) => mapPoint(ev, ev.shiftKey ? 'left' : 'both'));
$('#sticks-map').addEventListener('contextmenu', (ev) => mapPoint(ev, 'right'));
$('#sticks-clear').addEventListener('click', () => {
  if (localControlEnabled) send('set_hand_point', { hand: 'both' });
});

function isSettled() {
  return Math.abs(cruiseVx) < 1e-3 && Math.abs(cruiseVy) < 1e-3 && Math.abs(cruiseYaw) < 1e-3;
}

function frame(now) {
  if (lastFrameT === null) lastFrameT = now;
  const dt = Math.min(0.05, (now - lastFrameT) / 1000);
  lastFrameT = now;

  // While "Random Movement" is on, the server drives these axes itself and
  // the HUDs are a read-only display (see applyStatus) — don't fight it
  // with local accel/decel. Same when local control is switched off: skip
  // the whole held-key/decel-coast loop so this page never sends its own
  // set_command while another client is driving.
  if (heldMoveKeys.size > 0 || draggingCommand || mouseLookActive) commandFromElsewhere = false;
  if (twoSticks) {
    sticksFrame(now, dt);
  } else if (localControlEnabled && latestStatus?.random_events?.auto_commands !== true && !commandFromElsewhere) {
    const dvx = heldDirection('vx');
    const dvy = heldDirection('vy');
    const dyaw = heldDirection('yaw');
    const nvx = smoothAxis(cruiseVx, dvx, commandRanges?.vx, dt, DECEL_RATE);
    const nvy = smoothAxis(cruiseVy, dvy, commandRanges?.vy, dt, DECEL_RATE);
    const nyaw = smoothAxis(cruiseYaw, dyaw, commandRanges?.yaw, dt, DECEL_RATE);
    if (nvx !== cruiseVx || nvy !== cruiseVy || nyaw !== cruiseYaw) {
      // Must set cmdDirty here too, not just in the heldMoveKeys heartbeat
      // below: this branch is what fires the decel-to-zero coast AFTER a
      // key is released (heldMoveKeys is already empty by then). Dropping
      // this left the ramped-down value computed locally but never sent —
      // the robot kept executing the last real command (full cruise)
      // forever, reading as "stuck in the direction I last pressed."
      cruiseVx = nvx; cruiseVy = nvy; cruiseYaw = nyaw;
      cmdDirty = true;
    }
    // Keep resending at the throttled ~10Hz rate for as long as any move
    // key is actually held, even once the ramp has settled and stopped
    // producing new values on its own. Without this, once cmdDirty had no
    // more changes to report, set_command() simply stopped being sent —
    // the server-side manual command is reasserted every physics tick from
    // its OWN stored copy (see SimAdapter.send_action()), so this isn't
    // what caused the reported "stops responding while held" bug (the
    // range-edge saturation fixed above was), but the env's own periodic
    // command resampling (legged_robot.py's _post_physics_step_callback,
    // independent of manual mode) can still briefly clobber env.commands
    // between sends — a continuous heartbeat is what keeps overriding that
    // back to the real held command instead of leaving it to drift for up
    // to a full resampling interval.
    if (heldMoveKeys.size > 0) cmdDirty = true;

    if (heightTarget != null && commandHeight != null) {
      const step = HEIGHT_GLIDE_RATE * dt;
      const diff = heightTarget - commandHeight;
      commandHeight = Math.abs(diff) <= step ? heightTarget : commandHeight + Math.sign(diff) * step;
      if (commandHeight === heightTarget) heightTarget = null; // arrived: it stays here
      if (document.activeElement !== heightSlider) {
        heightSlider.value = commandHeight;
        heightVal.textContent = commandHeight.toFixed(2);
      }
      cmdDirty = true;
    }
  }
  // Visuals stay fluid every frame; actual WS sends stay throttled to ~10Hz
  // (matching the previous fixed-interval cadence) so we don't flood the
  // socket at 60fps.
  if (cmdDirty && now - lastSendT >= 100) {
    sendCruiseCommand();
    cmdDirty = false;
    lastSendT = now;
  } else if (cmdDirty) {
    updateCommandUI();
  }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

chkPush.addEventListener('change', () => {
  send('set_random_events', { push_robots: chkPush.checked, auto_commands: chkAutoCmd.checked, push_dir: simPushDir.value || null });
});
simPushDir.addEventListener('change', () => {
  send('set_random_events', { push_robots: chkPush.checked, auto_commands: chkAutoCmd.checked, push_dir: simPushDir.value || null });
});
chkAutoCmd.addEventListener('change', () => {
  send('set_random_events', { push_robots: chkPush.checked, auto_commands: chkAutoCmd.checked, push_dir: simPushDir.value || null });
  // Going manual right now should take the HUDs' CURRENT position as the
  // first command, rather than waiting for the user to nudge one first.
  if (!chkAutoCmd.checked) sendCruiseCommand();
});

chkLocalControl.addEventListener('change', () => {
  localControlEnabled = chkLocalControl.checked;
  syncControllerPick();
  try { localStorage.setItem('giar.controller.v1', localControlEnabled ? 'page' : 'agent'); } catch { /* private mode */ }
  if (!localControlEnabled) {
    // Release any input this page currently has "grabbed" so nothing gets
    // stuck active — frame()/applyStatus() already stop reading these once
    // localControlEnabled is false, this just clears the visible state too.
    heldMoveKeys.clear();
    releaseSticks();
    draggingCommand = false;
    mouseLookActive = false;
    lookPad.classList.remove('active');
    document.querySelectorAll('.keycap.active').forEach((cap) => cap.classList.remove('active'));
  }
});

// ---- who controls the robot: the big selector at the top of Operation ----
// Same switch as the "Keyboard/mouse control on this page" checkbox (in the Command panel): with an agent driving over MCP this page must stay silent.
function syncControllerPick() {
  document.querySelectorAll('#controller-pick .controller-opt').forEach((b) => {
    b.setAttribute('aria-checked', String((b.dataset.ctrl === 'page') === chkLocalControl.checked));
  });
}
document.querySelectorAll('#controller-pick .controller-opt').forEach((b) => {
  b.addEventListener('click', () => {
    const want = b.dataset.ctrl === 'page';
    if (chkLocalControl.checked !== want) {
      chkLocalControl.checked = want;
      chkLocalControl.dispatchEvent(new Event('change'));
    }
    syncControllerPick();
  });
});
try {
  if (localStorage.getItem('giar.controller.v1') === 'agent' && chkLocalControl.checked) {
    chkLocalControl.checked = false;
    chkLocalControl.dispatchEvent(new Event('change'));
  }
} catch { /* private mode */ }
syncControllerPick();

// ---- directional HUD indicators: drag-to-set ----

function bindVerticalHud(hud, axis) {
  const track = hud.querySelector('.hud-track-v');
  let pointerId = null;
  const setFromEvent = (e) => {
    const rect = track.getBoundingClientRect();
    const centerY = rect.top + rect.height / 2;
    const t = Math.max(-1, Math.min(1, (centerY - e.clientY) / (rect.height / 2)));
    const scale = axisScale(commandRanges?.[axis]);
    const value = clampToRange(t * scale, scaledRange(commandRanges?.[axis]));
    if (axis === 'vx') cruiseVx = value; else if (axis === 'vy') cruiseVy = value; else cruiseYaw = value;
    engageManualIfNeeded();
    sendCruiseCommand();
  };
  track.addEventListener('pointerdown', (e) => {
    if (hud.classList.contains('disabled') || !localControlEnabled || raceControlsLocked()) return;
    draggingCommand = true; pointerId = e.pointerId;
    track.setPointerCapture(e.pointerId);
    setFromEvent(e);
  });
  track.addEventListener('pointermove', (e) => { if (draggingCommand && e.pointerId === pointerId) setFromEvent(e); });
  const endDrag = (e) => { if (e.pointerId === pointerId) { draggingCommand = false; pointerId = null; } };
  track.addEventListener('pointerup', endDrag);
  // Without these, a drag interrupted mid-gesture (alt-tab, releasing the
  // button outside the window, an OS dialog stealing the pointer) leaves
  // draggingCommand stuck true forever — the server's status sync then
  // never overwrites the HUD (see activelyDriving above), so it reads as
  // permanently "stuck pressed" at whatever value it last had.
  track.addEventListener('pointercancel', endDrag);
  track.addEventListener('lostpointercapture', endDrag);
}

function bindHorizontalHud(hud, axis) {
  const track = hud.querySelector('.hud-track-h');
  let pointerId = null;
  const setFromEvent = (e) => {
    const rect = track.getBoundingClientRect();
    const centerX = rect.left + rect.width / 2;
    // Pointer left of center => positive t => LEFT (matches +vy = LEFT).
    const t = Math.max(-1, Math.min(1, (centerX - e.clientX) / (rect.width / 2)));
    const scale = axisScale(commandRanges?.[axis]);
    const value = clampToRange(t * scale, scaledRange(commandRanges?.[axis]));
    if (axis === 'vx') cruiseVx = value; else if (axis === 'vy') cruiseVy = value; else cruiseYaw = value;
    engageManualIfNeeded();
    sendCruiseCommand();
  };
  track.addEventListener('pointerdown', (e) => {
    if (hud.classList.contains('disabled') || raceControlsLocked()) return;
    draggingCommand = true; pointerId = e.pointerId;
    track.setPointerCapture(e.pointerId);
    setFromEvent(e);
  });
  track.addEventListener('pointermove', (e) => { if (draggingCommand && e.pointerId === pointerId) setFromEvent(e); });
  const endDrag = (e) => { if (e.pointerId === pointerId) { draggingCommand = false; pointerId = null; } };
  track.addEventListener('pointerup', endDrag);
  track.addEventListener('pointercancel', endDrag);
  track.addEventListener('lostpointercapture', endDrag);
}

function bindDialHud(hud, axis) {
  const svg = hud.querySelector('.hud-dial');
  let pointerId = null;
  const setFromEvent = (e) => {
    const rect = svg.getBoundingClientRect();
    const cx = rect.left + rect.width / 2;
    const cy = rect.top + rect.height / 2;
    const dx = e.clientX - cx;
    const dy = e.clientY - cy;
    // 0deg at top (12 o'clock), positive clockwise — same convention as setHudYaw's `deg`.
    let angle = Math.atan2(dx, -dy) * 180 / Math.PI;
    angle = Math.max(-135, Math.min(135, angle));
    const t = Math.max(-1, Math.min(1, -angle / 135));
    const scale = axisScale(commandRanges?.[axis]);
    const value = clampToRange(t * scale, scaledRange(commandRanges?.[axis]));
    cruiseYaw = value;
    engageManualIfNeeded();
    sendCruiseCommand();
  };
  svg.addEventListener('pointerdown', (e) => {
    if (hud.classList.contains('disabled') || !localControlEnabled || raceControlsLocked()) return;
    draggingCommand = true; pointerId = e.pointerId;
    svg.setPointerCapture(e.pointerId);
    setFromEvent(e);
  });
  svg.addEventListener('pointermove', (e) => { if (draggingCommand && e.pointerId === pointerId) setFromEvent(e); });
  const endDrag = (e) => { if (e.pointerId === pointerId) { draggingCommand = false; pointerId = null; } };
  svg.addEventListener('pointerup', endDrag);
  svg.addEventListener('pointercancel', endDrag);
  svg.addEventListener('lostpointercapture', endDrag);
}

bindVerticalHud(hudVx, 'vx');
bindHorizontalHud(hudVy, 'vy');
bindDialHud(hudYaw, 'yaw');

// ---- mouse look (yaw) — click-and-drag, NOT Pointer Lock ----
// Pointer Lock would hide the cursor and capture ALL mouse input, which
// breaks clicking every other button in this panel, doesn't work over the
// cross-origin Simulator iframe, and is force-released by the browser on
// Escape in a way pages can't override. Pointer Capture on
// a small dedicated pad gets 90% of the "mouse look" feel — drag past the
// pad's edges and movement keeps being tracked — with none of that risk,
// and it's just a mousemove listener: no cost to render speed, and nothing
// about it is simulator- or Genesis-specific, so it works identically
// against a real robot later (it's still just calling set_command).
const lookPad = $('#look-pad');
let lookPadLastX = 0;
const MOUSE_YAW_SENSITIVITY = 0.006; // rad/s of yaw per pixel dragged

lookPad.addEventListener('pointerdown', (e) => {
  if (!localControlEnabled || raceControlsLocked()) return;
  mouseLookActive = true;
  lookPadLastX = e.clientX;
  lookPad.setPointerCapture(e.pointerId);
  lookPad.classList.add('active');
});
lookPad.addEventListener('pointermove', (e) => {
  if (!mouseLookActive) return;
  const dx = e.clientX - lookPadLastX;
  lookPadLastX = e.clientX;
  if (dx === 0) return;
  engageManualIfNeeded();
  // Dragging right should turn right; yaw+ means "turn left" (base_ang_vel[:,2],
  // right-hand rule around z), matching keymap.json's ArrowLeft: sign +1 —
  // so drag-right subtracts.
  cruiseYaw = clampToRange(cruiseYaw - dx * MOUSE_YAW_SENSITIVITY, scaledRange(commandRanges?.yaw));
  sendCruiseCommand();
});
function endMouseLook() {
  mouseLookActive = false;
  lookPad.classList.remove('active');
}
lookPad.addEventListener('pointerup', endMouseLook);
lookPad.addEventListener('pointercancel', endMouseLook);

// ---- keyboard shortcuts ----
// Gated on `keysArmed` (Simulator/Real-robot tab active), NOT on DOM focus —
// shortcuts must always work in that mode, per design, without the user
// having to click back into the sidebar first. The one wrinkle: a
// cross-origin iframe (the Simulator/Real-robot view) can steal actual
// browser focus when clicked, and then it — not this page — receives
// keydown/keyup. Rather than requiring the user to re-arm shortcuts
// manually, we detect that and immediately steal focus back (see the
// window blur handler below), since viser doesn't need keyboard focus for
// its mouse-driven orbit controls.

window.addEventListener('blur', () => {
  // Standard trick for detecting "focus moved into an iframe" from the
  // parent page — see HANDOFF_control_web.md §3-B "Keyboard shortcuts".
  setTimeout(() => {
    const active = document.activeElement;
    if (active && active.tagName === 'IFRAME') {
      if (keysArmed) panel.focus(); // steal focus back so shortcuts stay live
      return;
    }
    // Focus stayed in this document (e.g. the OS switched to another app
    // entirely) — we can't recapture that, so any physical keyup for a
    // currently-held key would be missed and the normal decel-on-release
    // (see frame()/smoothAxis) would never kick in. Zero out immediately
    // instead of leaving it stuck at speed with nothing to stop it.
    if (!document.hasFocus() && (draggingCommand || (keysArmed && heldMoveKeys.size > 0))) {
      draggingCommand = false;
      heldMoveKeys.forEach((key) => setKeycapActive(key, false));
      heldMoveKeys.clear();
      if (twoSticks) { releaseSticks(); return; }
      cruiseVx = 0;
      cruiseVy = 0;
      cruiseYaw = 0;
      sendCruiseCommand();
    }
  }, 0);
});

// Crouch (sign -1) / stand (sign +1): latch the target to that end of the
// trained height range; frame() glides there and the height then stays.
function startHeightGlide(sign) {
  if (!heightRange || commandHeight == null) return;
  if (!localControlEnabled || raceControlsLocked()) return;
  heightTarget = sign > 0 ? heightRange[1] : heightRange[0];
}

// Shared by real keydown/keyup and keycap click/pointer handlers, so the
// action-dispatch logic exists in exactly one place.
function dispatchKeyAction(key) {
  // Policy-switch shortcuts are looked up first: they're assigned by list
  // position (recomputePolicyShortcuts()), not present in `keymap` at all.
  const policyName = policyByKey[key];
  if (policyName) { send('request_switch', { name: policyName }); return; }
  const binding = keymap[key];
  if (!binding) return;
  if (binding.action === 'height') startHeightGlide(binding.sign);
  else if (binding.action === 'pause_toggle') send(latestStatus?.paused ? 'resume' : 'pause');
  else if (binding.action === 'restart') $('#btn-restart').click();
  else if (twoSticks && binding.point_z) nudgePointHeight(binding.point_z);
  else if (binding.action === 'grip') setHandGrip(binding.hand, binding.sign);
}

// Q/Z and E/C (web/keymap.json): the remote's L1/L2 and R1/R2 on the hands
// task -- a tap opens (sign -1) or closes (sign +1) one hand fully and it
// stays there, like the shoulder buttons. hand 0 = left, 1 = right.
function setHandGrip(hand, sign) {
  if (commandGrip == null) return;  // task without a grip channel
  if (!localControlEnabled || raceControlsLocked()) return;
  const s = gripSliders[hand];
  commandGrip[hand] = Number(sign > 0 ? s.max : s.min);
  s.value = commandGrip[hand];
  gripVals[hand].textContent = commandGrip[hand].toFixed(2);
  sendCruiseCommand();
}

function setKeycapActive(key, active) {
  // Multiple keycaps can share the same data-key (e.g. W and ArrowUp both
  // map to vx) — light up every matching keycap, not just the first one
  // in DOM order.
  document.querySelectorAll(`.keycap[data-key="${CSS.escape(key)}"]`).forEach((cap) => {
    cap.classList.toggle('active', active);
  });
}

// Keys the browser would otherwise use to scroll a focused, scrollable
// element (the sidebar) — block that default whenever shortcuts are armed,
// even for keys with no control bound to them, so pressing e.g. ArrowUp
// can't scroll the panel out from under the user.
const SCROLL_KEYS = new Set(['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', ' ', 'PageUp', 'PageDown', 'Home', 'End']);

// The Create Policy form (and any other text/number/select field in the
// panel) needs to receive normal typing — 'p', 'r', '0'-'9', the arrow
// keys, and space are all bound shortcuts that would otherwise fire
// instead of being typed. `keysArmed` alone isn't enough to prevent that:
// it's about which VIEW has focus (sim vs. a drawer), not about what's
// focused within the panel.
function isTypingTarget(e) {
  const t = e.target;
  return !!t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' || t.isContentEditable);
}

document.addEventListener('keydown', (e) => {
  if (!keysArmed || isTypingTarget(e)) return;
  const binding = keymap[e.key];
  if (teaching() && (isHeldBinding(binding) || SCROLL_KEYS.has(e.key))) return; // the arrows scroll the page there
  if (SCROLL_KEYS.has(e.key)) e.preventDefault();
  if (!binding && !policyByKey[e.key]) return;
  e.preventDefault();
  if (isHeldBinding(binding)) {
    // Checked BEFORE setKeycapActive() below — lighting up a keycap for an
    // input that's about to be silently dropped reads as "this is working"
    // when it isn't (reported live as controls looking enabled before GO).
    if (!localControlEnabled || raceControlsLocked()) return;
    setKeycapActive(e.key, true);
    if (heldMoveKeys.has(e.key)) return; // ignore OS key-repeat, already engaged
    heldMoveKeys.add(e.key);
    if (!twoSticks) engageManualIfNeeded();
    // No immediate rampTick() call here — the rAF loop (frame()) picks up a
    // newly-held key within ~16ms on its own, so a manual kick isn't needed.
  } else {
    setKeycapActive(e.key, true);
    dispatchKeyAction(e.key);
  }
});

document.addEventListener('keyup', (e) => {
  if (isTypingTarget(e)) return;
  setKeycapActive(e.key, false);
  const binding = keymap[e.key];
  if (!isHeldBinding(binding)) return;
  // No explicit decel kick needed here: releasing a key just drops it from
  // heldMoveKeys, so the next frame's heldDirection() for that axis is 0
  // and smoothAxis() takes over, coasting it back to zero on its own.
  heldMoveKeys.delete(e.key);
});

// ---- keycap click/pointer: clicking an on-screen key acts like pressing it ----
// Bound from boot() once `keymap` has actually been fetched — data-key
// lookups against an empty keymap would silently bind nothing.

function bindKeycapActions() {
  document.querySelectorAll('.keycap[data-key]').forEach((cap) => {
    const key = cap.dataset.key;
    const binding = keymap[key];
    // Policy-switch keycaps (the static Keyboard-legend digits) aren't in
    // `keymap` and `policyByKey` isn't populated yet at boot — bind by
    // static key-space membership instead; dispatchKeyAction() resolves the
    // actual policy at click time, once a status push has arrived.
    if (!binding && !POLICY_SHORTCUT_KEYS.includes(key)) return;
    if (binding?.action === 'move' || binding?.stick) {
      cap.addEventListener('pointerdown', () => {
        if (!isHeldBinding(binding)) { dispatchKeyAction(key); return; }
        if (!localControlEnabled || raceControlsLocked()) return;
        cap.classList.add('active');
        heldMoveKeys.add(key);
        if (!twoSticks) engageManualIfNeeded();
      });
      const release = () => {
        cap.classList.remove('active');
        heldMoveKeys.delete(key);
      };
      cap.addEventListener('pointerup', release);
      cap.addEventListener('pointerleave', release);
    } else {
      cap.addEventListener('click', () => dispatchKeyAction(key));
    }
  });
}

// ---- generic drag-to-reorder ----
// Shared by the draggable panel sections and the Policies list: pick up an
// item by its .drag-handle, choose where it lands, then hand off to a
// caller-supplied onReorder() to persist the new order (and, for policies,
// to recompute shortcut keys from it).
//
// This used to reorder the *real* item live on every pointermove. For
// panels holding canvas/video content (Simulator, Camera) that forces a
// re-layout — and sometimes a re-init — of that content on every pixel of
// movement, which is what read as flicker/lag. Now only a lightweight,
// content-less placeholder reflows during the drag; the real item just sits
// there dimmed until pointerup. On release we wait DROP_SETTLE_MS before
// actually moving the item into the placeholder's slot — a single move,
// not one per pointermove — so a quick drag-and-release doesn't visibly
// bounce, and animate that one move with a short FLIP transform so it still
// reads as a slide rather than a jump.

const DROP_SETTLE_MS = 500;
let dragState = null;

// Freezes `item` at its current on-screen spot and pulls it out of layout
// flow (position:fixed) so the placeholder is the only thing occupying its
// slot in the list — without this, the dimmed "real item" and the reflowing
// placeholder both take up space at once, which is what read as the panel
// list breaking/duplicating during a drag.
function freezeItemOutOfFlow(item, rect) {
  item.style.position = 'fixed';
  item.style.left = `${rect.left}px`;
  item.style.top = `${rect.top}px`;
  item.style.width = `${rect.width}px`;
  item.style.margin = '0';
  item.style.zIndex = '5';
  item.style.pointerEvents = 'none';
}

function unfreezeItem(item) {
  item.style.position = '';
  item.style.left = '';
  item.style.top = '';
  item.style.width = '';
  item.style.margin = '';
  item.style.zIndex = '';
  item.style.pointerEvents = '';
}

function onDragHandleDown(e) {
  const handle = e.currentTarget;
  const { container, itemSelector, item, onReorder } = handle._sortableCtx;
  handle.setPointerCapture(e.pointerId);

  // A previous gesture on this same item may still be waiting out its
  // settle delay — finish it immediately before starting a new one.
  if (item._dropSettleTimer) {
    clearTimeout(item._dropSettleTimer);
    item._dropSettleTimer = null;
    item._dropPlaceholder?.remove();
    item._dropPlaceholder = null;
    unfreezeItem(item);
  }

  const rect = item.getBoundingClientRect();
  const cs = getComputedStyle(item);
  const placeholder = document.createElement('div');
  placeholder.className = 'drop-placeholder';
  placeholder.style.height = `${rect.height}px`;
  placeholder.style.marginTop = cs.marginTop;
  placeholder.style.marginBottom = cs.marginBottom;
  placeholder.style.borderRadius = cs.borderRadius;
  item.after(placeholder);
  item.classList.add('dragging');
  freezeItemOutOfFlow(item, rect);

  dragState = { container, itemSelector, item, placeholder, onReorder, pointerId: e.pointerId };
  document.addEventListener('pointermove', onDragHandleMove);
  document.addEventListener('pointerup', onDragHandleUp, { once: true });
}

function onDragHandleMove(e) {
  if (!dragState) return;
  const { container, itemSelector, item, placeholder } = dragState;
  const siblings = [...container.querySelectorAll(itemSelector)].filter((el) => el !== item);
  for (const sib of siblings) {
    const r = sib.getBoundingClientRect();
    const mid = r.top + r.height / 2;
    if (e.clientY < mid && (sib.compareDocumentPosition(placeholder) & Node.DOCUMENT_POSITION_FOLLOWING)) {
      container.insertBefore(placeholder, sib);
      break;
    }
    if (e.clientY > mid && (placeholder.compareDocumentPosition(sib) & Node.DOCUMENT_POSITION_FOLLOWING)) {
      container.insertBefore(placeholder, sib.nextSibling);
      break;
    }
  }
}

function onDragHandleUp() {
  const { item, placeholder, onReorder } = dragState;
  document.removeEventListener('pointermove', onDragHandleMove);
  dragState = null;

  item._dropPlaceholder = placeholder;
  item._dropSettleTimer = setTimeout(() => {
    item._dropSettleTimer = null;
    item._dropPlaceholder = null;
    // item is frozen at its pre-drag rect (position:fixed) — that's still
    // its "from" for the FLIP animation below, getBoundingClientRect just
    // confirms it hasn't moved on screen since freezeItemOutOfFlow().
    const from = item.getBoundingClientRect();
    unfreezeItem(item);
    placeholder.replaceWith(item);
    item.classList.remove('dragging');
    animateMove(item, from);
    onReorder();
  }, DROP_SETTLE_MS);
}

// FLIP: item already sits at its new DOM position: `from` is where it used
// to be on screen, so sliding it there and releasing back to the real
// position reads as a smooth move instead of a snap.
function animateMove(el, from) {
  const to = el.getBoundingClientRect();
  const dy = from.top - to.top;
  if (!dy) return;
  el.style.transition = 'none';
  el.style.transform = `translateY(${dy}px)`;
  requestAnimationFrame(() => {
    el.style.transition = 'transform .2s ease-out';
    el.style.transform = '';
  });
  el.addEventListener('transitionend', () => { el.style.transition = ''; }, { once: true });
}

function makeSortable(container, itemSelector, handleSelector, onReorder) {
  container.querySelectorAll(itemSelector).forEach((item) => {
    const handle = item.querySelector(handleSelector);
    if (!handle) return;
    handle._sortableCtx = { container, itemSelector, item, onReorder };
    handle.addEventListener('pointerdown', onDragHandleDown);
  });
}

// ---- draggable panel sections (reorder + persist) ----

// Each scenario gets its own default order and its own saved-order key — a
// scenario session shouldn't disturb the arrangement the operator already
// set up outside it, and vice versa. Race: Camera/Command/Policies/Family up
// top is what a race run actually needs at a glance (see the "321 Ready!"
// button in Pause & Restart, the section right below all four); the rest
// follow in whatever order they were already in. Ball: just Camera then
// Command up top (per request — "la camara esta arriba, el control sigue"),
// rest unchanged. Default (admin): Camera, Command, Policies, then Live
// Telemetry — see restorePanelOrder()'s appendChild loop below, which
// only moves the sections actually named here and leaves everything else in
// its current DOM position.
const SCENARIO_DEFAULT_ORDERS = {
  default: ['camera', 'depth-camera', 'command', 'policies', 'telemetry'],
  race: ['camera', 'depth-camera', 'command', 'policies', 'family'],
  rough_terrain: ['camera', 'depth-camera', 'command', 'policies', 'family'],
  obstacle_course: ['camera', 'depth-camera', 'command', 'policies', 'family'],
  agility_course: ['camera', 'depth-camera', 'command', 'policies', 'family'],
  ball: ['camera', 'depth-camera', 'command'],
  // World Humanoid Robot Games task-arena scenarios -- navigation/manipulation
  // practice, not races, so the same panel emphasis as 'default'.
  factory_handling: ['camera', 'depth-camera', 'command', 'policies', 'telemetry'],
  factory_sorting: ['camera', 'depth-camera', 'command', 'policies', 'telemetry'],
  hospital_pharmacy: ['camera', 'depth-camera', 'command', 'policies', 'telemetry'],
  hospital_dispensing: ['camera', 'depth-camera', 'command', 'policies', 'telemetry'],
  hotel_reception: ['camera', 'depth-camera', 'command', 'policies', 'telemetry'],
  hotel_cleaning: ['camera', 'depth-camera', 'command', 'policies', 'telemetry'],
  warehouse_sorting: ['camera', 'depth-camera', 'command', 'policies', 'telemetry'],
};

// Panels by family (docs/neuro_lab_plan.md, "Panels by family"): what a family needs to be
// DRIVEN goes on top, the rest below, and what it cannot use is hidden. A profile is only the
// default: a drag of the user's own wins and is remembered per family.
const FAMILY_PANEL_PROFILES = [
  { match: /Antagonist/, drive: ['command', 'keys', 'pause-restart'],
    below: ['policies', 'telemetry', 'stimuli', 'family', 'training', 'remote', 'camera', 'depth-camera'], hidden: ['motion'] },
  { match: /Mimic/, drive: ['motion', 'pause-restart', 'keys'],
    below: ['policies', 'family', 'telemetry', 'training', 'remote', 'camera', 'depth-camera'], hidden: ['command', 'stimuli'] },
  { match: /Hands|Velocity|^g1/, drive: ['keys', 'command', 'pause-restart'],
    below: ['policies', 'telemetry', 'stimuli', 'family', 'training', 'remote', 'camera', 'depth-camera'], hidden: ['motion'] },
];
let familyProfileApplied = null;

function familyOrderKey(task) { return `giar.panelOrder.family.${task}.v1`; }

function applyFamilyProfile(task) {
  if (!task || familyProfileApplied === task) return;
  familyProfileApplied = task;
  const prof = FAMILY_PANEL_PROFILES.find((p) => p.match.test(task));
  panel.querySelectorAll('.panel-section').forEach((sec) => {
    sec.toggleAttribute('data-family-hidden', !!prof && prof.hidden.includes(sec.dataset.section));
  });
  let order = null;
  try { order = JSON.parse(localStorage.getItem(familyOrderKey(task)) || 'null'); } catch { order = null; }
  if (!order && prof) order = [...prof.drive, ...prof.below];
  if (!order) return;
  order.forEach((name) => {
    const sec = panel.querySelector(`.panel-section[data-section="${name}"]`);
    if (sec) panel.appendChild(sec);
  });
  placeCommand(order);
  updateMoveButtonStates();
}

// An order saved while Command lived in the Training tab does not name it: right below Keyboard.
function placeCommand(order) {
  const keys = panel.querySelector('.panel-section[data-section="keys"]');
  if (keys && commandSection && !order.includes('command')) keys.after(commandSection);
}

function panelOrderKey() {
  return currentScenario ? `giar.panelOrder.${currentScenario}.v1` : 'giar.panelOrder.v1';
}

function initSectionDrag() {
  makeSortable(panel, '.panel-section', ':scope > .section-head > .drag-handle', savePanelOrder);
}

function savePanelOrder() {
  const order = [...panel.querySelectorAll('.panel-section')].map((s) => s.dataset.section);
  localStorage.setItem(panelOrderKey(), JSON.stringify(order));
  if (latestStatus?.current_task) localStorage.setItem(familyOrderKey(latestStatus.current_task), JSON.stringify(order));
  updateMoveButtonStates();
}

function restorePanelOrder() {
  const raw = localStorage.getItem(panelOrderKey());
  let order = null;
  if (raw) {
    try { order = JSON.parse(raw); } catch { order = null; }
  }
  if (!order && currentScenario) order = SCENARIO_DEFAULT_ORDERS[currentScenario];
  if (!order) return;
  order.forEach((name) => {
    const s = panel.querySelector(`.panel-section[data-section="${name}"]`);
    if (s) panel.appendChild(s);
  });
  // A section added after this order was saved (e.g. 'remote') goes where it
  // was designed to sit -- the Remote panel right above the Keyboard one --
  // instead of wherever appendChild left it.
  const remote = panel.querySelector('.panel-section[data-section="remote"]');
  const keys = panel.querySelector('.panel-section[data-section="keys"]');
  if (remote && keys && !order.includes('remote')) panel.insertBefore(remote, keys);
  placeCommand(order);
  updateMoveButtonStates();
}

// ---- up/down move buttons ----
// A click-driven alternative to dragging, next to each section's "?" help
// button — reorders one step at a time and shares the same persisted order
// (and the same FLIP-animated single move) as the drag handle above.

function initSectionMoveButtons() {
  panel.querySelectorAll(':scope > .panel-section > .section-head').forEach((head) => {
    if (head.querySelector('.move-btns')) return;
    const helpBtn = head.querySelector('.help-btn[aria-label="Help"]');
    const wrap = document.createElement('span');
    wrap.className = 'move-btns';
    wrap.innerHTML =
      '<button type="button" class="move-btn" data-dir="up" aria-label="Move section up" title="Move up">&#9652;</button>' +
      '<button type="button" class="move-btn" data-dir="down" aria-label="Move section down" title="Move down">&#9662;</button>';
    wrap.querySelector('[data-dir="up"]').addEventListener('click', () => moveSection(head.parentElement, -1));
    wrap.querySelector('[data-dir="down"]').addEventListener('click', () => moveSection(head.parentElement, 1));
    head.insertBefore(wrap, helpBtn || null);
  });
  updateMoveButtonStates();
}

function moveSection(section, dir) {
  const siblings = [...panel.querySelectorAll(':scope > .panel-section')];
  const target = siblings.indexOf(section) + dir;
  if (target < 0 || target >= siblings.length) return;
  const from = section.getBoundingClientRect();
  panel.insertBefore(section, dir < 0 ? siblings[target] : siblings[target].nextSibling);
  animateMove(section, from);
  savePanelOrder();
}

function updateMoveButtonStates() {
  const sections = [...panel.querySelectorAll(':scope > .panel-section')];
  sections.forEach((s, i) => {
    const up = s.querySelector(':scope > .section-head .move-btn[data-dir="up"]');
    const down = s.querySelector(':scope > .section-head .move-btn[data-dir="down"]');
    if (up) up.disabled = i === 0;
    if (down) down.disabled = i === sections.length - 1;
  });
}

// ---- dismissible help popovers ----

let openPopover = null;

function togglePopover(btn) {
  const pop = btn.parentElement.querySelector('.help-popover');
  if (openPopover === pop) { closePopover(); return; }
  if (openPopover) closePopover();
  pop.hidden = false;
  btn.setAttribute('aria-expanded', 'true');
  openPopover = pop;
  openPopover._btn = btn;
}

function closePopover() {
  if (!openPopover) return;
  openPopover.hidden = true;
  openPopover._btn.setAttribute('aria-expanded', 'false');
  openPopover = null;
}

function initPopovers() {
  document.querySelectorAll('.help-btn').forEach((btn) => {
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      togglePopover(btn);
    });
  });
  document.addEventListener('click', (e) => {
    if (openPopover && !e.target.closest('.help-popover') && !e.target.closest('.help-btn')) closePopover();
  });
  // capture:true so a popover closes immediately on Escape.
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && openPopover) closePopover();
  }, true);
}

// ---- Hardware drawer ----
// The user asked for this explicitly: don't make them guess what hardware
// is running the sim/training — show it, and use it as the basis for the
// Create Policy panel's num_envs suggestion + time estimate below. Used to
// be a top-of-page bar showing only THIS machine; once training could also
// run on Kaggle, "the machine" stopped being a single answer, so this is
// now a full drawer (like Docs) showing both side by side, plus why
// num_envs/the time estimate differ between them (see
// TrainingManager.estimate()'s backend param — local and Kaggle are pooled
// from separate history, never mixed).

const hardwarePanel = $('#hardware-panel');
let systemInfo = null;

// info.kaggle_profile entries are undefined until this session's server has
// actually restarted with them (Python doesn't hot-reload — see
// legged_gym/control/*.py edits) — fall back to an explicit "–" instead of
// silently rendering "undefined"/"NaN", which is confusing to tell apart
// from a real value.
function fmtOrDash(v, suffix = '') {
  return (v === undefined || v === null) ? '–' : `${v}${suffix}`;
}
function renderHardwarePanel(info) {
  if (!hardwarePanel) return;
  const kp = info.kaggle_profile || {};
  hardwarePanel.innerHTML = '';

  const local = document.createElement('div');
  local.className = 'hw-section';
  local.innerHTML = `<h2>This machine <span class="hw-badge">live, measured</span></h2>`;
  const localDl = document.createElement('dl');
  const localRows = [
    ['OS', info.os], ['Machine', info.machine], ['CPU', info.cpu_brand],
    ['Cores', info.cpu_count], ['RAM', `${info.ram_gb ?? '?'} GB`],
    ['GPU', info.cuda_available ? 'CUDA available (unused — local training runs CPU)'
      : info.mps_available ? 'Metal available (unused — local training runs CPU)' : 'none'],
    ['Simulator', `${info.simulator} (${info.genesis_backend})`],
    ['Control backend', info.control_backend],
    ['Suggested parallel envs', `${info.suggested_num_envs.comfortable}–${info.suggested_num_envs.upper}`],
  ];
  for (const [k, v] of localRows) {
    const dt = document.createElement('dt'); dt.textContent = k;
    const dd = document.createElement('dd'); dd.textContent = v;
    localDl.appendChild(dt); localDl.appendChild(dd);
  }
  local.appendChild(localDl);
  const localP = document.createElement('p');
  localP.textContent = 'Every environment runs vectorized but not free — more parallel envs than a few per '
    + 'CPU core stops scaling training speed. The suggested range above comes from core count; the time '
    + 'estimate in Create Policy switches to real measured numbers once at least one local job has finished.';
  local.appendChild(localP);
  hardwarePanel.appendChild(local);

  const kaggle = document.createElement('div');
  kaggle.className = 'hw-section';
  kaggle.innerHTML = info.kaggle_available
    ? `<h2>Kaggle (free GPU tier) <span class="hw-badge">measured once, not live</span></h2>`
    : `<h2>Kaggle (free GPU tier) <span class="hw-badge">not configured</span></h2>`;
  if (info.kaggle_available && Object.keys(kp).length === 0) {
    // kaggle_profile is missing entirely, not just partially — the server
    // process predates it (Python doesn't hot-reload code changes) rather
    // than Kaggle itself withholding data. A dash-filled table here would
    // look like a real "unknown" answer instead of a stale-server symptom.
    const p = document.createElement('p');
    p.textContent = 'This server needs a restart to show Kaggle\'s profile (its running process predates '
      + 'this panel\'s data).';
    kaggle.appendChild(p);
  } else if (info.kaggle_available) {
    const kaggleDl = document.createElement('dl');
    const kaggleRows = [
      ['GPU', fmtOrDash(kp.gpu)], ['Compute capability', fmtOrDash(kp.compute_capability)],
      ['VRAM', fmtOrDash(kp.vram_gb, ' GB')],
      ['CPU cores', fmtOrDash(kp.cpu_cores)], ['RAM', fmtOrDash(kp.ram_gb, ' GB')],
      ['Simulator', kp.simulator ? `${kp.simulator} (not Genesis — see Docs)` : '–'],
      ['Per-job bootstrap', kp.bootstrap_overhead_s != null
        ? `~${Math.round(kp.bootstrap_overhead_s / 60)} min (fresh venv + Isaac Gym install, every job)` : '–'],
      ['Session cap', kp.session_cap_hours != null
        ? `${kp.session_cap_hours}h (Kaggle's own GPU session limit)` : '–'],
      ['Suggested parallel envs', kp.suggested_num_envs
        ? `${kp.suggested_num_envs.comfortable}–${kp.suggested_num_envs.upper}` : '–'],
    ];
    for (const [k, v] of kaggleRows) {
      const dt = document.createElement('dt'); dt.textContent = k;
      const dd = document.createElement('dd'); dd.textContent = v;
      kaggleDl.appendChild(dt); kaggleDl.appendChild(dd);
    }
    kaggle.appendChild(kaggleDl);
    const kaggleP = document.createElement('p');
    kaggleP.textContent = 'Not a live probe (there\'s no Kaggle session to query without spending a kernel), '
      + 'but not a guess either — measured directly with a dedicated diagnostic kernel (nvidia-smi, '
      + 'torch.cuda.get_device_properties, /proc/meminfo — see HANDOFF_kaggle_cloud_gpu.md). Kaggle assigns '
      + 'this per session on its free tier, so a future session could get something different. Genesis\'s GPU '
      + 'backend needs Volta+ hardware this tier doesn\'t have, so Kaggle jobs run Isaac Gym instead — a '
      + 'different simulator than every local job (see Docs → Simulators). Its own time estimate in Create '
      + 'Policy is measured separately from local runs, and includes the per-job bootstrap above, which '
      + 'dominates a short job\'s wall-clock time in a way local runs never account for. The suggested '
      + 'parallel-envs range is real too, not a guess — a diagnostic kernel confirmed g1 creates cleanly at '
      + '4096 envs on this exact P100 (no OOM), matching typical community guidance for a 16GB GPU on a '
      + 'non-vision humanoid task.';
    kaggle.appendChild(kaggleP);
  } else {
    const p = document.createElement('p');
    p.textContent = 'No ~/.kaggle/kaggle.json found on the server — the Kaggle backend isn\'t set up on this machine.';
    kaggle.appendChild(p);
  }
  if (info.kaggle_available) {
    const quota = document.createElement('div');
    quota.id = 'kaggle-quota-panel';
    kaggle.insertBefore(quota, kaggle.children[1] || null);
  }
  hardwarePanel.appendChild(kaggle);
  renderKaggleQuota();

  const choose = document.createElement('div');
  choose.innerHTML = '<h2>Choosing where to train</h2>';
  const chooseP = document.createElement('p');
  chooseP.textContent = 'Create Policy\'s "Run on" toggle picks the backend per job — the num_envs suggestion '
    + 'and time estimate shown there always reflect whichever one is selected, using that backend\'s own '
    + 'history, never the other one\'s.';
  choose.appendChild(chooseP);
  hardwarePanel.appendChild(choose);
}

// Which backends this server will actually accept right now. The list
// itself is the server's (system_info()'s `backends`, derived from the
// TrainingBackend registry); the only thing filtered here is a remote
// backend whose credentials aren't set up server-side — a Kaggle job would
// otherwise fail immediately with a credentials error. The fallback covers
// an older server that doesn't send `backends` yet.
function offeredBackends(info) {
  const all = Array.isArray(info.backends) && info.backends.length
    ? info.backends
    : [{ id: 'local', label: 'This machine', remote: false },
       { id: 'kaggle', label: 'Kaggle (GPU)', remote: true }];
  return all.filter((b) => (b.id === 'kaggle' ? !!info.kaggle_available : true));
}

// Rebuilds the "Run on" tabs from that list. Clicks are handled by a
// delegated listener on the container, so replacing these buttons is safe.
function renderTrainBackendTabs(backends) {
  trainBackendTabs.innerHTML = '';
  backends.forEach((b) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.dataset.backend = b.id;
    btn.textContent = `${b.remote ? '\u2601\uFE0F' : '\uD83D\uDCBB'} ${b.label}`;
    btn.classList.toggle('active', b.id === trainBackend);
    trainBackendTabs.appendChild(btn);
  });
}

// The suggestion (both the number and the hint text) reflects whichever
// backend is currently selected — local's is CPU-core-based, Kaggle's comes
// from a real diagnostic kernel (see kaggle_profile's own comment in
// training.py) — never a blend of the two.
function updateEnvsHint() {
  if (!systemInfo) return;
  if (trainBackend === 'kaggle') {
    const kp = systemInfo.kaggle_profile;
    if (!kp || !kp.suggested_num_envs) {
      trainEnvsHint.textContent = 'Suggested range unavailable — this server needs a restart to pick up Kaggle\'s profile.';
      return;
    }
    if (!envsFieldTouched) trainEnvs.value = kp.suggested_num_envs.comfortable;
    trainEnvsHint.textContent =
      `Suggested for Kaggle's GPU: ${kp.suggested_num_envs.comfortable}–${kp.suggested_num_envs.upper} ` +
      `— confirmed g1 creates cleanly up to 4096 envs on that hardware (see Hardware tab).`;
  } else {
    const s = systemInfo.suggested_num_envs;
    if (!envsFieldTouched) trainEnvs.value = s.comfortable;
    trainEnvsHint.textContent =
      `Suggested for this machine: ${s.comfortable}–${s.upper} ` +
      `(${systemInfo.cpu_count} cores detected) — more scales training speed less on CPU past that.`;
  }
}

// ---- Kaggle weekly GPU budget ----
// Live numbers from Kaggle's own API (ControlService.kaggle_quota ->
// backends/kaggle.py::kaggle_quota, cached server-side for a minute; asking
// costs nothing, it doesn't start a kernel). Only Kaggle gets a meter: local
// training spends no budget, so there's nothing to count there.
const kaggleChip = $('#kaggle-quota-chip');
let kaggleQuota = null;
let kaggleQuotaRetry = null;

function fmtHoursMinutes(seconds) {
  const m = Math.max(0, Math.round(seconds / 60));
  const h = Math.floor(m / 60);
  return h ? `${h} h ${String(m % 60).padStart(2, '0')} min` : `${m} min`;
}
function fmtResetsIn(iso) {
  if (!iso) return '';
  const t = new Date(iso);
  const ms = t - Date.now();
  const when = t.toLocaleString([], { weekday: 'short', hour: '2-digit', minute: '2-digit' });
  return ms > 0 ? `resets ${when} (in ${fmtHoursMinutes(ms / 1000)})` : `reset due ${when}`;
}

function renderKaggleQuota() {
  const q = kaggleQuota;
  const show = !!(q && q.available);
  if (kaggleChip) kaggleChip.hidden = !show;
  const panel = document.getElementById('kaggle-quota-panel');
  if (!show) {
    if (panel) panel.innerHTML = '';
    return;
  }
  const g = q.gpu;
  if (q.state !== 'ok' || !g) {
    kaggleChip.querySelector('.kq-left').textContent = q.state === 'error' ? 'unavailable' : '…';
    kaggleChip.querySelector('.kq-sub').textContent = '';
    kaggleChip.title = q.error ? `Kaggle quota unavailable: ${q.error}` : 'Asking Kaggle…';
    if (panel) panel.innerHTML = `<p>${q.state === 'error' ? 'Could not read the quota from Kaggle: ' + escapeHtml(q.error || '') : 'Asking Kaggle for this week\'s quota…'}</p>`;
    return;
  }
  const usedPct = g.allowed_s ? Math.min(100, 100 * g.used_s / g.allowed_s) : 0;
  const resPct = g.allowed_s ? Math.min(100 - usedPct, 100 * g.reserved_s / g.allowed_s) : 0;
  const leftFrac = g.allowed_s ? g.remaining_s / g.allowed_s : 0;
  const resets = fmtResetsIn(q.resets_at);
  kaggleChip.classList.toggle('low', leftFrac < 0.3 && leftFrac >= 0.1);
  kaggleChip.classList.toggle('out', leftFrac < 0.1);
  kaggleChip.querySelector('.kq-used').style.width = `${usedPct}%`;
  kaggleChip.querySelector('.kq-reserved').style.width = `${resPct}%`;
  kaggleChip.querySelector('.kq-left').textContent = `${fmtHoursMinutes(g.remaining_s)} left`;
  kaggleChip.querySelector('.kq-sub').textContent = `of ${g.allowed_h} h`;
  kaggleChip.title = `Kaggle GPU this week: ${fmtHoursMinutes(g.used_s)} used`
    + (g.reserved_s ? `, ${fmtHoursMinutes(g.reserved_s)} reserved by running kernels` : '')
    + `, ${fmtHoursMinutes(g.remaining_s)} left of ${g.allowed_h} h. ${resets}.`
    + (q.error ? ` (last refresh failed: ${q.error})` : '') + ' Click for details.';
  if (panel) {
    const tpu = q.tpu && q.tpu.allowed_s ? `<dt>TPU</dt><dd>${fmtHoursMinutes(q.tpu.remaining_s)} left of ${q.tpu.allowed_h} h (unused by RUgiar)</dd>` : '';
    panel.innerHTML = `
      <h3 style="margin:.2rem 0 0">This week's GPU budget <span class="hw-badge">live from Kaggle</span></h3>
      <div class="kq-panel-bar"><span class="kq-used" style="width:${usedPct}%"></span><span class="kq-reserved" style="width:${resPct}%"></span></div>
      <dl>
        <dt>Left</dt><dd><strong>${fmtHoursMinutes(g.remaining_s)}</strong> of ${g.allowed_h} h</dd>
        <dt>Used</dt><dd>${fmtHoursMinutes(g.used_s)}</dd>
        <dt>Running now</dt><dd>${g.reserved_s ? fmtHoursMinutes(g.reserved_s) + ' reserved by running kernels' : 'nothing'}</dd>
        <dt>Resets</dt><dd>${escapeHtml(resets)}</dd>
        ${tpu}
      </dl>
      <p>Kaggle counts wall-clock time while a GPU kernel runs, including its setup. One kernel trains two variants side by side on its two GPUs, so a 100-minute round costs about 1 h 45 min of this budget: ${Math.floor(g.remaining_s / 6300)} more rounds like that fit before the reset. Unused hours do not carry over.</p>`;
  }
  if (typeof trainBackendHint !== 'undefined' && trainBackend === 'kaggle') {
    const base = 'Runs on a free Kaggle GPU kernel instead of this machine’s CPU — much faster, and there’s no live iteration count while it runs. Clone-from uploads the base checkpoint to Kaggle automatically (as a private Dataset) before the kernel starts.';
    const mins = Number(trainMinutes && trainMinutes.value) || 0;
    const short = mins && mins * 60 > g.remaining_s ? ` ⚠ This job asks for ${mins} min but only ${fmtHoursMinutes(g.remaining_s)} are left.` : '';
    trainBackendHint.textContent = `${base} Budget: ${fmtHoursMinutes(g.remaining_s)} of ${g.allowed_h} h left this week (${resets}).${short}`;
  }
}

function refreshKaggleQuota(force = false) {
  call('kaggle_quota', force ? { force: true } : {}).then((q) => {
    kaggleQuota = q;
    renderKaggleQuota();
    clearTimeout(kaggleQuotaRetry);
    // The server answers at once and fetches in the background, so the
    // very first answer is 'loading' — ask again shortly instead of waiting
    // a full minute.
    if (q.available && q.state === 'loading') kaggleQuotaRetry = setTimeout(refreshKaggleQuota, 3000);
  }).catch((e) => console.warn('kaggle_quota unavailable:', e.message));
}
setInterval(() => { if (ws && ws.readyState === WebSocket.OPEN) refreshKaggleQuota(); }, 60000);
if (kaggleChip) kaggleChip.addEventListener('click', () => { refreshKaggleQuota(true); if (openDrawerName !== 'hardware') openDrawer('hardware'); });

function refreshSystemInfo() {
  call('system_info').then((info) => {
    systemInfo = info;
    renderHardwarePanel(info);
    updateEnvsHint();
    updateEstimate();

    // The choices come from the server's backend registry (see
    // legged_gym/control/backends/ and system_info()'s `backends`), not from
    // a list written out here — a new backend descriptor shows up as a new
    // tab with no change to this file.
    const offered = offeredBackends(info);
    renderTrainBackendTabs(offered);
    // One choice is not a choice: with only 'local' offerable (the usual
    // case — no ~/.kaggle/kaggle.json server-side, see kaggle_available)
    // there's nothing to toggle, so the row stays hidden exactly as before.
    trainBackendRow.hidden = offered.length < 2;
    if (!offered.some((b) => b.id === trainBackend)) {
      setTrainBackend('local');
      updateCommandPreview();
    }
  }).catch((e) => {
    if (hardwarePanel) hardwarePanel.textContent = 'System info unavailable.';
    console.warn('system_info unavailable:', e.message);
  });
}

// ---- create policy (training) ----
// The whole point of this panel, per the user ask: never hide the actual
// command behind the form — #train-cmd-preview always shows the rugiar CLI
// invocation (legged_gym/cli/rugiar.py) that reproduces what this Start
// button is about to do via ControlService.start_training()/
// TrainingManager.start(), so it's copy-pasteable into a real terminal.

const btnNewPolicy = $('#btn-new-policy');
const createPolicyForm = $('#create-policy-form');
const trainBackendRow = $('#train-backend-row');
const trainBackendTabs = $('#train-backend');
const trainBackendHint = $('#train-backend-hint');
const trainName = $('#train-name');
const trainBase = $('#train-base');
const trainBaseSimWarning = $('#train-base-sim-warning');
const trainTask = $('#train-task');
const trainMotionRow = $('#train-motion-row');
const trainMotion = $('#train-motion');
const trainCommandEnvelopeRow = $('#train-command-envelope-row');
const trainTargetVarsGroup = $('#train-target-vars-group');
const trainPushRow = $('#train-push-row');
const trainIters = $('#train-iters');
const trainMinutes = $('#train-minutes');
trainMinutes.addEventListener('input', () => { if (trainBackend === 'kaggle') renderKaggleQuota(); });
const trainEnvs = $('#train-envs');
const trainEnvsHint = $('#train-envs-hint');
const trainVxLo = $('#train-vx-lo'), trainVxHi = $('#train-vx-hi');
const trainVyLo = $('#train-vy-lo'), trainVyHi = $('#train-vy-hi');
const trainYawLo = $('#train-yaw-lo'), trainYawHi = $('#train-yaw-hi');
// The 4 always-visible target-variable fields (see TARGET_VAR_KEYS below) —
// one {abs, pct, ref, note, warn} element set per registered variable, keyed
// the same way trainingCatalog.variables/task_defaults().variables are.
const TARGET_VAR_KEYS = ['base_height', 'lin_vel_z', 'ang_vel_xy', 'orientation_tilt'];
const targetVarEls = Object.fromEntries(TARGET_VAR_KEYS.map((key) => [key, {
  abs: $(`#target-abs-${key}`),
  pct: $(`#target-pct-${key}`),
  ref: $(`#target-ref-${key}`),
  note: $(`#target-note-${key}`),
  warn: $(`#target-warn-${key}`),
}]));
const trainPush = $('#train-push');
const trainPushVel = $('#train-push-vel');
const trainPushInterval = $('#train-push-interval');
const trainPushDir = $('#train-push-dir');
const trainEntropyCoef = $('#train-entropy-coef');
const trainRewardScales = $('#train-reward-scales');
const trainCmdPreview = $('#train-cmd-preview');
const trainCmdCopy = $('#train-cmd-copy');
trainCmdCopy.addEventListener('click', () => copyToClipboard(trainCmdPreview.textContent, trainCmdCopy));
const trainEstimate = $('#train-estimate');
const trainError = $('#train-error');
const btnStartTraining = $('#btn-start-training');
const trainingJobsEl = $('#policy-training-jobs');

// ---- fuse policies (see legged_gym/control/fusion.py + rugiar fuse) ----
const btnFusePolicy = $('#btn-fuse-policy');
const fusePolicyForm = $('#fuse-policy-form');
const fuseSourcesEl = $('#fuse-sources');
const fuseMethod = $('#fuse-method');
const fuseMethodDescription = $('#fuse-method-description');
const fuseName = $('#fuse-name');
const fuseTaskWarning = $('#fuse-task-warning');
const fuseTaskRow = $('#fuse-task-row');
const fuseExportTask = $('#fuse-export-task');
const fuseCmdPreview = $('#fuse-cmd-preview');
const fuseCmdCopy = $('#fuse-cmd-copy');
fuseCmdCopy.addEventListener('click', () => copyToClipboard(fuseCmdPreview.textContent, fuseCmdCopy));
const fuseWarningsEl = $('#fuse-warnings');
const fuseErrorEl = $('#fuse-error');
const btnStartFusion = $('#btn-start-fusion');

function showFuseError(msg) {
  fuseErrorEl.textContent = msg;
  fuseErrorEl.classList.toggle('show', !!msg);
}

function showFuseWarnings(warnings) {
  fuseWarningsEl.textContent = (warnings || []).map((w) => `⚠ ${w}`).join('\n');
  fuseWarningsEl.classList.toggle('show', !!(warnings || []).length);
}

// One checkbox + weight input per fusable local policy (train_checkpoint.pt
// present — same requirement Clone-from has). Checked state/weights survive
// a catalog refresh (e.g. right after this very panel fuses something) by
// name, same spirit as refreshTrainingCatalog()'s prevTask/prevBase.
function refreshFuseSources() {
  const prev = new Map(fuseCheckedSources().map((s) => [s.name, s.weight]));
  fuseSourcesEl.innerHTML = '';
  for (const p of trainingCatalog?.fusable_policies || []) {
    const row = document.createElement('div');
    row.className = 'fuse-source-row';

    const checkbox = document.createElement('input');
    checkbox.type = 'checkbox';
    checkbox.value = p.name;
    checkbox.className = 'fuse-source-checkbox';
    checkbox.checked = prev.has(p.name);

    const label = document.createElement('label');
    label.textContent = p.name;

    const task = document.createElement('span');
    task.className = 'fuse-source-task';
    // category is a free-form, purely-cosmetic label some sources carry
    // (e.g. an externally-imported full-body G1 policy vs one this repo
    // trained itself under the same task) — see TrainingManager.
    // register_source()'s docstring. Absent for most sources; falls back
    // to just the task name, same as before this field existed.
    task.textContent = p.category ? `${p.task} · ${p.category}` : p.task;

    const weight = document.createElement('input');
    weight.type = 'number';
    weight.min = '0'; weight.step = 'any';
    weight.className = 'fuse-source-weight';
    weight.value = prev.get(p.name) ?? '1';
    weight.disabled = !checkbox.checked;

    checkbox.addEventListener('change', () => {
      weight.disabled = !checkbox.checked;
      refreshFuseTaskDisambiguation();
      updateFuseCmdPreview();
    });
    weight.addEventListener('input', updateFuseCmdPreview);

    row.append(checkbox, label, task, weight);
    fuseSourcesEl.appendChild(row);
  }
}

function fuseCheckedSources() {
  return Array.from(fuseSourcesEl.querySelectorAll('.fuse-source-row')).flatMap((row) => {
    const checkbox = row.querySelector('.fuse-source-checkbox');
    if (!checkbox.checked) return [];
    const name = checkbox.value;
    const task = trainingCatalog?.fusable_policies?.find((p) => p.name === name)?.task;
    const weight = parseFloat(row.querySelector('.fuse-source-weight').value);
    return [{ name, task, weight }];
  });
}

function refreshFuseMethods() {
  const prev = fuseMethod.value;
  fuseMethod.innerHTML = '';
  for (const m of trainingCatalog?.fusion_methods || []) {
    const opt = document.createElement('option');
    opt.value = m.id;
    opt.textContent = m.available ? m.label : `${m.label} (coming soon)`;
    opt.disabled = !m.available;
    opt.title = m.description;
    fuseMethod.appendChild(opt);
  }
  if ([...fuseMethod.options].some((o) => o.value === prev && !o.disabled)) {
    fuseMethod.value = prev;
  } else {
    const firstAvailable = [...fuseMethod.options].find((o) => !o.disabled);
    if (firstAvailable) fuseMethod.value = firstAvailable.value;
  }
  updateFuseMethodDescription();
}

function updateFuseMethodDescription() {
  const info = trainingCatalog?.fusion_methods?.find((m) => m.id === fuseMethod.value);
  fuseMethodDescription.textContent = info?.description || '';
}

// export_task only needs deciding when the checked sources disagree on
// task — see TrainingManager.fuse_policies()'s docstring for why a
// mismatched task is a warning, not a hard stop, and why THIS field still
// has to be a real, obs/action-compatible task regardless.
function refreshFuseTaskDisambiguation() {
  const sources = fuseCheckedSources();
  const tasks = [...new Set(sources.map((s) => s.task).filter(Boolean))];
  if (tasks.length <= 1) {
    fuseTaskWarning.hidden = true;
    fuseTaskRow.hidden = true;
    updateFuseCmdPreview();
    return;
  }
  fuseTaskWarning.hidden = false;
  fuseTaskWarning.textContent =
    `Checked sources span different tasks (${tasks.join(', ')}) — pick which one the fused policy is registered under.`;
  fuseTaskRow.hidden = false;
  const prev = fuseExportTask.value;
  fuseExportTask.innerHTML = '';
  for (const t of tasks) {
    const opt = document.createElement('option');
    opt.value = t; opt.textContent = t;
    fuseExportTask.appendChild(opt);
  }
  if (tasks.includes(prev)) fuseExportTask.value = prev;
  updateFuseCmdPreview();
}

function updateFuseCmdPreview() {
  const sources = fuseCheckedSources();
  const parts = ['rugiar fuse'];
  if (sources.length) parts.push(`--policies ${sources.map((s) => s.name).join(' ')}`);
  if (fuseName.value.trim()) parts.push(`--name ${fuseName.value.trim()}`);
  if (sources.some((s) => s.weight !== 1 && Number.isFinite(s.weight))) {
    parts.push(`--weights ${sources.map((s) => (Number.isFinite(s.weight) ? s.weight : '?')).join(' ')}`);
  }
  if (fuseMethod.value && fuseMethod.value !== 'weighted_average') parts.push(`--method ${fuseMethod.value}`);
  if (!fuseTaskRow.hidden && fuseExportTask.value) parts.push(`--export_task ${fuseExportTask.value}`);
  fuseCmdPreview.textContent = parts.join(' ');
}

fuseName.addEventListener('input', updateFuseCmdPreview);
fuseMethod.addEventListener('change', () => { updateFuseMethodDescription(); updateFuseCmdPreview(); });
fuseExportTask.addEventListener('change', updateFuseCmdPreview);

btnFusePolicy.addEventListener('click', () => {
  const opening = fusePolicyForm.hidden;
  fusePolicyForm.hidden = !opening;
  btnFusePolicy.textContent = opening ? 'Cancel' : '⚛ Fuse policies…';
  if (opening) {
    showFuseError('');
    showFuseWarnings([]);
    refreshFuseSources();
    refreshFuseMethods();
    refreshFuseTaskDisambiguation();
    updateFuseCmdPreview();
  }
});

fusePolicyForm.addEventListener('submit', (e) => {
  e.preventDefault();
  const sources = fuseCheckedSources();
  const name = fuseName.value.trim();

  if (sources.length < 2) return showFuseError('Check at least 2 policies to fuse.');
  if (sources.some((s) => !Number.isFinite(s.weight) || s.weight < 0)) {
    return showFuseError('Every checked policy needs a weight ≥ 0.');
  }
  if (sources.every((s) => s.weight === 0)) return showFuseError('At least one weight must be greater than 0.');
  if (!name) return showFuseError('Output policy name is required.');
  // Same "no silent overwrite" guard createPolicyForm enforces (see its own
  // submit handler above) — finalize-style writers refuse to touch an
  // existing policies/<name>/ rather than overwrite it.
  if ((latestStatus?.policies || []).includes(name)) {
    return showFuseError(
      `'${name}' already exists — fusing into this name would overwrite its checkpoint. Pick a different name (e.g. '${name}_2').`);
  }
  if (!fuseTaskRow.hidden && !fuseExportTask.value) return showFuseError('Pick which task to register the fused policy under.');

  showFuseError('');
  showFuseWarnings([]);
  btnStartFusion.disabled = true;
  call('fuse_policies', {
    names: sources.map((s) => s.name),
    out_name: name,
    weights: sources.map((s) => s.weight),
    method: fuseMethod.value,
    export_task: !fuseTaskRow.hidden ? fuseExportTask.value : null,
  }).then((result) => {
    fusePolicyForm.reset();
    // The new policy needs to show up in the Clone-from/Fuse-from lists right
    // away, not just the Policies list (which status() already refreshes on
    // its own) — same refresh a just-finished training job triggers (see
    // poll()'s justFinished branch below).
    refreshTrainingCatalog();
    // Fusion succeeded either way — a warning (e.g. "sources trained on
    // different simulators") is informational, not a reason to keep the form
    // open. fuse_policies() already baked it into the new policy's
    // meta.json (see TrainingManager.fuse_policies()), so it's not lost —
    // it shows up under that policy's own info popup (renderPolicyInfo()'s
    // "Fusion" section) instead of flashing here and disappearing.
    fusePolicyForm.hidden = true;
    btnFusePolicy.textContent = '⚛ Fuse policies…';
  }).catch((e) => {
    showFuseError(e.message);
  }).finally(() => {
    btnStartFusion.disabled = false;
  });
});

// ---- distill policy (see legged_gym/control/distillation.py + rugiar distill) ----
const btnDistillPolicy = $('#btn-distill-policy');
const distillPolicyForm = $('#distill-policy-form');
const distillTeacher = $('#distill-teacher');
const distillName = $('#distill-name');
const distillTask = $('#distill-task');
const distillMethod = $('#distill-method');
const distillMethodDescription = $('#distill-method-description');
const distillRolloutSteps = $('#distill-rollout-steps');
const distillBcEpochs = $('#distill-bc-epochs');
const distillLr = $('#distill-lr');
const distillNumEnvs = $('#distill-num-envs');
const distillCmdPreview = $('#distill-cmd-preview');
const distillCmdCopy = $('#distill-cmd-copy');
distillCmdCopy.addEventListener('click', () => copyToClipboard(distillCmdPreview.textContent, distillCmdCopy));
const distillErrorEl = $('#distill-error');
const btnStartDistillation = $('#btn-start-distillation');

function showDistillError(msg) {
  distillErrorEl.textContent = msg;
  distillErrorEl.classList.toggle('show', !!msg);
}

// Every local policy is a valid teacher — unlike Fuse's source list, one
// with no train_checkpoint.pt (e.g. 'stable') is exactly the normal case
// here, not one to exclude. Only a checkpoint.pt is required (see
// TrainingManager.start_distillation()'s own validation).
function refreshDistillTeachers() {
  const prev = distillTeacher.value;
  distillTeacher.innerHTML = '';
  for (const p of trainingCatalog?.base_policies || []) {
    const opt = document.createElement('option');
    opt.value = p.name;
    opt.textContent = !p.checkpoint ? `${p.name} (no checkpoint on this machine)` : p.name;
    opt.disabled = !p.checkpoint;
    distillTeacher.appendChild(opt);
  }
  if ([...distillTeacher.options].some((o) => o.value === prev && !o.disabled)) {
    distillTeacher.value = prev;
  }
  refreshDistillTaskDefault();
}

// Defaults the target task to the teacher's own — a real override, not just
// a placeholder, since a teacher can be deliberately distilled into a
// different (but obs/action-compatible) task's architecture.
function refreshDistillTaskDefault() {
  const prevTask = distillTask.value;
  distillTask.innerHTML = '';
  for (const t of trainingCatalog?.tasks || []) {
    const opt = document.createElement('option');
    opt.value = t; opt.textContent = t;
    distillTask.appendChild(opt);
  }
  const teacherTask = trainingCatalog?.base_policies?.find((p) => p.name === distillTeacher.value)?.task;
  if ([...distillTask.options].some((o) => o.value === prevTask)) {
    distillTask.value = prevTask;
  } else if (teacherTask && [...distillTask.options].some((o) => o.value === teacherTask)) {
    distillTask.value = teacherTask;
  }
}

function refreshDistillMethods() {
  const prev = distillMethod.value;
  distillMethod.innerHTML = '';
  for (const m of trainingCatalog?.distill_methods || []) {
    const opt = document.createElement('option');
    opt.value = m.id;
    opt.textContent = m.available ? m.label : `${m.label} (coming soon)`;
    opt.disabled = !m.available;
    opt.title = m.description;
    distillMethod.appendChild(opt);
  }
  if ([...distillMethod.options].some((o) => o.value === prev && !o.disabled)) {
    distillMethod.value = prev;
  } else {
    const firstAvailable = [...distillMethod.options].find((o) => !o.disabled);
    if (firstAvailable) distillMethod.value = firstAvailable.value;
  }
  updateDistillMethodDescription();
}

function updateDistillMethodDescription() {
  const info = trainingCatalog?.distill_methods?.find((m) => m.id === distillMethod.value);
  distillMethodDescription.textContent = info?.description || '';
}

function updateDistillCmdPreview() {
  const parts = ['rugiar distill'];
  if (distillTeacher.value) parts.push(`--teacher ${distillTeacher.value}`);
  parts.push(`--task ${distillTask.value || '<task>'}`);
  parts.push(`--name ${distillName.value.trim() || '<policy name>'}`);
  if (distillMethod.value && distillMethod.value !== 'behavior_cloning') parts.push(`--method ${distillMethod.value}`);
  if (distillRolloutSteps.value.trim()) parts.push(`--rollout_steps ${distillRolloutSteps.value.trim()}`);
  if (distillBcEpochs.value.trim()) parts.push(`--bc_epochs ${distillBcEpochs.value.trim()}`);
  if (distillLr.value.trim()) parts.push(`--lr ${distillLr.value.trim()}`);
  if (distillNumEnvs.value.trim()) parts.push(`--num_envs ${distillNumEnvs.value.trim()}`);
  distillCmdPreview.textContent = parts.join(' ');
}

distillTeacher.addEventListener('change', () => { refreshDistillTaskDefault(); updateDistillCmdPreview(); });
distillName.addEventListener('input', updateDistillCmdPreview);
distillTask.addEventListener('change', updateDistillCmdPreview);
distillMethod.addEventListener('change', () => { updateDistillMethodDescription(); updateDistillCmdPreview(); });
for (const el of [distillRolloutSteps, distillBcEpochs, distillLr, distillNumEnvs]) {
  el.addEventListener('input', updateDistillCmdPreview);
}

btnDistillPolicy.addEventListener('click', () => {
  const opening = distillPolicyForm.hidden;
  distillPolicyForm.hidden = !opening;
  btnDistillPolicy.textContent = opening ? 'Cancel' : '⏳ Distill policy…';
  if (opening) {
    showDistillError('');
    refreshDistillTeachers();
    refreshDistillMethods();
    updateDistillCmdPreview();
  }
});

distillPolicyForm.addEventListener('submit', (e) => {
  e.preventDefault();
  const teacher = distillTeacher.value;
  const task = distillTask.value;
  const name = distillName.value.trim();

  if (!teacher) return showDistillError('Pick a teacher policy.');
  if (!task) return showDistillError('Pick a target task.');
  if (!name) return showDistillError('Output policy name is required.');
  // Same "no silent overwrite" guard createPolicyForm/fusePolicyForm enforce.
  if ((latestStatus?.policies || []).includes(name)) {
    return showDistillError(
      `'${name}' already exists — distilling into this name would overwrite its checkpoint. Pick a different name (e.g. '${name}_2').`);
  }
  const rolloutSteps = distillRolloutSteps.value.trim() ? parseInt(distillRolloutSteps.value, 10) : null;
  const bcEpochs = distillBcEpochs.value.trim() ? parseInt(distillBcEpochs.value, 10) : null;
  const lr = distillLr.value.trim() ? parseFloat(distillLr.value) : null;
  const numEnvs = distillNumEnvs.value.trim() ? parseInt(distillNumEnvs.value, 10) : null;
  if (rolloutSteps !== null && (!Number.isFinite(rolloutSteps) || rolloutSteps <= 0)) {
    return showDistillError('Rollout steps must be a positive number.');
  }
  if (bcEpochs !== null && (!Number.isFinite(bcEpochs) || bcEpochs <= 0)) {
    return showDistillError('BC epochs must be a positive number.');
  }
  if (lr !== null && (!Number.isFinite(lr) || lr <= 0)) return showDistillError('Learning rate must be a positive number.');
  if (numEnvs !== null && (!Number.isFinite(numEnvs) || numEnvs <= 0)) {
    return showDistillError('Parallel environments must be a positive number.');
  }

  showDistillError('');
  btnStartDistillation.disabled = true;
  call('start_distillation', {
    teacher, task, out_name: name, method: distillMethod.value,
    rollout_steps: rolloutSteps, bc_epochs: bcEpochs, lr, num_envs: numEnvs,
  }).then(() => {
    // Same "runs out-of-process, shows up in the training-jobs list" story
    // as createPolicyForm's own submit handler above — not fuse's blocking
    // one, since a BC rollout+train run takes real wall-clock time.
    showLoadingOverlay(`Distilling "${teacher}" into "${name}" — this runs in the background, watch its progress in the Policies list.`);
    transitionAutoHideTimer = setTimeout(hideTransitionOverlay, 8000);
    distillPolicyForm.reset();
    distillPolicyForm.hidden = true;
    btnDistillPolicy.textContent = '⏳ Distill policy…';
  }).catch((e) => {
    showDistillError(e.message);
  }).finally(() => {
    btnStartDistillation.disabled = false;
  });
});

let envsFieldTouched = false; // stop overwriting the field with the suggested
                               // default once the user has typed their own value
trainEnvs.addEventListener('input', () => { envsFieldTouched = true; }, { once: true });

function formatDuration(seconds) {
  if (seconds < 60) return `${Math.round(seconds)}s`;
  const m = Math.floor(seconds / 60), s = Math.round(seconds % 60);
  if (m < 60) return `${m}m ${s}s`;
  const h = Math.floor(m / 60);
  return `${h}h ${m % 60}m`;
}

let estimateDebounce = null;
// Mirrors legged_gym/scripts/web_train.py's TIME_BUDGET_CHUNK_ITERS — the
// wall-clock deadline for --max_minutes is only re-checked this often, so a
// run can overshoot its budget by up to this many iterations' worth of time.
const TIME_BUDGET_CHUNK_ITERS = 10;

function updateEstimate() {
  clearTimeout(estimateDebounce);
  estimateDebounce = setTimeout(() => {
    const iterations = parseInt(trainIters.value, 10);
    const minutes = parseFloat(trainMinutes.value);
    const numEnvs = parseInt(trainEnvs.value, 10);
    const hasIters = Number.isFinite(iterations) && iterations > 0;
    const hasMinutes = Number.isFinite(minutes) && minutes > 0;
    if (!hasIters && !hasMinutes) {
      trainEstimate.textContent = 'Estimated time: – (set an iteration count or a minute budget)';
      return;
    }
    if (!Number.isFinite(numEnvs) || numEnvs <= 0) { trainEstimate.textContent = 'Estimated time: –'; return; }
    // Estimates are never exact — per-iteration cost drifts with machine
    // load, so this is always phrased as "about", and a minutes budget
    // always shows the iteration count it's expected to buy (not just
    // "time-boxed to N minutes" with no sense of how much training that
    // actually is) — see TrainingManager.estimate()'s own docstring.
    const where = trainBackend === 'kaggle' ? 'on Kaggle' : 'on this machine';
    call('estimate_training_time', {
      num_envs: numEnvs,
      max_iterations: hasIters ? iterations : null,
      max_minutes: hasMinutes ? minutes : null,
      backend: trainBackend,
      // Disambiguates "local" into local-genesis vs local-mjlab history —
      // both persist backend="local" server-side (see
      // TrainingBackend.job_backend's docstring in training.py).
      task: trainTask.value || null,
    }).then((est) => {
      if (est.basis !== 'measured') {
        trainEstimate.textContent = hasMinutes && !hasIters
          ? `Estimated time: time-boxed to ${minutes} minute${minutes === 1 ? '' : 's'} — no runs ${where} yet, so an iteration count can't be estimated (the first run calibrates this).`
          : `Estimated time: no runs ${where} yet — the first one calibrates this estimate.`;
        return;
      }
      const boundBy = hasIters && hasMinutes
        ? (est.iterations < iterations ? 'minutes' : 'iterations')
        : hasMinutes ? 'minutes' : 'iterations';
      // Kaggle's ~3-4min per-job bootstrap (fresh venv + Isaac Gym install,
      // every job — see backends/kaggle.py) is baked into whatever history
      // exists, so it's already reflected in est.seconds; called out
      // separately here because it dominates a SHORT job's wall-clock time
      // in a way local runs never have to account for.
      const bootstrapNote = trainBackend === 'kaggle'
        ? ' (includes Kaggle’s ~3–4 min per-job environment bootstrap, baked into the history this is based on)' : '';
      trainEstimate.textContent = boundBy === 'minutes'
        ? `Estimated time: ~${est.iterations} iterations in ${minutes} minute${minutes === 1 ? '' : 's'} (approximate — based on ${est.samples} previous run${est.samples === 1 ? '' : 's'} ${where}; the wall-clock deadline is checked every ${TIME_BUDGET_CHUNK_ITERS} iterations, so the run may overshoot by a few iterations' worth of time)${bootstrapNote}.`
        : `Estimated time: ~${formatDuration(est.seconds)} for ${est.iterations} iterations (based on ${est.samples} previous run${est.samples === 1 ? '' : 's'} ${where})${bootstrapNote}${hasMinutes ? ` — also capped at ${minutes} minute${minutes === 1 ? '' : 's'}, whichever hits first` : ''}.`;
    }).catch(() => { trainEstimate.textContent = 'Estimated time: –'; });
  }, 250);
}

function showTrainError(msg) {
  trainError.textContent = msg;
  trainError.classList.toggle('show', !!msg);
}

// ---- target variables: 4 always-visible fields, each independently ----
// ---- optional (Absolute value, or a signed % change off a reference) ----
// Populated from TrainingManager.VARIABLE_REGISTRY (legged_gym/control/
// training.py) via training_catalog()'s 'variables' (task-independent:
// label/unit/source/flag/note) and task_defaults()'s 'variables'
// (task-dependent: reference, refetched on every task/clone-from change).
// See resolveTarget()/refreshTargetReferences() below.
let trainBackend = 'local'; // one of system_info()'s `backends` ids — see #train-backend's delegated click handler below
let targetReference = null; // {value: number|null, label: string} | null
let targetRange = null;     // [min, max] | null

// Shared by the tab click handler, restoreTrainFormConfig() (remembering the
// last-used backend across panel opens — see TRAIN_FORM_STORAGE_KEY), and
// refreshSystemInfo()'s kaggle_available correction, so all three apply the
// exact same backend-switch side effects instead of three copies drifting
// apart.
function setTrainBackend(value) {
  trainBackend = value;
  trainBackendTabs.querySelectorAll('button').forEach((b) => b.classList.toggle('active', b.dataset.backend === trainBackend));
  trainBackendHint.textContent = trainBackend === 'kaggle'
    ? 'Runs on a free Kaggle GPU kernel instead of this machine’s CPU — much faster, and there’s no live iteration count while it runs. Clone-from uploads the base checkpoint to Kaggle automatically (as a private Dataset) before the kernel starts.'
    : '';
  renderKaggleQuota();
  refreshCloneFromMismatchWarning();
}

// Kaggle jobs train under Isaac Gym, local jobs under Genesis (see
// TrainingJob.simulator's docstring in training.py) — different contact/PD
// dynamics, so fine-tuning a base trained under ONE engine on the OTHER is a
// real sim2sim transfer, not a guaranteed-compatible continuation. Not
// blocked server-side (see TrainingManager.start()'s own comment) — flagged
// here instead, so an informed choice still goes through.
function targetSimulator() {
  return trainBackend === 'kaggle' ? 'isaacgym' : 'genesis';
}

function refreshCloneFromMismatchWarning() {
  const base = trainingCatalog?.base_policies?.find((p) => p.name === trainBase.value);
  const baseSimulator = base?.simulator || 'genesis';
  const target = targetSimulator();
  if (base && baseSimulator !== target) {
    trainBaseSimWarning.textContent =
      `'${base.name}' was trained under ${baseSimulator === 'isaacgym' ? 'Isaac Gym' : 'Genesis'}, but this run ` +
      `will train under ${target === 'isaacgym' ? 'Isaac Gym (Kaggle)' : 'Genesis (this machine)'} — different ` +
      `contact/PD dynamics, so this fine-tune is a real sim2sim transfer, not a guaranteed-compatible continuation.`;
    trainBaseSimWarning.hidden = false;
  } else {
    trainBaseSimWarning.hidden = true;
  }
}

// targetReferences[key] = {value: number|null, label: string} | null — one
// per variable, all 4 resolved together off a single task_defaults() call
// (it already returns every registered variable's reference at once).
let targetReferences = {};

function renderVariableChrome() {
  for (const key of TARGET_VAR_KEYS) {
    const meta = trainingCatalog?.variables?.[key];
    const els = targetVarEls[key];
    if (meta) {
      els.note.textContent = `${meta.source === 'sensor' ? 'Real sensor' : 'Simulator ground truth'} — ${meta.note || ''}`;
    }
  }
}

function renderTargetReferences() {
  for (const key of TARGET_VAR_KEYS) {
    const els = targetVarEls[key];
    const unit = trainingCatalog?.variables?.[key]?.unit || '';
    const ref = targetReferences[key];
    if (!ref || ref.value == null) {
      els.ref.textContent = 'Reference: – (pick a task or clone-from base first)';
      els.warn.hidden = true;
      continue;
    }
    els.ref.textContent = `Reference: ${ref.value.toFixed(3)} ${unit} (${ref.label})`;
    // A 0 reference makes '% change' a no-op (any percent of 0 is still 0)
    // — the 3 non-height variables default to exactly 0 unless a clone-from
    // base already set a nonzero target, so this is a real footgun worth
    // flagging inline rather than letting someone type "+20%" and get
    // silently nothing.
    els.warn.hidden = ref.value !== 0;
    els.warn.textContent = 'Reference is 0 — % change has no effect here; use Absolute instead.';
  }
  updateCommandPreview();
}

function refreshTargetReferences() {
  const base = trainBase.value, task = trainTask.value;
  if (!task && !base) { targetReferences = {}; renderTargetReferences(); return; }
  // A clone-from base's reference is always its OWN task's default, not the
  // (possibly different) currently-selected target task — a '% change'
  // delta should be relative to what the base was actually trained at.
  // Same rule for every registered variable, base_height included.
  const referenceTask = base
    ? trainingCatalog?.base_policies.find((b) => b.name === base)?.task
    : task;
  if (!referenceTask) { renderTargetReferences(); return; }
  call('task_defaults', { task: referenceTask }).then((d) => {
    targetReferences = {};
    for (const key of TARGET_VAR_KEYS) {
      const v = d.variables?.[key];
      targetReferences[key] = {
        value: v?.reference ?? null,
        label: base ? `${base}'s task default` : `${referenceTask}'s default`,
      };
    }
    renderTargetReferences();
  }).catch(() => { targetReferences = {}; renderTargetReferences(); });
}

// ---- data-driven show/hide of the Genesis-only field-groups (S11) ----
// Command envelope, Target variables and Push disturbances only mean
// something for a task with a velocity-command/stability-target concept —
// gated on whether task_defaults(task).variables comes back with any keys
// at all (see TrainingManager.task_defaults()'s docstring: a motion-tracking
// task returns an EMPTY variables dict, not full-keyed-with-None) rather
// than a hardcoded task-name/family check, so this generalizes to any future
// non-locomotion task the same way it already does for Rugiar-G1-Mimic.
// currentTaskNeedsMotion drives the Motion-clip picker's visibility AND the
// submit-time validation below (see createPolicyForm's submit handler).
let currentTaskNeedsMotion = false;

function applyTaskFieldVisibility(hasEnvelopeVars, needsMotion) {
  trainCommandEnvelopeRow.hidden = !hasEnvelopeVars;
  trainTargetVarsGroup.hidden = !hasEnvelopeVars;
  trainPushRow.hidden = !hasEnvelopeVars;
  trainMotionRow.hidden = !needsMotion;
  currentTaskNeedsMotion = needsMotion;
  if (needsMotion && motionSupported && motionClipsCache.length === 0) refreshMotionList();
}

function refreshTaskFieldVisibility() {
  const task = trainTask.value;
  if (!task) { applyTaskFieldVisibility(true, false); return Promise.resolve(); }
  // Returns the promise (same reasoning as refreshRewardScaleFields()) so
  // restoreTrainFormConfig() can wait for the Motion-clip select to exist/
  // be populated before writing a saved clip path into it.
  return call('task_defaults', { task }).then((d) => {
    applyTaskFieldVisibility(Object.keys(d.variables || {}).length > 0, !!d.needs_motion_file);
  }).catch(() => applyTaskFieldVisibility(true, false));
}

// Resolves one variable's target from its Absolute/% change pair:
//   both blank -> null (unset, task default)
//   abs filled, pct blank -> the absolute number
//   pct filled, abs blank -> reference * (1 + pct/100), or undefined if no
//     reference has resolved yet (submit-time validation error)
//   both filled -> NaN (sentinel: ambiguous, submit-time validation error)
function resolveTarget(key) {
  const els = targetVarEls[key];
  const absRaw = els.abs.value.trim();
  const pctRaw = els.pct.value.trim();
  if (absRaw !== '' && pctRaw !== '') return NaN;
  if (absRaw !== '') return parseFloat(absRaw);
  if (pctRaw === '') return null;
  const ref = targetReferences[key];
  if (!ref || ref.value == null) return undefined;
  return ref.value * (1 + parseFloat(pctRaw) / 100);
}

function resolveAllTargets() {
  return Object.fromEntries(TARGET_VAR_KEYS.map((key) => [key, resolveTarget(key)]));
}

// Delegated, not bound per button: the buttons themselves are rebuilt from
// system_info()'s `backends` list (see renderTrainBackendTabs()), so binding
// to the elements that happen to exist at load time would drop the handler
// the moment a new backend appears in the registry.
trainBackendTabs.addEventListener('click', (ev) => {
  const btn = ev.target.closest('button[data-backend]');
  if (!btn || !trainBackendTabs.contains(btn)) return;
  setTrainBackend(btn.dataset.backend);
  updateCommandPreview();
  updateEnvsHint(); // different backend = different suggested range, see updateEnvsHint()
  updateEstimate(); // different backend = different history bucket, see estimate()
});

// ---- reward weights (advanced) — every <Cfg>.rewards.scales term the ----
// chosen task actually defines, one optional override field each. This is
// the direct answer to "what reward configurations aren't in the UI yet" —
// rather than hand-picking a few (alive, base_height, ...) and leaving the
// rest CLI-only, every term the backend's task_defaults().reward_scales
// returns gets a field, sourced from the task's own config so it never
// drifts out of sync with what a task actually rewards (see
// TrainingManager.task_defaults()'s docstring). Blank = task default,
// exactly like every other optional field in this form.
function refreshRewardScaleFields() {
  const base = trainBase.value, task = trainTask.value;
  const effectiveTask = task || trainingCatalog?.base_policies.find((b) => b.name === base)?.task;
  if (!effectiveTask) { renderRewardScaleFields({}); return Promise.resolve(); }
  // Returns the promise (rather than firing-and-forgetting like every other
  // "refresh a task-dependent field" helper in this file) so
  // restoreTrainFormConfig() can wait for these inputs to exist before
  // writing a saved value into them — they don't exist until this async
  // fetch resolves and renderRewardScaleFields() builds the DOM.
  return call('task_defaults', { task: effectiveTask }).then((d) => {
    renderRewardScaleFields(d.reward_scales || {}, d.reward_scale_notes || {});
  }).catch(() => renderRewardScaleFields({}, {}));
}

function renderRewardScaleFields(scales, notes = {}) {
  // Preserve whatever the user already typed for a term that's still
  // present after a task change (fine-tuning bases share the same reward
  // vocabulary almost always) — only terms that no longer exist get
  // dropped, silently, same as any other field that stops applying.
  const prevValues = {};
  trainRewardScales.querySelectorAll('input').forEach((el) => {
    if (el.value.trim() !== '') prevValues[el.dataset.term] = el.value;
  });

  trainRewardScales.innerHTML = '';
  for (const [term, defaultValue] of Object.entries(scales).sort(([a], [b]) => a.localeCompare(b))) {
    const wrap = document.createElement('div');
    wrap.className = 'reward-scale-field';
    const label = document.createElement('label');
    label.textContent = term;
    label.htmlFor = `train-reward-${term}`;
    // Same didactic hover/focus tooltip used for the merged Result list
    // (REWARD_TERM_GLOSSARY, renderMetricList()) — falls back to
    // the backend's REWARD_SCALE_NOTES for weight-only terms the glossary
    // doesn't cover (e.g. crouch_depth), so every field gets an
    // explanation rather than just the ones with a backend note.
    const tip = REWARD_TERM_GLOSSARY[term] || notes[term];
    if (tip) {
      label.classList.add('info-term-name');
      label.tabIndex = 0;
      label.setAttribute('data-tip', tip);
    }
    const input = document.createElement('input');
    input.type = 'number';
    input.step = 'any';
    input.id = `train-reward-${term}`;
    input.dataset.term = term;
    input.placeholder = String(defaultValue);
    if (prevValues[term] !== undefined) input.value = prevValues[term];
    input.addEventListener('input', updateCommandPreview);
    input.addEventListener('change', updateCommandPreview);
    wrap.appendChild(label);
    wrap.appendChild(input);
    trainRewardScales.appendChild(wrap);
  }
}

function rewardScaleOverrides() {
  const overrides = {};
  trainRewardScales.querySelectorAll('input').forEach((el) => {
    const raw = el.value.trim();
    if (raw !== '') overrides[el.dataset.term] = parseFloat(raw);
  });
  return Object.keys(overrides).length ? overrides : null;
}

// ---- auto-naming a new policy after its clone-from base ----
// Default is "<base>_<n>", n incrementing past whatever's already taken —
// e.g. cloning from "stable_step_two" suggests "stable_step_two_2", cloning
// from "stable_step_3" suggests "stable_step_4" (a trailing number gets
// incremented in place instead of appended again). Actually WRITTEN into
// the field (not just shown as a placeholder) as long as the user hasn't
// touched it yet — see nameFieldTouched below — specifically so reusing an
// existing policy's name by accident (silently overwriting its checkpoint —
// see finalize_policy()'s plain shutil.copyfile) takes a deliberate edit,
// not just forgetting to type a name. Typing anything yourself always wins
// from then on (composeTrainingParams() only falls back to the suggestion
// if the field is left blank).
const DEFAULT_NAME_PLACEHOLDER = 'e.g. cautious_v2';

// Mirrors envsFieldTouched's pattern: once the user edits the Name field by
// hand, auto-naming stops overwriting it — reset whenever the panel opens
// fresh (see btnNewPolicy's click handler).
let nameFieldTouched = false;
trainName.addEventListener('input', () => { nameFieldTouched = true; });

function suggestedPolicyName() {
  const base = trainBase.value;
  const known = new Set([
    ...(trainingCatalog?.base_policies || []).map((p) => p.name),
    ...(latestStatus?.policies || []),
  ]);
  if (!base) {
    // Nothing to fine-tune from, but still avoid handing back a name that's
    // already taken — increment DEFAULT_NAME_PLACEHOLDER's own stem rather
    // than leaving a from-scratch run to collide with an existing policy.
    if (!known.has('new_policy')) return null; // keep the friendlier placeholder text when there's no collision risk
    let n = 2;
    while (known.has(`new_policy_${n}`)) n += 1;
    return `new_policy_${n}`;
  }
  const m = base.match(/^(.*?)(\d+)$/);
  const prefix = m ? m[1] : `${base}_`;
  let n = m ? parseInt(m[2], 10) + 1 : 2;
  let candidate = `${prefix}${n}`;
  while (known.has(candidate)) { n += 1; candidate = `${prefix}${n}`; }
  return candidate;
}

function refreshNamePlaceholder() {
  const suggestion = suggestedPolicyName();
  trainName.placeholder = suggestion || DEFAULT_NAME_PLACEHOLDER;
  if (!nameFieldTouched && suggestion) trainName.value = suggestion;
  updateCommandPreview(); // the preview's --name should track the same fallback
}

// ---- remembering the last-used Create Policy config across sessions ----
// "recordar la config anterior" — every field except the (now auto-named)
// policy name itself gets snapshotted to localStorage on a successful
// submit and restored the next time the panel opens, so repeating a
// curriculum step (same task/base/entropy_coef/reward weights, just a new
// name and maybe a longer budget) doesn't mean retyping the whole form.
const TRAIN_FORM_STORAGE_KEY = 'giar.trainFormConfig.v1';

function snapshotTrainFormConfig() {
  const rewardScales = {};
  trainRewardScales.querySelectorAll('input').forEach((el) => {
    if (el.value.trim() !== '') rewardScales[el.dataset.term] = el.value;
  });
  return {
    task: trainTask.value, base: trainBase.value, backend: trainBackend,
    numEnvs: trainEnvs.value, iters: trainIters.value, minutes: trainMinutes.value,
    vxLo: trainVxLo.value, vxHi: trainVxHi.value,
    vyLo: trainVyLo.value, vyHi: trainVyHi.value,
    yawLo: trainYawLo.value, yawHi: trainYawHi.value,
    targets: Object.fromEntries(TARGET_VAR_KEYS.map((key) => [key, {
      abs: targetVarEls[key].abs.value, pct: targetVarEls[key].pct.value,
    }])),
    push: trainPush.value, pushVel: trainPushVel.value, pushInterval: trainPushInterval.value, pushDir: trainPushDir.value,
    entropyCoef: trainEntropyCoef.value,
    rewardScales,
    motionFile: trainMotion.value,
  };
}

function saveTrainFormConfig(overrides = {}) {
  try { localStorage.setItem(TRAIN_FORM_STORAGE_KEY, JSON.stringify({ ...snapshotTrainFormConfig(), ...overrides })); } catch { /* best-effort */ }
}

function loadTrainFormConfig() {
  try {
    const raw = localStorage.getItem(TRAIN_FORM_STORAGE_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch { return null; }
}

// Applies a saved config on top of whatever refreshTrainingCatalog() just
// populated the selects with — task/base are only restored if that name
// still exists (a deleted policy silently falls back to whatever's
// already selected, same "don't offer something no longer real" rule
// forget_source()/refreshTrainingCatalog() already follow elsewhere).
function restoreTrainFormConfig() {
  const cfg = loadTrainFormConfig();
  if (!cfg) return;

  if (cfg.task && trainingCatalog?.tasks?.includes(cfg.task)) trainTask.value = cfg.task;
  // Only restore a non-default backend if its tab is actually offered right
  // now (see refreshSystemInfo()/offeredBackends()) — otherwise there'd be
  // no visible control to switch back off it.
  const offeredNow = Array.from(trainBackendTabs.querySelectorAll('button[data-backend]'),
                                (b) => b.dataset.backend);
  if (cfg.backend && cfg.backend !== 'local' && !trainBackendRow.hidden
      && offeredNow.includes(cfg.backend)) setTrainBackend(cfg.backend);
  else setTrainBackend('local');
  if (cfg.base && trainingCatalog?.base_policies?.some((p) => p.name === cfg.base)) {
    trainBase.value = cfg.base;
  }
  trainEnvs.value = cfg.numEnvs || '';
  trainIters.value = cfg.iters || '';
  trainMinutes.value = cfg.minutes || '';
  trainVxLo.value = cfg.vxLo || ''; trainVxHi.value = cfg.vxHi || '';
  trainVyLo.value = cfg.vyLo || ''; trainVyHi.value = cfg.vyHi || '';
  trainYawLo.value = cfg.yawLo || ''; trainYawHi.value = cfg.yawHi || '';
  for (const key of TARGET_VAR_KEYS) {
    targetVarEls[key].abs.value = cfg.targets?.[key]?.abs || '';
    targetVarEls[key].pct.value = cfg.targets?.[key]?.pct || '';
  }
  trainPush.value = cfg.push || '';
  trainPushVel.value = cfg.pushVel || '';
  trainPushInterval.value = cfg.pushInterval || '';
  trainPushDir.value = cfg.pushDir || '';
  trainEntropyCoef.value = cfg.entropyCoef || '';

  renderVariableChrome();
  refreshTargetReferences();
  refreshTaskFieldVisibility().then(() => {
    if (cfg.motionFile && motionClipsCache.some((c) => c.path === cfg.motionFile)) {
      trainMotion.value = cfg.motionFile;
      updateCommandPreview();
    }
  });
  refreshNamePlaceholder();
  refreshCloneFromMismatchWarning();
  updateEnvsHint(); // backend-dependent hint text — see setTrainBackend() above
  updateEstimate();
  // Reward-scale inputs don't exist until this resolves (they're rebuilt
  // from the restored task/base) — write the saved overrides in once they
  // do, rather than racing renderRewardScaleFields()'s own DOM rebuild.
  refreshRewardScaleFields().then(() => {
    if (cfg.rewardScales) {
      for (const [term, val] of Object.entries(cfg.rewardScales)) {
        const el = trainRewardScales.querySelector(`input[data-term="${term}"]`);
        if (el) el.value = val;
      }
    }
    updateCommandPreview();
  });
}

// Rescans ./policies/ for anything trained by a separate process (the
// rugiar CLI, most commonly) since this server started — see
// ControlService.refresh_local_policies()'s docstring for why this can't
// just happen automatically every tick. The Policies list itself repaints
// from the next status push (supervisor.policies already has the new
// name(s) once the call resolves); the Clone-from dropdown is a separate
// fetch, same as after delete_policy, so it needs its own refresh too.
const refreshPoliciesBtn = $('#refresh-policies-btn');
refreshPoliciesBtn.addEventListener('click', () => {
  refreshPoliciesBtn.disabled = true;
  call('refresh_local_policies').then((added) => {
    refreshPoliciesBtn.disabled = false;
    refreshTrainingCatalog();
    if (added.length) {
      footer.textContent = `found ${added.length} new polic${added.length === 1 ? 'y' : 'ies'}: ${added.join(', ')}`;
    } else {
      footer.textContent = 'no new policies found';
    }
    setTimeout(() => { footer.textContent = 'connected'; }, 3000);
  }).catch((err) => {
    refreshPoliciesBtn.disabled = false;
    window.alert(`Refresh failed: ${err.message}`);
  });
});

function refreshTrainingCatalog() {
  call('training_catalog').then((catalog) => {
    trainingCatalog = catalog;
    const prevTask = trainTask.value, prevBase = trainBase.value;
    trainTask.innerHTML = '';
    for (const t of catalog.tasks) {
      const opt = document.createElement('option');
      opt.value = t; opt.textContent = t;
      const note = catalog.task_notes?.[t];
      if (note) opt.title = note;
      trainTask.appendChild(opt);
    }
    if (catalog.tasks.includes(prevTask)) trainTask.value = prevTask;

    trainBase.innerHTML = '<option value="">— from scratch —</option>';
    for (const p of catalog.base_policies) {
      const opt = document.createElement('option');
      opt.value = p.name;
      // Fine-tuning needs train_checkpoint (rsl_rl's raw format), not
      // checkpoint (the exported/deployable one) — see
      // TrainingManager._train_checkpoint_from_export()'s docstring for
      // why those are different files. A policy can have one without the
      // other, so these are two distinct reasons "Clone from" is disabled.
      const label = p.category ? `${p.name} [${p.category}]` : p.name;
      opt.textContent = !p.checkpoint ? `${label} (no checkpoint on this machine)`
        : !p.train_checkpoint ? `${label} (no training checkpoint to fine-tune from)`
        : label;
      opt.disabled = !p.train_checkpoint;
      trainBase.appendChild(opt);
    }
    if (catalog.base_policies.some((p) => p.name === prevBase)) trainBase.value = prevBase;

    renderVariableChrome();
    refreshTargetReferences();
    refreshRewardScaleFields();
    refreshTaskFieldVisibility();
    refreshNamePlaceholder();
    refreshCloneFromMismatchWarning();
    updateCommandPreview();

    refreshFuseSources();
    refreshFuseMethods();
    refreshFuseTaskDisambiguation();
    updateFuseCmdPreview();

    refreshDistillTeachers();
    refreshDistillMethods();
    updateDistillCmdPreview();
  }).catch((e) => {
    // Not fatal — the panel just can't populate its selects yet (e.g. the
    // server doesn't have a TrainingManager configured at all). Silent:
    // this is checked again on every reconnect.
    console.warn('training_catalog unavailable:', e.message);
  });
}

function rangePair(loEl, hiEl) {
  const lo = loEl.value.trim(), hi = hiEl.value.trim();
  if (lo === '' && hi === '') return null;
  if (lo === '' || hi === '') return undefined; // incomplete — caller treats as a validation error
  return [parseFloat(lo), parseFloat(hi)];
}

function composeTrainingParams() {
  // Blank Name field = auto-name from the clone-from base (see
  // suggestedPolicyName()); typing an explicit name always overrides it.
  // Only from-scratch runs with nothing typed fall through to '' — nothing
  // to base a suggestion on there, so that's still a validation error.
  const name = trainName.value.trim() || suggestedPolicyName() || '';
  const task = trainTask.value;
  const iterations = parseInt(trainIters.value, 10);
  const minutes = parseFloat(trainMinutes.value);
  const numEnvs = parseInt(trainEnvs.value, 10);
  const base = trainBase.value || null;
  const cmdVx = rangePair(trainVxLo, trainVxHi);
  const cmdVy = rangePair(trainVyLo, trainVyHi);
  const cmdYaw = rangePair(trainYawLo, trainYawHi);
  const targets = resolveAllTargets();
  const push = trainPush.value || null; // '' -> null -> "leave task default"
  const pushVelRaw = trainPushVel.value.trim();
  const pushVel = pushVelRaw === '' ? null : parseFloat(pushVelRaw);
  const pushIntervalRaw = trainPushInterval.value.trim();
  const pushInterval = pushIntervalRaw === '' ? null : parseFloat(pushIntervalRaw);
  const pushDir = trainPushDir.value || null;
  const entropyCoefRaw = trainEntropyCoef.value.trim();
  const entropyCoef = entropyCoefRaw === '' ? null : parseFloat(entropyCoefRaw);
  const rewardScales = rewardScaleOverrides();
  const motionFile = trainMotion.value || null;
  return {
    name, task, iterations: Number.isFinite(iterations) ? iterations : null,
    minutes: Number.isFinite(minutes) ? minutes : null, numEnvs, base, cmdVx, cmdVy, cmdYaw,
    targets, push, pushVel, pushInterval, pushDir, entropyCoef, rewardScales, motionFile,
    backend: trainBackend,
  };
}

function updateCommandPreview() {
  // rugiar (legged_gym/cli/rugiar.py) is a thin argv wrapper around this
  // same TrainingManager.start() — showing ITS invocation instead of the
  // raw `python legged_gym/scripts/web_train.py ...` subprocess line means
  // what's previewed here is something a user can actually paste into a
  // terminal and run themselves, not an internal implementation detail.
  const p = composeTrainingParams();
  const parts = [
    'rugiar train',
    `--task ${p.task || '<task>'}`,
    `--name ${p.name || '<policy name>'}`,
    `--num_envs ${Number.isFinite(p.numEnvs) ? p.numEnvs : '<num_envs>'}`,
  ];
  if (p.iterations !== null) parts.push(`--max_iterations ${p.iterations}`);
  if (p.minutes !== null) parts.push(`--max_minutes ${p.minutes}`);
  if (p.iterations === null && p.minutes === null) parts.push('--max_iterations <or> --max_minutes <required>');
  if (p.base) parts.push(`--from_policy ${p.base}`);
  if (p.backend === 'kaggle') parts.push('--backend kaggle');
  if (currentTaskNeedsMotion) parts.push(`--motion_file ${p.motionFile || '<pick a clip>'}`);
  if (p.cmdVx) parts.push(`--cmd_vx_range ${p.cmdVx[0]} ${p.cmdVx[1]}`);
  if (p.cmdVy) parts.push(`--cmd_vy_range ${p.cmdVy[0]} ${p.cmdVy[1]}`);
  if (p.cmdYaw) parts.push(`--cmd_yaw_range ${p.cmdYaw[0]} ${p.cmdYaw[1]}`);
  for (const key of TARGET_VAR_KEYS) {
    const flag = trainingCatalog?.variables?.[key]?.flag || `${key}_target`;
    const value = p.targets[key];
    if (Number.isNaN(value)) parts.push(`--${flag} <ambiguous — both Absolute and % change are set>`);
    else if (value === undefined) parts.push(`--${flag} <no reference yet — pick a task or clone-from base>`);
    else if (value !== null) parts.push(`--${flag} ${value.toFixed(3)}`);
  }
  if (p.push) parts.push(`--push_robots ${p.push}`);
  if (p.pushVel !== null) parts.push(`--max_push_vel_xy ${p.pushVel}`);
  if (p.pushInterval !== null) parts.push(`--push_interval_s ${p.pushInterval}`);
  if (p.pushDir) parts.push(`--push_dir ${p.pushDir}`);
  if (p.entropyCoef !== null) parts.push(`--entropy_coef ${p.entropyCoef}`);
  if (p.rewardScales) {
    for (const [term, value] of Object.entries(p.rewardScales).sort(([a], [b]) => a.localeCompare(b))) {
      parts.push(`--reward_scale ${term} ${value}`);
    }
  }
  trainCmdPreview.textContent = parts.join(' ');
}

btnNewPolicy.addEventListener('click', () => {
  const opening = createPolicyForm.hidden;
  createPolicyForm.hidden = !opening;
  btnNewPolicy.textContent = opening ? 'Cancel' : '+ New policy…';
  if (opening) {
    showTrainError('');
    nameFieldTouched = false; // fresh open = re-suggest a name, see suggestedPolicyName()
    restoreTrainFormConfig(); // last-used config, if any — see its own docstring
    refreshNamePlaceholder();
    updateCommandPreview();
    updateEstimate();
    trainName.focus();
    trainName.select(); // pre-filled with a suggested name — select it so typing overwrites cleanly
  }
});

const targetVarInputs = TARGET_VAR_KEYS.flatMap((key) => [targetVarEls[key].abs, targetVarEls[key].pct]);
[trainName, trainBase, trainTask, trainIters, trainMinutes, trainEnvs,
 trainVxLo, trainVxHi, trainVyLo, trainVyHi, trainYawLo, trainYawHi,
 ...targetVarInputs, trainPush, trainPushVel, trainPushInterval, trainPushDir,
 trainEntropyCoef, trainMotion].forEach((el) => {
  el.addEventListener('input', updateCommandPreview);
  el.addEventListener('change', updateCommandPreview);
});
[trainBase, trainTask].forEach((el) => {
  el.addEventListener('change', () => {
    refreshTargetReferences();
    refreshRewardScaleFields();
    refreshNamePlaceholder(); // the auto-name suggestion tracks "Clone from"
    refreshCloneFromMismatchWarning();
  });
});
trainTask.addEventListener('change', refreshTaskFieldVisibility);
// A task change can move the estimate into a different backend/simulator
// history bucket (local-genesis vs local-mjlab) even with backend/envs/
// iterations unchanged — see estimate_training_time's `task` param.
trainTask.addEventListener('change', updateEstimate);
[trainIters, trainMinutes, trainEnvs].forEach((el) => {
  el.addEventListener('input', updateEstimate);
  el.addEventListener('change', updateEstimate);
});

createPolicyForm.addEventListener('submit', (e) => {
  e.preventDefault();
  const p = composeTrainingParams();
  if (!p.name) return showTrainError('Policy name is required.');
  // finalize_policy() writes into policies/<name>/ with a plain
  // shutil.copyfile — reusing an existing policy's name silently overwrites
  // its checkpoint.pt/train_checkpoint.pt/meta.json the moment this job
  // finishes, with no undo. Block it outright rather than warn-and-allow —
  // this exact mistake already cost a real run once.
  if ((latestStatus?.policies || []).includes(p.name)) {
    return showTrainError(
      `'${p.name}' already exists — training with this name would overwrite its checkpoint when this run finishes. Pick a different name (e.g. '${p.name}_2').`);
  }
  if (!p.task) return showTrainError('Pick a task.');
  if (p.iterations === null && p.minutes === null) return showTrainError('Set a time budget — iterations, minutes, or both.');
  if (p.iterations !== null && p.iterations <= 0) return showTrainError('Iterations must be positive.');
  if (p.minutes !== null && p.minutes <= 0) return showTrainError('Minutes must be positive.');
  if (!Number.isFinite(p.numEnvs) || p.numEnvs <= 0) return showTrainError('Parallel environments must be positive.');
  if (p.cmdVx === undefined || p.cmdVy === undefined || p.cmdYaw === undefined) {
    return showTrainError('Fill in both ends of a command range, or leave the whole pair blank.');
  }
  for (const key of TARGET_VAR_KEYS) {
    const label = trainingCatalog?.variables?.[key]?.label || key;
    if (Number.isNaN(p.targets[key])) {
      return showTrainError(`Set either Absolute or % change for ${label}, not both.`);
    }
    if (p.targets[key] === undefined) {
      return showTrainError(`No reference for ${label} yet — pick a task or a clone-from base.`);
    }
  }
  if (currentTaskNeedsMotion && !p.motionFile) {
    return showTrainError('Pick a motion clip — this task has no default reference motion to train against.');
  }

  showTrainError('');
  btnStartTraining.disabled = true;
  call('start_training', {
    policy_name: p.name, task: p.task, num_envs: p.numEnvs,
    max_iterations: p.iterations, max_minutes: p.minutes,
    base_policy: p.base, cmd_vx: p.cmdVx, cmd_vy: p.cmdVy, cmd_yaw: p.cmdYaw,
    base_height_target: p.targets.base_height,
    lin_vel_z_target: p.targets.lin_vel_z,
    ang_vel_xy_target: p.targets.ang_vel_xy,
    orientation_tilt_target: p.targets.orientation_tilt,
    motion_file: p.motionFile,
    push_robots: p.push === null ? null : p.push === 'on',
    max_push_vel_xy: p.pushVel, push_interval_s: p.pushInterval, push_dir: p.pushDir,
    entropy_coef: p.entropyCoef, reward_scale_overrides: p.rewardScales,
    backend: p.backend,
  }).then(() => {
    // A local training run shares this same host's CPU with the running
    // sim (system_info's own "local training runs CPU" note) — starting
    // one can make viser stutter or stall for a bit while both compete for
    // it (Kaggle jobs run on a remote GPU and don't touch this machine at
    // all, so they don't get this warning). p.name is already guaranteed
    // to be a policy that doesn't exist yet — the duplicate-name check
    // above returns early otherwise. No reconnect event to hang this on
    // (unlike a family switch, this process never restarts), so it just
    // auto-hides after a bit; "Got it" dismisses it sooner.
    if (p.backend !== 'kaggle') {
      showLoadingOverlay(
        `Training "${p.name}" from scratch — the simulator may stutter for a few seconds while training spins up and competes for CPU.`);
      transitionAutoHideTimer = setTimeout(hideTransitionOverlay, 8000);
    }
    // snapshot BEFORE reset() clears every field below. base: p.name (not
    // trainBase.value, the run's OWN clone-from source) so the next "New
    // policy" panel defaults to cloning from what THIS run just produced —
    // curriculum-style training chains forward step-to-step without having
    // to reselect the base you just finished each time.
    saveTrainFormConfig({ base: p.name });
    createPolicyForm.reset();
    createPolicyForm.hidden = true;
    btnNewPolicy.textContent = '+ New policy…';
    setTrainBackend('local');
  }).catch((e) => {
    showTrainError(e.message);
  }).finally(() => {
    btnStartTraining.disabled = false;
  });
});

// job.max_iterations/max_minutes are the SAME budget the "Estimated time: …"
// line under the form already quoted before this run started (see
// updateEstimate()) — this just re-derives "how much is left" from the
// live iterations_done/elapsed_s the job reports, so the card can show
// progress without asking the server for a fresh estimate every tick.
function jobProgress(job) {
  const budgetS = job.max_minutes ? job.max_minutes * 60 : null;
  const hasIterBudget = job.max_iterations && job.iterations_done != null;
  let pct = null;
  if (hasIterBudget) {
    pct = job.iterations_done / job.max_iterations;
  } else if (budgetS) {
    pct = job.elapsed_s / budgetS;
  }
  if (pct != null) pct = Math.max(0, Math.min(1, pct));

  let etaText = null;
  if (hasIterBudget && job.iterations_done > 0) {
    // per-iteration rate observed so far this run — steadier than a
    // client-side average across past runs (what updateEstimate() uses
    // pre-start) since it reflects THIS machine's current load.
    const ratePerIter = job.elapsed_s / job.iterations_done;
    let remainingS = ratePerIter * (job.max_iterations - job.iterations_done);
    if (budgetS) remainingS = Math.min(remainingS, Math.max(0, budgetS - job.elapsed_s));
    etaText = remainingS <= 0 ? 'finishing up…' : `~${formatDuration(remainingS)} left`;
  } else if (budgetS) {
    const remainingS = Math.max(0, budgetS - job.elapsed_s);
    etaText = remainingS <= 0 ? 'finishing up…' : `~${formatDuration(remainingS)} left (time-boxed)`;
  } else if (hasIterBudget) {
    etaText = 'estimating…'; // iterations_done is 0 — no rate yet
  }
  // Kaggle jobs have no live iterations_done at all while running (see
  // backends/kaggle.py's module docstring), so with no minutes budget
  // either there's nothing to base a % or ETA on — indeterminate bar.
  return { pct, etaText };
}

function requestedBudgetText(job) {
  const parts = [];
  if (job.max_iterations) parts.push(`${job.max_iterations} iterations`);
  if (job.max_minutes) parts.push(`${job.max_minutes} min cap`);
  return parts.length ? parts.join(' / ') : '–';
}

function copyToClipboard(text, btn) {
  navigator.clipboard.writeText(text).then(() => {
    const original = btn.textContent;
    btn.textContent = 'Copied ✓';
    btn.classList.add('copied');
    setTimeout(() => { btn.textContent = original; btn.classList.remove('copied'); }, 1400);
  }).catch(() => { btn.textContent = 'Copy failed'; });
}

// ---- watching a policy while it is being made (José, 2026-12-11) ----
// A training launched outside the web (portions.py) leaves live cuts of itself in the web:
// policies `<run>_it<N>`, the newest named in its card (job.snapshot, by live_snapshot.py).
// "Watch live" puts the newest cut on the robot and keeps following each new one, always
// through request_switch (the SafetyGovernor decides). It stops when you press it again (back
// to the policy you had) or when you pick any other policy yourself. The Monitor switch turns
// the cuts off in the trainer (set_run_monitor): the training goes on, nothing is cut.
let watchRun = null; // {id, last, confirmed, back}

function followWatchedRun(jobs) {
  if (!watchRun || !latestStatus) return;
  const job = jobs.find((j) => j.id === watchRun.id);
  if (!job || job.status !== 'running') { watchRun = null; return; }
  const { active, pending } = latestStatus;
  if (watchRun.last && active === watchRun.last) watchRun.confirmed = true;
  if (watchRun.confirmed && active !== watchRun.last && pending !== watchRun.last) {
    watchRun = null; // another policy was chosen: stop following
    return;
  }
  const cut = job.snapshot;
  if (cut && cut !== watchRun.last && (latestStatus.policies || []).includes(cut)) {
    send('request_switch', { name: cut });
    watchRun.last = cut;
    watchRun.confirmed = false;
  }
}

function liveCutsRow(job) {
  const box = document.createElement('div');
  box.className = 'job-live-row';
  if (job.backend && job.backend !== 'local') {
    box.textContent = `👁 no live cuts while it runs on ${job.backend}`;
    return box;
  }
  const watching = watchRun && watchRun.id === job.id;
  const watchBtn = document.createElement('button');
  watchBtn.type = 'button';
  watchBtn.className = 'job-copy-btn' + (watching ? ' on' : '');
  watchBtn.textContent = watching ? '👁 Watching live' : '👁 Watch live';
  watchBtn.disabled = !job.snapshot && !watching;
  watchBtn.title = 'Run the newest cut of this training on the robot and follow each new cut. '
    + 'Press again to go back to the policy you had.';
  watchBtn.onclick = () => {
    if (watchRun && watchRun.id === job.id) {
      const back = watchRun.back;
      watchRun = null;
      if (back && latestStatus && back !== latestStatus.active) send('request_switch', { name: back });
    } else {
      watchRun = { id: job.id, last: null, confirmed: false, back: latestStatus && latestStatus.active };
      followWatchedRun(latestStatus.training_jobs || []);
    }
  };
  box.appendChild(watchBtn);

  const monBtn = document.createElement('button');
  monBtn.type = 'button';
  monBtn.className = 'job-copy-btn' + (job.monitor ? ' on' : '');
  monBtn.textContent = job.monitor ? '⏺ Monitor on' : '⏸ Monitor off';
  monBtn.title = job.monitor
    ? 'Stop cutting this training (it keeps training, untouched)'
    : 'Cut it again: the next cut is the newest checkpoint';
  monBtn.onclick = () => send('set_run_monitor', { run_id: job.id, on: !job.monitor });
  box.appendChild(monBtn);

  const info = document.createElement('span');
  info.className = 'job-live-info';
  if (!job.monitor) {
    info.textContent = 'no cuts: training alone';
  } else if (job.snapshot) {
    const ago = job.snapshot_at ? formatDuration(Date.now() / 1000 - job.snapshot_at) : '?';
    info.textContent = `newest cut: iteration ${job.snapshot_iter}, ${ago} ago`
      + (job.snapshot_cost_s ? ` (a cut costs ~${job.snapshot_cost_s} s, lowest priority)` : '');
  } else {
    info.textContent = 'waiting for the first cut…';
  }
  box.appendChild(info);
  return box;
}

function renderTrainingJobs(jobs) {
  // Dedupe on everything except elapsed_s's raw per-tick ticking — elapsed_s
  // pushes every status update while a job runs (~10Hz), and rebuilding
  // this DOM that often would reintroduce exactly the perf issue the
  // policy-list dedupe above already exists to avoid (see
  // HANDOFF_control_web.md's post-merge incident note). iterations_done IS
  // included, deliberately — it only changes once per
  // TIME_BUDGET_CHUNK_ITERS chunk (web_train.py's write_progress(), a few
  // times a minute at most, not 10Hz), so re-rendering when it changes is
  // what actually shows live progress instead of a static "training…".
  //
  // A Kaggle job has no iterations_done signal at all while running (see
  // backends/kaggle.py's module docstring — no live progress, just queued/
  // running/complete) — without something else in the key, its card would
  // freeze at whatever elapsed_s happened to be on the FIRST render and
  // never move again, which is exactly what happened here. A coarse 5s
  // elapsed bucket gives it a heartbeat without going back to 10Hz.
  const key = jobs.map((j) => `${j.id}:${j.status}:${j.error || ''}:${j.iterations_done ?? ''}:` +
    `${j.kaggle_kernel_slug || ''}:${j.phase || ''}:${j.note || ''}:` +
    `${j.status === 'running' ? Math.floor(j.elapsed_s / 5) : ''}`).join('|');
  if (key === renderedTrainingJobsKey) return;
  const justFinished = renderedTrainingJobsKey !== null &&
    jobs.some((j) => j.status === 'done' && !renderedTrainingJobsKey.includes(`${j.id}:done`));
  renderedTrainingJobsKey = key;

  // A finished job's whole story (command, paths, metrics) now lives in
  // the resulting policy's own info popup — see openPolicyInfo() /
  // TrainingManager.finalize_policy(). Nothing here ever prunes
  // TrainingManager.jobs, so without this filter every "done" card would
  // just accumulate in this panel forever, duplicating (with less detail)
  // what the Policies list's ⓘ button already shows. 'running' (live
  // progress) and 'failed' (needs attention, not recorded anywhere else)
  // still show here — those aren't policies yet.
  const visibleJobs = jobs.filter((j) => j.status !== 'done');

  trainingJobsEl.innerHTML = '';
  for (const job of visibleJobs) {
    const row = document.createElement('div');
    row.className = `job-row ${job.status}`;

    const head = document.createElement('div');
    head.className = 'job-head';
    const nameGroup = document.createElement('span');
    nameGroup.className = 'job-name-group';
    const name = document.createElement('span');
    name.className = 'job-name';
    name.textContent = job.policy_name;
    nameGroup.appendChild(name);
    if (job.backend === 'kaggle') {
      const badge = document.createElement('span');
      badge.className = 'job-backend-badge';
      if (job.kaggle_kernel_slug) {
        const link = document.createElement('a');
        link.href = `https://www.kaggle.com/code/${job.kaggle_kernel_slug}`;
        link.target = '_blank';
        link.rel = 'noopener noreferrer';
        link.textContent = '☁️ Kaggle';
        badge.appendChild(link);
      } else {
        badge.textContent = '☁️ Kaggle';
      }
      nameGroup.appendChild(badge);
    }
    // Distillation reuses this whole panel (progress bar, ETA, command
    // preview, everything below) unchanged — job.max_iterations is bc_epochs
    // and job.command is the equivalent `rugiar distill ...` invocation (see
    // TrainingManager.start_distillation()), so only the label needs to
    // know the difference.
    // A run started outside the web (a script, a ladder of portions): read-only here, see
    // training.py's LIVE_RUNS_DIR. Its phase (training / exam / install) says what it is doing.
    if (job.external) {
      const badge = document.createElement('span');
      badge.className = 'job-backend-badge';
      badge.title = 'Launched outside the web (script or ladder); shown read-only';
      badge.textContent = job.phase ? `🔁 ${job.phase}` : '🔁 external';
      nameGroup.appendChild(badge);
    }
    if (job.job_type === 'distill') {
      const badge = document.createElement('span');
      badge.className = 'job-backend-badge';
      badge.textContent = `⏳ distilled from ${job.teacher_policy}`;
      nameGroup.appendChild(badge);
    }
    head.appendChild(nameGroup);
    const statusEl = document.createElement('span');
    statusEl.className = 'job-status';
    statusEl.textContent = job.status !== 'running' ? job.status
      : job.job_type === 'distill' ? 'distilling…' : job.external && job.phase ? `${job.phase}…` : 'training…';
    head.appendChild(statusEl);
    row.appendChild(head);
    if (job.note) {
      const note = document.createElement('div');
      note.className = 'job-progress-meta';
      note.textContent = job.note;
      row.appendChild(note);
    }

    if (job.status === 'running') {
      const { pct, etaText } = jobProgress(job);
      const track = document.createElement('div');
      track.className = 'job-progress-track' + (pct == null ? ' indeterminate' : '');
      const fill = document.createElement('div');
      fill.className = 'job-progress-fill';
      if (pct != null) fill.style.width = `${(pct * 100).toFixed(1)}%`;
      track.appendChild(fill);
      row.appendChild(track);

      const meta = document.createElement('div');
      meta.className = 'job-progress-meta';
      // iterations_done is a live snapshot (updated every
      // TIME_BUDGET_CHUNK_ITERS iterations — see web_train.py's
      // write_progress()/TrainingManager._refresh_progress()), null until
      // the first chunk completes.
      const unit = job.job_type === 'distill' ? 'epochs' : 'iterations';
      const doneSpan = document.createElement('span');
      doneSpan.innerHTML = job.iterations_done != null
        ? `<strong>${job.iterations_done}</strong>${job.max_iterations ? `/${job.max_iterations}` : ''} ${unit}`
        : (job.backend === 'kaggle' ? 'no live iteration count (Kaggle)' : 'starting…');
      meta.appendChild(doneSpan);
      const elapsedSpan = document.createElement('span');
      elapsedSpan.textContent = `${formatDuration(job.elapsed_s)} elapsed`;
      meta.appendChild(elapsedSpan);
      const budgetSpan = document.createElement('span');
      budgetSpan.textContent = `requested: ${requestedBudgetText(job)}`;
      meta.appendChild(budgetSpan);
      if (etaText) {
        const etaSpan = document.createElement('span');
        etaSpan.innerHTML = `<strong>${etaText}</strong>`;
        meta.appendChild(etaSpan);
      }
      row.appendChild(meta);
    } else {
      const statusMeta = document.createElement('div');
      statusMeta.className = 'job-progress-meta';
      statusMeta.textContent = `after ${formatDuration(job.elapsed_s)}`;
      row.appendChild(statusMeta);
    }

    // Exactly the command this job is running (or ran) — see TrainingJob.
    // command's own docstring: "exactly what the UI previewed, minus the
    // interpreter path" — so copy/paste here reproduces this run locally.
    const cmdRow = document.createElement('div');
    cmdRow.className = 'job-cmd-row';
    const cmd = document.createElement('code');
    cmd.className = 'job-cmd';
    cmd.textContent = job.command;
    cmdRow.appendChild(cmd);
    const copyBtn = document.createElement('button');
    copyBtn.type = 'button';
    copyBtn.className = 'job-copy-btn';
    copyBtn.textContent = 'Copy';
    copyBtn.title = 'Copy the exact command';
    copyBtn.onclick = () => copyToClipboard(job.command, copyBtn);
    cmdRow.appendChild(copyBtn);
    row.appendChild(cmdRow);

    if (job.external) row.appendChild(liveCutsRow(job));
    if (watchRun && watchRun.id === job.id) row.classList.add('watching');

    if (job.error) {
      const err = document.createElement('div');
      err.className = 'job-error';
      err.textContent = job.error;
      row.appendChild(err);
    }
    trainingJobsEl.appendChild(row);
  }

  // A job finishing means a new policy just got hot-loaded (see
  // swap_experiment.py's drain_finished_training()) — refresh the catalog
  // so it's immediately choosable as a fine-tuning base too.
  if (justFinished) refreshTrainingCatalog();
}

// ---- policy info popup ----
// Backed by ControlService.policy_info() (legged_gym/control/service.py),
// which reads policies/<name>/meta.json — written once, at the end of
// TrainingManager.finalize_policy(), from the job that produced the policy
// PLUS a parse of that job's own .log file (see
// legged_gym/control/training.py's parse_training_log()). Nothing here
// talks to the log file directly; everything shown is already baked into
// meta.json by the time this popup can open. A policy with no meta.json at
// all (an externally-sourced checkpoint, e.g. `stable`) gets the "no
// training info" empty state instead of an error — see policy_info()'s own
// docstring for why that's a None, not a raised error.

const policyInfoDock = $('#policy-info-dock');
const policyInfoTitle = $('#policy-info-title');
const policyInfoBody = $('#policy-info-body');
const policyInfoClose = $('#policy-info-close');
const policyInfoPrev = $('#policy-info-prev');
const policyInfoNext = $('#policy-info-next');

let policyInfoCurrentName = null; // whichever policy the popup is showing right now —
                                   // drives the up/down (prev/next) nav buttons below

// The up/down buttons walk the SAME order as the Policies list (drag order,
// top to bottom) — reading it straight off the live DOM (like
// onPolicyReorder() already does) rather than keeping a second copy of the
// order in sync, so it can never drift from what the user actually sees.
function policyOrderNames() {
  return [...policyList.querySelectorAll('.policy-row')].map((r) => r.dataset.policy);
}

function openPolicyInfo(name) {
  policyInfoCurrentName = name;
  policyInfoTitle.value = name;
  policyInfoBody.innerHTML = 'Loading…';
  policyInfoDock.hidden = false;
  policyInfoOpen = true;
  setKeysArmed();

  const order = policyOrderNames();
  const idx = order.indexOf(name);
  policyInfoPrev.disabled = idx <= 0;
  policyInfoNext.disabled = idx === -1 || idx >= order.length - 1;

  Promise.all([
    call('policy_info', { name }),
    // Failure here (older server, policy vanished mid-fetch) shouldn't take
    // down the rest of the dock — fall back to the "not available" state
    // renderWeightFingerprint() already knows how to draw for a null fp.
    call('get_policy_weight_fingerprint', { name }).catch(() => null),
  ]).then(([info, fp]) => {
    policyInfoBody.innerHTML = '';
    // Weight fingerprint renders first — see #policy-info-weights in
    // index.html — so it's the first thing you see even before the
    // Result chart, per the "eyeball it while flipping through policies"
    // use case this panel is for.
    policyInfoBody.appendChild(renderWeightFingerprint(fp));
    policyInfoBody.appendChild(info ? renderPolicyInfo(info) : renderPolicyInfoEmpty());
  }).catch((e) => {
    policyInfoBody.innerHTML = '';
    const p = document.createElement('p');
    p.className = 'info-empty';
    p.textContent = `Couldn't load info: ${e.message}`;
    policyInfoBody.appendChild(p);
  });
}

// Diverging color, ink-black at zero, same encoding used in docs/index.html's
// static examples: negative -> teal (--accent2, #1b7a72), positive -> orange
// (--accent, #d9531a). `a` is a magnitude already normalized to [-1, 1] (the
// caller divides by this layer's own max |weight| — different layers have
// wildly different scales, so a fixed global bound would flatten most of
// them to near-black).
function weightColor(a) {
  a = Math.max(-1, Math.min(1, a));
  if (a >= 0) {
    return `rgb(${Math.round(a * 217)},${Math.round(a * 83)},${Math.round(a * 26)})`;
  }
  const m = -a;
  return `rgb(${Math.round(m * 27)},${Math.round(m * 122)},${Math.round(m * 114)})`;
}

// Real weights from the loaded checkpoint, one colored strip per 2D weight
// matrix (see weight_fingerprint() in legged_gym/control/policy.py for what
// counts as a row and why some checkpoint formats have none at all).
function renderWeightFingerprint(fp) {
  const section = infoSection('Weight fingerprint');
  section.id = 'policy-info-weights';
  const cap = document.createElement('div');
  cap.className = 'info-chart-caption';
  cap.style.textAlign = 'left';
  cap.textContent = 'Real weights · diverging color, ink at zero · one strip per weight matrix, own scale per row';
  section.appendChild(cap);

  if (!fp || !fp.supported || !fp.layers || !fp.layers.length) {
    const p = document.createElement('p');
    p.className = 'info-empty';
    p.textContent = (fp && fp.reason) || 'No inspectable weights for this policy.';
    section.appendChild(p);
    return section;
  }

  const width = 560, stripH = 16, labelH = 12, rowGap = 20;
  const rowH = labelH + stripH + rowGap;
  const totalH = fp.layers.length * rowH - rowGap;

  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', `0 0 ${width} ${totalH}`);
  svg.classList.add('wf-svg');
  svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', 'Weight fingerprint: one colored strip per weight matrix');

  fp.layers.forEach((layer, i) => {
    const y = i * rowH;
    const label = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    label.setAttribute('x', '0');
    label.setAttribute('y', String(y + labelH - 2));
    label.setAttribute('class', 'wf-label');
    label.textContent = layer.name;
    svg.appendChild(label);

    const note = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    note.setAttribute('x', String(width));
    note.setAttribute('y', String(y + labelH - 2));
    note.setAttribute('text-anchor', 'end');
    note.setAttribute('class', 'wf-note');
    note.textContent = layer.shape.join(' × ');
    svg.appendChild(note);

    const vals = layer.values;
    const maxAbs = Math.max(1e-6, ...vals.map((v) => Math.abs(v)));
    const pw = width / vals.length;
    const stripY = y + labelH;
    vals.forEach((v, j) => {
      const rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
      rect.setAttribute('x', (j * pw).toFixed(2));
      rect.setAttribute('y', String(stripY));
      rect.setAttribute('width', (pw + 0.6).toFixed(2));
      rect.setAttribute('height', String(stripH));
      rect.setAttribute('fill', weightColor(v / maxAbs));
      svg.appendChild(rect);
    });
  });

  section.appendChild(svg);
  return section;
}

function stepPolicyInfo(delta) {
  const order = policyOrderNames();
  const idx = order.indexOf(policyInfoCurrentName);
  if (idx === -1) return;
  const nextIdx = idx + delta;
  if (nextIdx < 0 || nextIdx >= order.length) return;
  const name = order[nextIdx];
  // Stepping through policies here is meant for side-by-side comparison —
  // what you're reading in the dock and what's actually running in the
  // simulator should always be the same one, so ↑/↓ also switches the
  // active policy (same request the row's own button sends), not just the
  // info shown. Opening a SPECIFIC policy's info via its ⓘ button (see
  // policyButtonRow()) deliberately does NOT do this — inspecting a policy
  // you're not currently running shouldn't switch you onto it.
  send('request_switch', { name });
  openPolicyInfo(name);
}

function closePolicyInfo() {
  policyInfoDock.hidden = true;
  policyInfoOpen = false;
  policyInfoCurrentName = null;
  setKeysArmed();
}

policyInfoClose.addEventListener('click', closePolicyInfo);
policyInfoPrev.addEventListener('click', () => stepPolicyInfo(-1));
policyInfoNext.addEventListener('click', () => stepPolicyInfo(1));

// ---- inline rename — the title is now an editable field. Renaming a
// policy touches more than one file on disk (see TrainingManager.
// rename_policy()'s docstring), so this always goes through the backend
// call rather than just relabeling something client-side. ----
function commitPolicyRename() {
  const oldName = policyInfoCurrentName;
  const newName = policyInfoTitle.value.trim();
  if (!oldName || !newName || newName === oldName) {
    policyInfoTitle.value = oldName || '';
    return;
  }
  policyInfoTitle.disabled = true;
  call('rename_policy', { old_name: oldName, new_name: newName }).then(() => {
    policyInfoCurrentName = newName;
    policyInfoTitle.disabled = false;
    policyInfoTitle.value = newName;
    renamePolicyOrder(oldName, newName);
    // The Policies list picks up the new name from the next status push;
    // the Clone-from catalog is a separate fetch, same reason
    // delete_policy's onclick above refreshes it explicitly.
    refreshTrainingCatalog();
  }).catch((err) => {
    policyInfoTitle.disabled = false;
    policyInfoTitle.value = oldName;
    window.alert(`Couldn't rename "${oldName}": ${err.message}`);
  });
}
policyInfoTitle.addEventListener('blur', commitPolicyRename);
policyInfoTitle.addEventListener('keydown', (e) => {
  if (e.key === 'Enter') { e.preventDefault(); policyInfoTitle.blur(); }
  else if (e.key === 'Escape') {
    e.preventDefault();
    policyInfoTitle.value = policyInfoCurrentName || '';
    policyInfoTitle.blur();
  }
});

// No backdrop anymore — it's a permanent docked column now, not an overlay,
// so there's no "outside" click to close it; Escape/✕/prev-next buttons are
// the only ways out. Moving between policies is button/click-only (see
// policyInfoPrev/Next above) — arrow keys are NOT bound to this dock, so
// they always mean robot-control, dock open or not (see setKeysArmed()).
document.addEventListener('keydown', (e) => {
  if (!policyInfoOpen) return;
  if (e.target === policyInfoTitle) return; // renaming — the input's own handler owns Enter/Escape
  if (e.key === 'Escape') { closePolicyInfo(); return; }
}, true);

function renderPolicyInfoEmpty() {
  const p = document.createElement('p');
  p.className = 'info-empty';
  p.textContent = 'No training info recorded for this policy — it was registered from a checkpoint '
    + "trained outside this UI (e.g. an externally-sourced .pt with no local training history), "
    + 'so there is no command/log to show.';
  return p;
}

function fmtDate(epochSeconds) {
  if (epochSeconds == null) return '–';
  return new Date(epochSeconds * 1000).toLocaleString();
}

function fmtDuration(seconds) {
  if (seconds == null) return '–';
  const m = Math.floor(seconds / 60), s = Math.round(seconds % 60);
  return m > 0 ? `${m}m ${s}s` : `${s}s`;
}

function infoSection(titleText) {
  const section = document.createElement('div');
  section.className = 'info-section';
  const h = document.createElement('h3');
  h.textContent = titleText;
  section.appendChild(h);
  return section;
}

// Each pair is [label, value] (skipped entirely when value is null/empty —
// most rows here are genuinely "not applicable" and shouldn't take up
// space) or [label, value, placeholder] to force the row to ALWAYS render,
// showing `placeholder` when empty — for a field like "Cloned from" that
// should always occupy the same line, so the popup's layout doesn't jump
// around every time the up/down nav (see stepPolicyInfo()) lands on a
// policy trained from scratch vs. one that was fine-tuned.
function kvList(pairs) {
  const dl = document.createElement('dl');
  dl.className = 'info-kv';
  for (const [k, v, placeholder] of pairs) {
    const empty = v == null || v === '';
    if (empty && placeholder === undefined) continue;
    const dt = document.createElement('dt'); dt.textContent = k;
    const dd = document.createElement('dd'); dd.textContent = empty ? placeholder : v;
    dl.appendChild(dt); dl.appendChild(dd);
  }
  return dl;
}

// Shared between the stat cards (renderPolicyInfo) and the chart lines
// below, so a card's color always matches its curve. episode_length is
// listed first — it's the metric currently open (see
// HANDOFF_stability_curriculum.md §6, the plateau that isn't diagnosed
// yet), everything else is secondary context for now.
const METRIC_SPECS = [
  { key: 'episode_length', label: 'Episode length', color: 'var(--accent, #c77b2f)' },
  { key: 'reward', label: 'Mean reward', color: 'var(--accent2)' },
  { key: 'noise_std', label: 'Action noise std', color: 'var(--danger, #d9534f)' },
];

// Which chart metrics are checked — lives OUTSIDE renderPolicyInfo so
// stepping between policies with ↑/↓ (each a fresh renderPolicyInfo call)
// keeps whatever the user last chose instead of resetting to the 3
// defaults every time. Seeded with the defaults on first load; a key not
// present in a given policy's own menu just has nothing to render — it
// stays remembered in case a later policy has that same reward term.
const selectedChartKeys = new Set(METRIC_SPECS.map((s) => s.key));

// Cycled for any per-run reward-term series (series points' `rew_*` keys)
// beyond the three METRIC_SPECS defaults — those aren't known ahead of time,
// they're whatever training.py found common to every sampled block of THIS
// run, so they can't have fixed colors the way the three defaults do.
const EXTRA_SERIES_COLORS = ['#7b8fd9', '#d97bc7', '#7bd9a8', '#d9b87b', '#9b7bd9', '#d97b7b', '#7bc7d9', '#b8d97b'];

// A term's color must stay the same no matter which policy's menu it's
// drawn from — different policies have different sets of common reward
// terms (see training.py's common_terms intersection), so picking colors
// by POSITION in each policy's own sorted list reassigns colors every time
// you step to a different policy. Hashing the key name into the palette
// instead makes the mapping depend only on the key itself.
function hashColor(key) {
  let hash = 0;
  for (let i = 0; i < key.length; i++) hash = (hash * 31 + key.charCodeAt(i)) | 0;
  return EXTRA_SERIES_COLORS[Math.abs(hash) % EXTRA_SERIES_COLORS.length];
}

// Turns one series point's keys into the full menu of chartable metrics for
// this run: the three defaults (only if this run actually has them) plus
// every `rew_<term>` key training.py included, alphabetized and given a
// swatch color so the same term gets the same color everywhere — see
// hashColor() above.
function buildMetricMenu(series) {
  if (!series.length) return [];
  const keys = Object.keys(series[0]).filter((k) => k !== 'iteration');
  const core = METRIC_SPECS.filter((s) => keys.includes(s.key));
  const extraKeys = keys.filter((k) => !METRIC_SPECS.some((s) => s.key === k)).sort();
  const extras = extraKeys.map((key) => ({
    key,
    label: key.startsWith('rew_') ? key.slice(4).replace(/_/g, ' ') : key,
    color: hashColor(key),
  }));
  return [...core, ...extras];
}

// Plain inline SVG polylines — no charting dependency, three series on
// independent 0–max scales (their units aren't comparable) sharing one
// x-axis. Didactic over precise: this is "did it trend the right way", not
// a dashboard.
//
// x-axis is normalized to 0–100% of THIS policy's own run (iteration count
// varies a lot between a from-scratch run and a resumed curriculum step —
// see HANDOFF_stability_curriculum.md §5) with gridlines drawn at fixed
// 0/25/50/75/100% pixel positions. The gridlines, not the data, are what
// give the eye a constant reference — without them the same pixel column
// means a different fraction-of-training on every policy, which is what
// made stepping through policies with ↑/↓ feel like the chart "jumped".
// opts (the live chart): xMin/xMax fix the x span instead of the series' own, tick(frac) labels
// the ticks, ghost = an earlier series drawn faint on the same scales, for comparison.
function renderSeriesChart(series, specs, opts = {}) {
  const width = 560, height = 100, pad = 4, tickH = 8;
  const plotH = height - tickH;
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  svg.classList.add('info-chart');

  const iterations = series.map((p) => p.iteration);
  const xMin = opts.xMin ?? Math.min(...iterations), xMax = opts.xMax ?? (Math.max(...iterations) || 1);
  const ghost = opts.ghost || [];
  const progress = (it) => (xMax === xMin ? 0 : (it - xMin) / (xMax - xMin)); // 0..1, this run's own span
  const xScale = (it) => pad + (width - 2 * pad) * progress(it);

  for (const frac of [0, 0.25, 0.5, 0.75, 1]) {
    const x = xScale(xMin + frac * (xMax - xMin));
    const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
    line.setAttribute('x1', x.toFixed(1)); line.setAttribute('x2', x.toFixed(1));
    line.setAttribute('y1', '0'); line.setAttribute('y2', plotH.toFixed(1));
    line.classList.add('info-chart-grid');
    svg.appendChild(line);
    const label = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    label.setAttribute('x', x.toFixed(1)); label.setAttribute('y', height - 1);
    label.setAttribute('text-anchor', frac === 0 ? 'start' : frac === 1 ? 'end' : 'middle');
    label.classList.add('info-chart-tick');
    label.textContent = opts.tick ? opts.tick(frac) : `${Math.round(frac * 100)}%`;
    svg.appendChild(label);
  }

  for (const spec of specs) {
    const values = [...series, ...ghost].map((p) => p[spec.key]).filter((v) => v != null);
    const yMax = Math.max(...values, 1e-6), yMin = Math.min(...values, 0);
    const yScale = (v) => plotH - pad - (plotH - 2 * pad) * ((v - yMin) / ((yMax - yMin) || 1));
    for (const [pts, faint] of [[ghost, true], [series, false]]) {
      const ok = pts.filter((p) => p[spec.key] != null && p.iteration <= xMax);
      if (ok.length < 2) continue;
      const line = document.createElementNS('http://www.w3.org/2000/svg', 'polyline');
      line.setAttribute('points', ok.map((p) => `${xScale(p.iteration).toFixed(1)},${yScale(p[spec.key]).toFixed(1)}`).join(' '));
      line.setAttribute('fill', 'none');
      line.setAttribute('stroke', spec.color);
      line.setAttribute('stroke-width', faint ? '1' : '1.5');
      if (faint) line.setAttribute('stroke-opacity', '0.25');
      svg.appendChild(line);
    }
  }
  return svg;
}

// Plain-language explanations for `legged_robot.py`'s `_reward_<name>` /
// `g1.py`'s `_reward_<name>` functions — this site is didactic first, so a
// reward term should never appear as an unexplained identifier. Sign
// convention noted where it isn't obvious ("penalizes X" = negative scale
// in the task config, "rewards X" = positive). Falls back to the term name
// itself in metricTooltip() if a term isn't listed here yet.
const REWARD_TERM_GLOSSARY = {
  base_height: 'Penalizes the base being above/below a target height off the ground — pulls the robot toward a specific standing/crouching posture. Target set in "Target variable" above.',
  tracking_lin_vel: 'Rewards matching the commanded forward/strafe velocity (the WASD/arrow-key command) — how well it goes where it’s told.',
  tracking_ang_vel: 'Rewards matching the commanded turn rate (yaw) — how well it turns at the commanded speed.',
  orientation: 'Penalizes the body tilting away from a target amount off upright (gravity not pointing straight down in the body frame) — keeps it from leaning or toppling. Target set in "Target variable" above; defaults to upright (0).',
  lin_vel_z: 'Penalizes vertical (bouncing) velocity of the base away from a target — discourages bobbing up and down. Target set in "Target variable" above; defaults to 0.',
  ang_vel_xy: 'Penalizes roll/pitch angular velocity away from a target — discourages wobbling side to side or front to back. Target set in "Target variable" above; defaults to 0.',
  contact: 'Rewards feet touching down at the right point in the walking gait cycle — encourages a proper stance/swing rhythm instead of shuffling or dragging.',
  contact_no_vel: 'Penalizes a foot moving while it’s supposed to be planted on the ground — discourages slipping/skidding on stance feet.',
  alive: 'A flat per-step bonus just for still being upright — the direct incentive to survive longer, not fall.',
  hip_pos: 'Penalizes hip joints straying from their default/neutral angle — keeps the stance from splaying too wide or crossing.',
  feet_swing_height: 'Rewards lifting a swinging foot to a target clearance height — keeps it from scuffing/tripping on the ground mid-step.',
  feet_air_time: 'Rewards a foot staying airborne for a healthy swing duration — discourages tiny shuffling steps.',
  dof_acc: 'Penalizes joint acceleration — discourages jerky, high-effort motion.',
  dof_vel: 'Penalizes joint velocity — discourages fast, thrashy joint motion.',
  dof_power: 'Penalizes mechanical power drawn by the joints (torque × velocity) — a rough energy-efficiency term.',
  torques: 'Penalizes the raw torque commanded at each joint — discourages straining the motors.',
  action_rate: 'Penalizes the action changing a lot step-to-step — discourages twitchy, high-frequency control output.',
  action_smoothness: 'Penalizes changes in the RATE of action change (second derivative) — a stronger smoothness term than action_rate.',
  dof_pos_limits: 'Penalizes joints approaching their physical range-of-motion limits — keeps it away from the mechanical stops.',
  torque_limits: 'Penalizes torque commands approaching the motor’s rated limit.',
  collision: 'Penalizes non-foot body parts (shins, torso, etc.) touching something — discourages the robot bumping into itself or the environment.',
  termination: 'A one-time penalty applied the instant an episode ends in failure (e.g. a fall) — separate from `alive`, which pays out every step it doesn’t.',
  no_fly: 'Penalizes having zero feet in contact with the ground at once — discourages an ungrounded/floating gait.',
  feet_stumble: 'Penalizes a foot catching on a vertical surface (like a step edge) while moving horizontally — a stumble detector.',
  feet_slip: 'Penalizes horizontal foot velocity while that foot is in contact — another anti-skidding term, foot-velocity-based rather than binary.',
  foot_clearance: 'Rewards a swinging foot reaching a target height at the right point in its swing — similar intent to feet_swing_height, different formulation.',
  foot_landing_vel: 'Penalizes a foot moving fast (vertically) at the moment it touches down — discourages hard, stomping landings.',
  foot_acc: 'Penalizes foot acceleration — discourages sudden, jerky foot motion.',
  keep_balance: 'A composite balance-related bonus specific to this task/robot — see `_reward_keep_balance()` in the env source for the exact formula.',
  dof_vel_stand_still: 'Penalizes joint velocity while the commanded velocity is ~zero — keeps a "stand still" command from turning into idle fidgeting.',
  dof_pos_stand_still: 'Penalizes joints drifting from default pose while the commanded velocity is ~zero — same idea, for posture instead of motion.',
  feet_contact_stand_still: 'Rewards keeping both feet planted while the commanded velocity is ~zero — discourages stepping in place when told to stand still.',
  dof_close_to_default: 'Penalizes joints straying from their default pose in general — a mild prior toward a "neutral" posture.',
  dof_close_to_default_stand_still: 'Same as dof_close_to_default, but only applied while the commanded velocity is ~zero.',
  actual_lin_vel_x: 'Not a reward term — a plain diagnostic of the base\'s actual forward/strafe velocity, logged for every run so it can be compared against tracking_lin_vel\'s target.',
};

// Tooltip text for the 3 fixed METRIC_SPECS keys — these are training-run
// stats, not `_reward_<name>` terms, so they don't belong in
// REWARD_TERM_GLOSSARY above but still need the same didactic hover/focus
// treatment everywhere they're shown (Result list and the chart checklist).
const CORE_METRIC_GLOSSARY = {
  episode_length: 'How many steps the average episode lasted before ending (falling, timing out, etc.) in this logged block — the main signal for "is it still falling over".',
  reward: 'The average total reward per episode in this logged block — the sum of every weighted reward term, the one number PPO is actually optimizing.',
  noise_std: 'The standard deviation of the exploration noise PPO is currently adding to actions — starts high for exploration and should shrink as training converges.',
};

// Shared by the Result list and the chart checklist so both use the exact
// same wording for the same key.
function metricTooltip(key) {
  if (key in CORE_METRIC_GLOSSARY) return CORE_METRIC_GLOSSARY[key];
  const term = key.startsWith('rew_') ? key.slice(4) : key;
  return REWARD_TERM_GLOSSARY[term] || `No description written for "${term}" yet.`;
}

// Shared data-tip + .info-term-name/.info-term-name-label wrapping — one
// place so every row in the merged Result list uses the same tooltip
// mechanism.
function metricLabelSpan(spec) {
  const name = document.createElement('span');
  name.className = 'info-term-name';
  name.tabIndex = 0;
  name.setAttribute('data-tip', metricTooltip(spec.key));
  const label = document.createElement('span');
  label.className = 'info-term-name-label';
  label.textContent = spec.label;
  name.appendChild(label);
  return name;
}

// A metric's "current value" — info.metrics.final only ever has the 3 core
// keys (see training.py's parse_training_log), so any extra rew_<term> key
// has to come from the last (most recent) point of the series instead.
function metricFinalValue(key, info) {
  if (info.metrics.final && info.metrics.final[key] != null) return info.metrics.final[key];
  const series = info.metrics.series;
  if (series && series.length) {
    const v = series[series.length - 1][key];
    if (v != null) return v;
  }
  return null;
}

function formatMetricValue(key, val) {
  const decimals = key === 'episode_length' ? 1 : key === 'reward' || key === 'noise_std' ? 3 : 4;
  return val.toFixed(decimals);
}

// isCoreMetric()'s three keys are training-run stats (a count, a sum, a
// std-dev) — not reward terms — so they don't get the pos/neg centered bar
// below; only actual reward-term rows are commensurable that way.
function isCoreMetric(key) {
  return METRIC_SPECS.some((s) => s.key === key);
}

// One merged row list backing the "Result" section: the chartable menu
// (core stats + whatever rew_<term> keys are common across every sampled
// block, see buildMetricMenu()) PLUS any reward term that only showed up in
// the final logged block (present in final_reward_terms but not common
// enough to make the series) — those still get a bar+value, just no
// checkbox, since there's no series to plot them against.
function buildDisplayRows(info, menu) {
  const rows = menu.map((spec) => ({ ...spec, chartable: true }));
  const menuKeys = new Set(rows.map((r) => r.key));
  const finalTerms = info.metrics.final_reward_terms || {};
  const extraTerms = Object.keys(finalTerms).filter((t) => !menuKeys.has(`rew_${t}`)).sort();
  for (const term of extraTerms) {
    const key = `rew_${term}`;
    rows.push({ key, label: term.replace(/_/g, ' '), color: hashColor(key), chartable: false });
  }
  return rows;
}

function rowValue(row, info) {
  return row.chartable ? metricFinalValue(row.key, info) : info.metrics.final_reward_terms[row.key.slice(4)];
}

// Replaces the old three-way split (a plain Result list mirroring the
// checkboxes, the checkbox grid itself, and a separate "what the reward
// actually optimized" bar list) with one list: checkbox (chart on/off,
// absent when there's no chart to toggle), swatch (matches the chart's
// line color), name+tooltip, a centered pos/neg bar for actual reward
// terms, and the value — all in one row so nothing needs cross-referencing
// between sections. `interactive` is false when there's no series to chart
// (a policy with only a couple of logged blocks) — checkboxes are dropped
// entirely rather than shown disabled, since "select for a chart that
// doesn't exist" isn't a real choice.
const METRIC_LIST_VISIBLE_COUNT = 10;

function renderMetricList(wrap, rows, info, interactive, checkboxes, refreshChart, syncCheckboxes) {
  wrap.replaceChildren();
  wrap.classList.toggle('non-interactive', !interactive);
  checkboxes.length = 0;
  const termRows = rows.filter((r) => !isCoreMetric(r.key));
  const maxAbs = Math.max(...termRows.map((r) => Math.abs(rowValue(r, info) ?? 0)), 1e-9);
  const presentRows = rows.filter((r) => rowValue(r, info) != null);
  const visibleRows = metricListExpanded ? presentRows : presentRows.slice(0, METRIC_LIST_VISIBLE_COUNT);
  for (const row of visibleRows) {
    const val = rowValue(row, info);
    const line = document.createElement('div');
    line.className = 'info-result-row';

    if (interactive) {
      const chk = document.createElement('input');
      chk.type = 'checkbox';
      if (row.chartable) {
        chk.checked = selectedChartKeys.has(row.key);
        chk.addEventListener('change', () => {
          if (chk.checked) selectedChartKeys.add(row.key);
          else selectedChartKeys.delete(row.key);
          refreshChart();
        });
        checkboxes.push({ chk, spec: row });
      } else {
        chk.disabled = true;
        chk.title = 'No series data to chart for this run';
      }
      line.appendChild(chk);
    }

    const swatch = document.createElement('span');
    swatch.className = 'info-chart-check-swatch';
    swatch.style.background = row.color;
    line.appendChild(swatch);
    line.appendChild(metricLabelSpan(row));

    const track = document.createElement('div');
    track.className = 'info-result-bar-track';
    if (!isCoreMetric(row.key)) {
      track.classList.add('info-term-bar-track');
      const bar = document.createElement('div');
      bar.className = 'info-term-bar';
      // Track spans [-maxAbs, +maxAbs] centered at 50% — a term's bar grows
      // right from center if it rewards (positive), left if it penalizes.
      const halfPct = (Math.abs(val) / maxAbs) * 50;
      bar.style.width = `${halfPct}%`;
      bar.style.left = val >= 0 ? '50%' : `${50 - halfPct}%`;
      bar.style.background = val >= 0 ? 'var(--accent2)' : 'var(--danger, #d9534f)';
      track.appendChild(bar);
    }
    line.appendChild(track);

    const v = document.createElement('span');
    v.className = 'info-result-val';
    v.textContent = formatMetricValue(row.key, val);
    line.appendChild(v);

    if (interactive && row.chartable) {
      line.title = 'Double-click to show only this variable on the chart';
      line.addEventListener('dblclick', (e) => {
        e.preventDefault();
        selectedChartKeys.clear();
        selectedChartKeys.add(row.key);
        syncCheckboxes();
        refreshChart();
      });
    }
    wrap.appendChild(line);
  }

  if (presentRows.length > METRIC_LIST_VISIBLE_COUNT) {
    const toggle = document.createElement('button');
    toggle.type = 'button';
    toggle.className = 'info-result-show-all-btn';
    toggle.textContent = metricListExpanded ? 'Show fewer' : `Show all (${presentRows.length})`;
    toggle.addEventListener('click', () => {
      metricListExpanded = !metricListExpanded;
      renderMetricList(wrap, rows, info, interactive, checkboxes, refreshChart, syncCheckboxes);
    });
    wrap.appendChild(toggle);
  }

  return wrap;
}

// ---- network architecture (José, 2026-12-05) ----
// A button next to the Task row (or a double-click on the task's name)
// unfolds a drawing of the policy's actor network right below it: the real
// layer sizes read from its weights, every input term with what it means,
// and what the outputs drive. Backed by ControlService.get_policy_architecture()
// (legged_gym/control/architecture.py). Names need the policy to belong to
// the task this driver runs; for another task only the layers are drawn.
// Built so a later version can light up live activations on the same boxes.
function attachNetworkToggle(section, name) {
  const dl = section.querySelector('dl.info-kv');
  const taskDd = dl && [...dl.querySelectorAll('dt')].find((dt) => dt.textContent === 'Task')?.nextElementSibling;
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'net-toggle-btn';
  btn.textContent = 'Show neural network';
  const panel = document.createElement('div');
  panel.className = 'net-panel';
  panel.hidden = true;
  let loaded = false;
  const toggle = () => {
    panel.hidden = !panel.hidden;
    btn.textContent = panel.hidden ? 'Show neural network' : 'Hide neural network';
    if (!panel.hidden && !loaded) {
      loaded = true;
      panel.textContent = 'Loading…';
      call('get_policy_architecture', { name }).then((arch) => {
        panel.innerHTML = '';
        panel.appendChild(arch ? renderNetwork(arch) : infoEmpty('No network information for this policy.'));
      }).catch((e) => { panel.textContent = `Couldn't load the network: ${e.message}`; });
    }
  };
  btn.addEventListener('click', toggle);
  if (taskDd) {
    taskDd.classList.add('net-task-name');
    taskDd.title = 'Double-click to show this family\'s neural network';
    taskDd.addEventListener('dblclick', toggle);
  }
  (dl && dl.nextSibling) ? section.insertBefore(btn, dl.nextSibling) : section.appendChild(btn);
  section.insertBefore(panel, btn.nextSibling);
}

function infoEmpty(text) {
  const p = document.createElement('p');
  p.className = 'info-empty';
  p.textContent = text;
  return p;
}

const SVG_NS = 'http://www.w3.org/2000/svg';
function svgEl(tag, attrs, text) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (text != null) el.textContent = text;
  return el;
}

function renderNetwork(arch) {
  const wrap = document.createElement('div');
  const layers = arch.layers || [];
  if (!layers.length) {
    wrap.appendChild(infoEmpty('Could not read this policy\'s layers.'));
    return wrap;
  }
  const sizes = [layers[0].in, ...layers.map((l) => l.out)];
  const params = layers.reduce((n, l) => n + l.in * l.out + l.out, 0);

  const summary = document.createElement('div');
  summary.className = 'net-summary';
  summary.textContent = `Actor MLP · ${sizes.join(' → ')} · ${arch.activation} · `
    + `${params.toLocaleString()} parameters · weights from ${arch.weights_from}`;
  wrap.appendChild(summary);

  // Columns: inputs (one box per observation term, height ~ its width),
  // hidden layers, outputs. Box heights use sqrt so a 512-wide layer and a
  // 3-wide gyro both stay visible.
  const W = 560, H = 300, padY = 14;
  const svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, class: 'net-svg', role: 'img' });
  const nCols = sizes.length;
  const colX = (i) => 70 + i * ((W - 140) / (nCols - 1));
  const maxS = Math.sqrt(Math.max(...sizes));
  const hFor = (n) => Math.max(14, (H - 2 * padY) * Math.sqrt(n) / maxS);
  const inputs = arch.inputs || [];

  // input column
  const inBoxes = [];
  if (inputs.length) {
    const total = inputs.reduce((a, t) => a + t.total, 0);
    const avail = H - 2 * padY - 3 * (inputs.length - 1);
    let y = padY;
    inputs.forEach((t) => {
      const h = Math.max(10, avail * t.total / total);
      inBoxes.push({ y, h, t });
      y += h + 3;
    });
    const scale = (H - 2 * padY) / (y - 3 - padY);
    let yy = padY;
    inBoxes.forEach((b) => { b.h *= scale; b.y = yy; yy += b.h + 3 * scale; });
  }
  const colBoxes = sizes.map((n, i) => {
    const h = i === 0 && inBoxes.length ? H - 2 * padY : hFor(n);
    return { x: colX(i), y: (H - h) / 2, h, n };
  });

  // connections first (under the boxes)
  for (let i = 0; i < nCols - 1; i++) {
    const a = colBoxes[i], b = colBoxes[i + 1];
    const fans = 9;
    for (let k = 0; k < fans; k++) {
      for (let m = 0; m < fans; m++) {
        if ((k + m) % 2) continue;
        svg.appendChild(svgEl('line', {
          x1: a.x + 14, y1: a.y + a.h * (k + 0.5) / fans, x2: b.x - 14, y2: b.y + b.h * (m + 0.5) / fans,
          class: 'net-edge',
        }));
      }
    }
  }
  // input boxes
  if (inBoxes.length) {
    inBoxes.forEach(({ y, h, t }) => {
      const r = svgEl('rect', { x: colX(0) - 14, y, width: 28, height: h, rx: 3, fill: hashColor(t.name), class: 'net-box' });
      r.appendChild(svgEl('title', {}, `${t.name}: ${t.per_frame} × ${t.history} frames = ${t.total}\n${t.doc}`));
      svg.appendChild(r);
      if (h >= 9) {
        svg.appendChild(svgEl('text', { x: colX(0) - 18, y: y + h / 2 + 3, class: 'net-label', 'text-anchor': 'end' },
          `${t.name} ${t.total}`));
      }
    });
  } else {
    const b = colBoxes[0];
    svg.appendChild(svgEl('rect', { x: b.x - 14, y: b.y, width: 28, height: b.h, rx: 3, class: 'net-box net-input' }));
  }
  // hidden + output columns
  colBoxes.forEach((b, i) => {
    if (i === 0) return;
    const out = i === nCols - 1;
    const r = svgEl('rect', { x: b.x - 14, y: b.y, width: 28, height: b.h, rx: 6,
      class: out ? 'net-box net-output' : 'net-box net-hidden' });
    r.appendChild(svgEl('title', {}, out ? `${b.n} outputs` : `${b.n} neurons, ${arch.activation}`));
    svg.appendChild(r);
    // a few neuron dots inside, as a hint that each column is neurons
    const dots = Math.min(7, Math.floor(b.h / 12));
    for (let k = 0; k < dots; k++) {
      svg.appendChild(svgEl('circle', { cx: b.x, cy: b.y + b.h * (k + 0.5) / dots, r: 3, class: 'net-dot' }));
    }
    svg.appendChild(svgEl('text', { x: b.x, y: b.y + b.h + 12, class: 'net-label', 'text-anchor': 'middle' }, String(b.n)));
    svg.appendChild(svgEl('text', { x: b.x, y: b.y - 5, class: 'net-label net-sub', 'text-anchor': 'middle' },
      out ? 'output' : `hidden ${i}`));
  });
  svg.appendChild(svgEl('text', { x: colX(0), y: H - 1, class: 'net-label net-sub', 'text-anchor': 'middle' },
    `input ${sizes[0]}`));
  wrap.appendChild(svg);

  // How it works, in words.
  const hist = inputs.length ? Math.max(...inputs.map((t) => t.history)) : null;
  const how = document.createElement('p');
  how.className = 'net-explain';
  how.textContent = 'How to read it: every control step (50 per second) the robot packs what it senses into one '
    + `list of ${sizes[0]} numbers`
    + (hist && hist > 1 ? ` — each sensor's last ${hist} readings, oldest first, so the network can feel motion and trends —` : '')
    + '. Each neuron of the first hidden layer multiplies all of those numbers by its own learned weights, adds '
    + `them up with a bias and passes the sum through ${arch.activation} (negative sums are squashed, positive ones `
    + 'pass). The next layers do the same with the previous layer\'s neurons, so they build features on top of '
    + `features. The last layer has no activation: its ${sizes[sizes.length - 1]} numbers are the action. `
    + (arch.action || '');
  wrap.appendChild(how);

  if (!arch.names_available) {
    if (arch.names_note) wrap.appendChild(infoEmpty(arch.names_note));
    return wrap;
  }

  // Inputs: one row per term, with its meaning and (folded) the names of
  // every number in it.
  const inHead = document.createElement('h4');
  inHead.className = 'net-head';
  inHead.textContent = `Inputs (${sizes[0]})`;
  wrap.appendChild(inHead);
  inputs.forEach((t) => wrap.appendChild(netTermRow(t.name, hashColor(t.name),
    `${t.per_frame}${t.history > 1 ? ` × ${t.history} frames = ${t.total}` : ''}`, t.doc, t.labels)));

  const outHead = document.createElement('h4');
  outHead.className = 'net-head';
  outHead.textContent = `Outputs (${(arch.outputs || []).length})`;
  wrap.appendChild(outHead);
  wrap.appendChild(netTermRow('action', 'var(--accent)', String((arch.outputs || []).length), arch.action, arch.outputs));
  return wrap;
}

function netTermRow(name, color, size, doc, labels) {
  const row = document.createElement('details');
  row.className = 'net-term';
  const sum = document.createElement('summary');
  const sw = document.createElement('span');
  sw.className = 'info-chart-check-swatch';
  sw.style.background = color;
  sum.appendChild(sw);
  const b = document.createElement('b');
  b.textContent = ` ${name} `;
  sum.appendChild(b);
  const sz = document.createElement('span');
  sz.className = 'net-size';
  sz.textContent = `[${size}] `;
  sum.appendChild(sz);
  sum.appendChild(document.createTextNode(doc || ''));
  row.appendChild(sum);
  if (labels && labels.length) {
    const list = document.createElement('div');
    list.className = 'net-labels';
    list.textContent = labels.map((l, i) => `${i}: ${l}`).join(' · ');
    row.appendChild(list);
  }
  return row;
}

// ---- live rewards of the robot in the web (José, 2026-12-09) ----
// The same curves as a training's Result chart, for the case running now. The chart starts empty
// when a new order appears (the two balls: Random points) or an episode starts, and fills left to
// right as its seconds pass; the previous order stays faint behind it for comparison. The server
// sends env 0's reward terms averaged in 0.1 s bins (MjlabAdapter._reward_tick). The curves shown
// follow the same checkboxes as Result.
let liveSeries = [];       // this order: [{iteration: s since it started, reward, episode_length, rew_<term>...}]
let livePrev = [];         // the previous order, drawn faint
let liveT0 = 0, liveLastI = 0, liveOrder = null, liveChartWrap = null, liveDrawAt = 0, livePolicy = null;

function liveStartOrder(t, order) {
  if (liveSeries.length > 1) livePrev = liveSeries;
  liveSeries = []; liveT0 = t; liveOrder = order;
}

function ingestLiveRewards(status) {
  const live = status.live_rewards;
  if (!live || !live.bins) return;
  if (livePolicy !== status.active) {  // another policy: start over
    livePolicy = status.active; livePrev = []; liveStartOrder(0, null); liveLastI = 0;
  }
  for (const b of live.bins) {
    if (b.i <= liveLastI) continue;
    liveLastI = b.i;
    const t = b.i * live.dt_s;
    const n = b.order ? b.order.n : null;
    if (b.reset || (n != null && (liveOrder == null || n !== liveOrder.n)) || !liveSeries.length && liveT0 === 0) {
      liveStartOrder(t - live.dt_s, b.order || null);
    }
    if (b.order && liveOrder && b.order.n === liveOrder.n) liveOrder = b.order;  // reached_s comes later
    const p = { iteration: t - liveT0, reward: b.total, episode_length: b.episode_s };
    for (const [k, v] of Object.entries(b.terms || {})) p[`rew_${k}`] = v;
    liveSeries.push(p);
  }
  const now = performance.now();
  if (liveChartWrap && document.body.contains(liveChartWrap) && now - liveDrawAt > 200) {
    liveDrawAt = now;
    drawLiveChart();
  }
}

function drawLiveChart() {
  if (!liveChartWrap) return;
  const ref = liveSeries.length ? liveSeries : livePrev;
  if (!ref.length) { liveChartWrap.textContent = 'waiting for the next order…'; return; }
  const menu = buildMetricMenu(ref);
  let active = menu.filter((s) => selectedChartKeys.has(s.key) && s.key !== 'episode_length');
  if (!active.length) active = menu.filter((s) => s.key === 'reward');
  const end = (xs) => (xs.length ? xs[xs.length - 1].iteration : 0);
  const span = Math.max(10, Math.ceil(Math.max(end(liveSeries), end(livePrev)) / 5) * 5);
  const svg = renderSeriesChart(liveSeries.length ? liveSeries : [{ iteration: 0 }], active,
    { xMin: 0, xMax: span, ghost: livePrev, tick: (f) => `${Math.round(f * span)} s` });
  // Expected length of this order (a + b x distance, settle_calib.py) and when it got within 12 cm.
  const NS = 'http://www.w3.org/2000/svg';
  const vline = (t, color, dash, tip) => {
    if (t == null || t > span) return;
    const x = 4 + (560 - 8) * (t / span);
    const l = document.createElementNS(NS, 'line');
    l.setAttribute('x1', x.toFixed(1)); l.setAttribute('x2', x.toFixed(1));
    l.setAttribute('y1', '0'); l.setAttribute('y2', '92');
    l.setAttribute('stroke', color); l.setAttribute('stroke-width', '2');
    if (dash) l.setAttribute('stroke-dasharray', dash);
    const ti = document.createElementNS(NS, 'title'); ti.textContent = tip; l.appendChild(ti);
    svg.appendChild(l);
  };
  vline(liveOrder?.expected_s, 'var(--warn, #e0a030)', '6 4',
    `expected settling: ${liveOrder?.expected_s} s for ${liveOrder?.d0} m (calibration fit)`);
  vline(liveOrder?.reached_s, 'var(--ok, #3fb950)', '2 3', `hands within 12 cm at ${liveOrder?.reached_s} s`);
  // Where each curve settles (José: "es claro cuando se alcanza el máximo, promedio o mínimo de
  // cada señal"): the last moment it is still more than 10 % of its own range away from its level
  // of the last second. A tick in the curve's color at the top; provisional while the order runs.
  const settleOf = (xs, key) => {
    const v = xs.map((p) => p[key]).filter((x) => x != null);
    if (v.length < 12) return null;
    const lvl = v.slice(-10).reduce((a, x) => a + x, 0) / 10;
    const band = 0.1 * ((Math.max(...v) - Math.min(...v)) || 1);
    let k = -1;
    for (let i = 0; i < v.length; i++) if (Math.abs(v[i] - lvl) > band) k = i;
    return k < 0 ? 0 : xs[Math.min(k + 1, xs.length - 1)].iteration;
  };
  const settles = [];
  for (const spec of active) {
    const t = settleOf(liveSeries, spec.key);
    if (t == null || t > span) continue;
    settles.push(`${spec.label} ${t.toFixed(1)} s`);
    const x = 4 + (560 - 8) * (t / span);
    const tick = document.createElementNS(NS, 'line');
    tick.setAttribute('x1', x.toFixed(1)); tick.setAttribute('x2', x.toFixed(1));
    tick.setAttribute('y1', '0'); tick.setAttribute('y2', '14');
    tick.setAttribute('stroke', spec.color); tick.setAttribute('stroke-width', '3');
    const ti = document.createElementNS(NS, 'title'); ti.textContent = `${spec.label} settles at ${t.toFixed(1)} s`;
    tick.appendChild(ti);
    svg.appendChild(tick);
  }
  // "Now": where the curves are being written, top to bottom of the chart.
  if (liveSeries.length) {
    const x = 4 + (560 - 8) * (end(liveSeries) / span);
    const now = document.createElementNS('http://www.w3.org/2000/svg', 'line');
    now.setAttribute('x1', x.toFixed(1)); now.setAttribute('x2', x.toFixed(1));
    now.setAttribute('y1', '0'); now.setAttribute('y2', '92');
    now.setAttribute('stroke', 'var(--accent2)'); now.setAttribute('stroke-width', '1.5');
    svg.appendChild(now);
  }
  liveChartWrap.replaceChildren(svg);
  const sec = liveChartWrap.parentElement;
  const head = sec?.querySelector('.info-live-head');
  if (head) {
    const z = liveOrder?.z;
    head.textContent = `${liveOrder ? `point ${liveOrder.n}${z != null ? ` at ${Math.round(z * 100)} cm` : ''}` : 'this episode'}`
      + (liveOrder?.d0 != null ? ` · ${liveOrder.d0} m away · expected ${liveOrder.expected_s} s (orange)` : '')
      + (liveOrder?.reached_s != null ? ` · reached at ${liveOrder.reached_s} s (green)` : '')
      + ` · ${end(liveSeries).toFixed(1)} s`;
  }
  const vals = sec?.querySelector('.info-live-values');
  const last = liveSeries[liveSeries.length - 1];
  if (vals && last) {
    vals.textContent = active.map((s) => `${s.label}: ${Number(last[s.key]).toFixed(3)}`).join('   ·   ')
      + (settles.length ? `   —   settles at (ticks on top): ${settles.join(' · ')}` : '');
  }
}

function renderLiveSection() {
  const section = infoSection('Live — this robot now');
  const head = document.createElement('div');
  head.className = 'info-chart-caption info-live-head';
  head.style.textAlign = 'left';
  section.appendChild(head);
  liveChartWrap = document.createElement('div');
  section.appendChild(liveChartWrap);
  const caption = document.createElement('div');
  caption.className = 'info-chart-caption';
  caption.textContent = 'starts empty when the two balls appear (a new point) or an episode starts, and fills as its '
    + 'seconds pass; faint: the previous one. 0.1 s bins, each curve on its own range. Same checkboxes as Result below.';
  section.appendChild(caption);
  const vals = document.createElement('div');
  vals.className = 'info-chart-caption info-live-values';
  vals.style.textAlign = 'left';
  section.appendChild(vals);
  drawLiveChart();
  return section;
}

function renderPolicyInfo(info, opts = {}) {
  const frag = document.createDocumentFragment();
  if (!opts.noLive && info.name && info.name === latestStatus?.active && latestStatus?.live_rewards) {
    frag.appendChild(renderLiveSection());
  }

  // Result (stat cards + chart) always renders FIRST — see #policy-info-top
  // in index.html — so comparing policies with ↑/↓ never requires
  // scrolling past Provenance/Training-run to reach the numbers that
  // actually matter for comparison.
  if (info.metrics?.final) {
    const top = document.createElement('div');
    top.id = 'policy-info-top';

    const results = infoSection('Result');
    const series = info.metrics.series || [];
    // The 3 core stats (only if this run has series data to chart) plus
    // every rew_<term> the run tracked, or just the core specs as a plain
    // list when there's no chartable series at all (e.g. a policy with
    // only a few logged blocks).
    const menu = series.length > 1 ? buildMetricMenu(series) : METRIC_SPECS.filter((s) => info.metrics.final[s.key] != null);
    const rows = buildDisplayRows(info, menu);

    // Chart renders first — see #policy-info-top — so the merged list
    // below it (checkbox + bar + value per metric, see renderMetricList())
    // is read as "detail behind the lines above" rather than the other way
    // around.
    const listWrap = document.createElement('div');
    listWrap.className = 'info-result-list';
    const interactive = series.length > 1 && menu.length > 1;

    if (series.length > 1) {
      const chartWrap = document.createElement('div');
      chartWrap.appendChild(renderSeriesChart(series, menu.filter((s) => selectedChartKeys.has(s.key))));
      results.appendChild(chartWrap);

      const caption = document.createElement('div');
      caption.className = 'info-chart-caption';
      caption.textContent = `${series[0].iteration}→${series[series.length - 1].iteration} iterations, normalized to % of this run`
        + (info.metrics_from ? ` — curves of ${info.metrics_from}: this policy is a merge with no run of its own` : '');
      results.appendChild(caption);

      // Checked state comes from the module-level selectedChartKeys, not a
      // per-render default, so the selection survives stepping to a
      // different policy with ↑/↓.
      if (interactive) {
        const checkboxes = [];
        function refreshChart() {
          const active = menu.filter((s) => selectedChartKeys.has(s.key));
          chartWrap.replaceChild(renderSeriesChart(series, active), chartWrap.firstChild);
          renderMetricList(listWrap, rows, info, true, checkboxes, refreshChart, syncCheckboxes);
        }
        function syncCheckboxes() {
          for (const { chk, spec } of checkboxes) chk.checked = selectedChartKeys.has(spec.key);
        }

        const checklistHead = document.createElement('div');
        checklistHead.className = 'info-chart-checks-head';
        const selectAllBtn = document.createElement('button');
        selectAllBtn.type = 'button';
        selectAllBtn.className = 'info-chart-select-all-btn';
        selectAllBtn.textContent = 'Select all';
        selectAllBtn.addEventListener('click', () => {
          for (const spec of menu) selectedChartKeys.add(spec.key);
          syncCheckboxes();
          refreshChart();
        });
        checklistHead.appendChild(selectAllBtn);
        const defaultBtn = document.createElement('button');
        defaultBtn.type = 'button';
        defaultBtn.className = 'info-chart-select-all-btn';
        defaultBtn.textContent = `Default (${METRIC_SPECS.length})`;
        defaultBtn.title = 'Back to the default curves: episode length, mean reward, action noise std';
        defaultBtn.addEventListener('click', () => {
          selectedChartKeys.clear();
          for (const spec of METRIC_SPECS) selectedChartKeys.add(spec.key);
          syncCheckboxes();
          refreshChart();
        });
        checklistHead.appendChild(defaultBtn);
        results.appendChild(checklistHead);

        renderMetricList(listWrap, rows, info, true, checkboxes, refreshChart, syncCheckboxes);
      } else {
        renderMetricList(listWrap, rows, info, false, [], null, null);
      }
    } else {
      renderMetricList(listWrap, rows, info, false, [], null, null);
    }
    results.appendChild(listWrap);
    top.appendChild(results);
    frag.appendChild(top);
  }

  const provenance = infoSection('Provenance');
  provenance.appendChild(kvList([
    ['Task', info.task],
    ['Simulator', info.simulator],
    ['Cloned from', info.base_policy, '– (trained from scratch)'],
    ['Trained via', info.trained_via],
    ['Created', fmtDate(info.created_at)],
  ]));
  attachNetworkToggle(provenance, info.name);
  if (info.command) {
    const cmd = document.createElement('code');
    cmd.className = 'info-cmd';
    cmd.textContent = info.command;
    provenance.appendChild(cmd);
  }
  frag.appendChild(provenance);

  // Only present on a fused policy (TrainingManager.fuse_policies() bakes this into
  // meta.json) — same object shape the "Command that will run" preview builds, plus
  // whatever `warnings` fuse_policies() returned (e.g. "sources trained on different
  // simulators"). This is the ONLY place those warnings live once the Fuse policies
  // panel closes — see its submit handler above for why it doesn't show them itself.
  if (info.fusion) {
    const fusion = infoSection('Fusion');
    const methodLabel = trainingCatalog?.fusion_methods?.find((m) => m.id === info.fusion.method)?.label
      || info.fusion.method;
    fusion.appendChild(kvList([
      ['Method', methodLabel],
      ['Sources', (info.fusion.sources || [])
        .map((s) => `${s.name} (${s.task}, weight ${s.weight})`).join(', ')],
    ]));
    if (info.fusion.warnings?.length) {
      const warn = document.createElement('p');
      warn.className = 'info-warn';
      warn.textContent = info.fusion.warnings.map((w) => `⚠ ${w}`).join('\n');
      fusion.appendChild(warn);
    }
    frag.appendChild(fusion);
  }

  // Only present on a distilled policy (TrainingManager.finalize_policy() bakes this
  // into meta.json from the job's own result.json — see distillation.py/web_distill.py).
  // `loss_curve`/`round_diagnostics` only exist for method="dagger" — behavior_cloning
  // has nothing round-based to chart, so both render as plain text instead below.
  if (info.distillation) {
    const d = info.distillation;
    const methodLabel = trainingCatalog?.distill_methods?.find((m) => m.id === d.method)?.label || d.method;
    const distill = infoSection('Distillation');
    distill.appendChild(kvList([
      ['Method', methodLabel],
      ['Teacher', d.teacher],
      ['BC epochs', d.bc_epochs],
      ['Final BC loss', d.final_bc_loss != null ? d.final_bc_loss.toFixed(4) : null],
    ]));

    // dagger's loss is expected to trend UP round-over-round by design — each round's
    // training set is a strict superset of the last, MORE, and HARDER (the student's
    // own drifted states, not just the teacher's clean trajectory) — see
    // distillation.dagger_train()'s docstring. Without this chart, `final_bc_loss`
    // alone looks like a regression when it's actually the expected shape.
    if (d.loss_curve?.length > 1) {
      const series = d.loss_curve.map((p, i) => ({ iteration: i, loss: p.loss }));
      const numRounds = new Set(d.loss_curve.map((p) => p.round)).size;
      const chartWrap = document.createElement('div');
      chartWrap.appendChild(renderSeriesChart(series, [{ key: 'loss', color: 'var(--danger, #d9534f)' }]));
      distill.appendChild(chartWrap);
      const caption = document.createElement('div');
      caption.className = 'info-chart-caption';
      caption.textContent = `MSE loss vs. teacher across ${numRounds} dagger round${numRounds === 1 ? '' : 's'} — `
        + `expected to trend UP round-to-round (each round's dataset grows harder, not worse-fit)`;
      distill.appendChild(caption);
    }

    if (d.round_diagnostics?.length) {
      const table = document.createElement('pre');
      table.className = 'info-cmd';
      table.textContent = d.round_diagnostics.map((r) => {
        const vx = r.actual_lin_vel_x, yaw = r.commanded_ang_vel_yaw;
        return `round ${r.round + 1}  beta=${r.beta.toFixed(2)}  loss=${r.final_loss.toFixed(4)}  `
          + `actual_vx std=${vx.std.toFixed(3)}  cmd_yaw range=[${yaw.min.toFixed(2)}, ${yaw.max.toFixed(2)}]  `
          + `|action|=${r.action_abs_mean.toFixed(3)}`;
      }).join('\n');
      distill.appendChild(table);
    } else if (d.rollout_diagnostics) {
      // behavior_cloning (or a dagger run predating round_diagnostics) — only the
      // single aggregate rollout's coverage is available, same fields, one line.
      const rd = d.rollout_diagnostics;
      const table = document.createElement('pre');
      table.className = 'info-cmd';
      table.textContent = `actual_vx std=${rd.actual_lin_vel_x.std.toFixed(3)}  `
        + `cmd_yaw range=[${rd.commanded_ang_vel_yaw.min.toFixed(2)}, ${rd.commanded_ang_vel_yaw.max.toFixed(2)}]  `
        + `|action|=${rd.action_abs_mean.toFixed(3)}`;
      distill.appendChild(table);
    }

    frag.appendChild(distill);
  }

  if (info.entropy_coef != null || (info.reward_scale_overrides && Object.keys(info.reward_scale_overrides).length)) {
    const tuning = infoSection('Tuning overrides (vs. task defaults)');
    const pairs = [['entropy_coef', info.entropy_coef]];
    for (const [k, v] of Object.entries(info.reward_scale_overrides || {})) pairs.push([`reward: ${k}`, v]);
    tuning.appendChild(kvList(pairs));
    frag.appendChild(tuning);
  }

  const run = infoSection('Training run');
  run.appendChild(kvList([
    ['Iterations', info.iterations_done],
    ['Requested budget', info.max_iterations ? `${info.max_iterations} iterations` : (info.max_minutes ? `${info.max_minutes} min` : null)],
    ['Wall time', fmtDuration(info.elapsed_s)],
    ['Parallel envs', info.num_envs],
  ]));
  frag.appendChild(run);

  const paths = infoSection('Files');
  paths.appendChild(kvList([
    ['Checkpoint', info.checkpoint_path],
    ['Fine-tunable from', info.has_train_checkpoint ? 'yes (train_checkpoint.pt)' : 'no'],
    ['Full log', info.log_path],
  ]));
  frag.appendChild(paths);

  return frag;
}

// ---- boot: one hello, then paint (docs/web_architecture_review.md 6.1) ----

function bootStep(key, state, text) {
  const li = document.querySelector(`#boot-overlay [data-step="${key}"]`);
  if (!li) return;
  li.dataset.state = state;
  if (text) li.querySelector('.boot-text').textContent = text;
}
function bootDone() {
  const ov = document.getElementById('boot-overlay');
  if (ov) ov.hidden = true;
}
// The page's first state comes in ONE reply: status (with the scene playing) and the Training
// combo's experiments. Panels paint from it, then the 3D view is mounted.
function sayHello() {
  bootStep('socket', 'ok');
  bootStep('state', 'run');
  const t0 = performance.now();
  return call('hello').then((h) => {
    bootStep('state', 'ok', `Robot state (${Math.round(performance.now() - t0)} ms)`);
    lastStatusJSON = null;
    applyStatus(h.status);
    if (serverGone) {
      // A new server process: its 3D view restarted too, and its lab counts frames from zero.
      serverGone = false;
      const fr = document.querySelector('#view-sim iframe');
      if (fr) fr.src = fr.src;
      if (window.labReset) window.labReset();
    }
    if (window.labHello) window.labHello(h);
    bootStep('train', 'ok');
    mountSimIframe();
    bootDone();
  }).catch((e) => {
    bootStep('state', 'err', `Robot state failed: ${e.message}`);
    const retry = document.getElementById('boot-retry');
    if (retry) retry.hidden = false;
  });
}

// ---- boot ----

async function boot() {
  const [config, km] = await Promise.all([
    fetch('/config').then((r) => r.json()),
    fetch('/keymap.json').then((r) => r.json()),
  ]);
  keymap = Object.fromEntries(
    Object.entries(km).filter(([k, v]) => v && typeof v === 'object' && !k.startsWith('_'))
  );
  // Policy-switch shortcuts (keyByPolicy/policyByKey) are NOT loaded from
  // keymap.json — they're derived from list position on every render; see
  // recomputePolicyShortcuts().

  // The Simulator is the permanent base layer (see the block comment near
  // mountSimIframe()) — mount it once, right here at boot, and never again.
  viserPort = config.viser_port;
  // The 3D view is mounted once the page has the server's state (helloDone), so the robot never
  // shows before the panels can say what it is doing.

  applyRuntimeConfig(config);

  bindKeycapActions();
  initSectionDrag();
  restorePanelOrder();
  initSectionMoveButtons();
  initPopovers();

  connect();
  // keysArmed starts true — no drawer is open at boot, so the (always-
  // mounted) Simulator is what's showing; see openDrawer()/closeDrawer().
  setKeysArmed();
}

boot();
