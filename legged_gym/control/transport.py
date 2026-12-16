"""
ControlServer — the networked transport wrapping ControlService, per
service.py's own docstring ("wrap this same class with a tiny JSON-RPC-ish
layer over WebSocket when a networked front-end is needed").

Built on FastAPI + uvicorn rather than the raw `websockets` library so the
same process/port can later mount the Stage B static web UI and docs
alongside this `/ws` route (`self.app` is a plain FastAPI instance — add
routes/mounts to it before calling `serve_in_thread()`). The wire protocol
is unaffected by this choice: `/ws` is a standard WebSocket endpoint, so any
`websockets`-based client (including this file's tests) connects to it
exactly as it would to a bare `websockets.serve` server.

Threading model (read before touching this file): uvicorn runs the FastAPI
app on its own asyncio event loop, on its own thread, started by
`serve_in_thread`. The sim loop (rugiar_driver.py's `while True`) is
synchronous and lives on the main thread, calling `service.tick(obs)` once
per control step. These two must never call ControlService directly across
threads. Instead:

  - Commands: the `/ws` handler receiving `{"method": ..., "params": ...}`
    puts (websocket, message) onto `self.commands`, a plain `queue.Queue`
    (thread-safe by construction). The sim loop calls `drain_commands()`
    once per tick, which executes each queued method against ControlService
    ON THE SIM THREAD and stashes the JSON-RPC result to send back.
  - Telemetry: the sim loop calls `publish_status(service.status())` once
    per tick, which just replaces a shared dict under a lock. A background
    asyncio task broadcasts that dict to all connected clients at ~10 Hz —
    it never reads from ControlService directly.

This mirrors how viser's GUI buttons already work today (viser calls
request_switch/pause/estop from its own thread; those methods are cheap
flag-sets, which is why it's been safe) — this file just makes the
single-threaded-command-execution rule explicit instead of accidental.
"""
from __future__ import annotations

import asyncio
import json
import queue
import threading
from typing import Optional

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse

# The whole ControlService surface this transport exposes. estop is always
# accepted (see dispatch()) — it must never be blocked by anything here,
# mirroring the "estop always wins" rule already enforced inside
# ControlService/SafetyGovernor.
#
# request_switch/pause/estop specifically (below) are also the three methods
# viser's own GUI callbacks call directly on ControlService, on viser's own
# thread, bypassing this file's queue/drain_commands() entirely — see the
# module docstring's "Threading model" section above. That is safe ONLY
# because all three are cheap flag-sets (they set a field/append to a queue
# and return; no I/O, no per-tick state they race with). Before adding any
# other method to that direct-call path (i.e. before a viser callback is
# allowed to call it straight, without going through commands/drain_commands
# like everything else here), re-verify it is still just a cheap flag-set —
# if it does anything more, route it through the queue instead, the way
# every other method in METHODS already is.
METHODS = {
    "request_switch", "status", "pause", "resume", "estop",
    "restart", "start_run", "end_run", "set_command", "set_walk_target", "set_sticks", "set_stick_zone", "set_hand_point", "set_point_height", "set_random_points", "set_order_fit", "set_tutor_view", "set_random_orders",
    "set_random_events", "set_episode_timeout",
    "set_operator_speed_limit", "get_odometry",
    "training_catalog", "start_training", "start_distillation", "system_info", "kaggle_quota",
    "estimate_training_time",
    "task_defaults", "delete_policy", "rename_policy", "policy_info",
    "get_policy_weight_fingerprint", "get_policy_architecture",
    "refresh_local_policies", "fuse_policies", "set_run_monitor",
    "list_families", "switch_family",
    "list_motions", "switch_motion",
    "lab_poll", "lab_info", "lab_weights", "lab_experiment_definition", "lab_select_joint", "lab_reward_terms", "lab_experiment_start",
    "lab_experiment_stop", "lab_experiment_status", "lab_experiments", "lab_run_result", "lab_robot_image",
    "hello", "start_scene", "stop_scene",
    "start_experiment_training", "stop_experiment_training", "experiment_training_status", "training_rewards",
    "policy_table", "policy_lineage", "publish_policy",
}


class ControlServer:
    def __init__(self, service, host: str = "0.0.0.0", port: int = 9017,
                 token: Optional[str] = None):
        self.service = service
        self.host = host
        self.port = port
        # Shared-secret gate on /ws — see _ws_endpoint(). None means "no
        # auth" (fine on a machine only ever reachable from localhost, e.g.
        # the sim demo); set this whenever host is non-localhost, which is
        # exactly the case rugiar_driver.py's --real mode targets, so any
        # client on the robot's network — the web UI included — needs the
        # token to open a connection at all. There is deliberately no
        # per-method exception for estop here: the real emergency stop is
        # the robot's own physical remote/kill switch (RealAdapter.estop()
        # is reachable over DDS regardless of this server), not this RPC —
        # see docs/index.html §13.
        self.token = token

        # Sim-thread -> socket-thread handoff of the latest status snapshot.
        self._status_lock = threading.Lock()
        self._latest_status: dict = {}

        # Socket-thread -> sim-thread command handoff.
        self.commands: "queue.Queue[tuple]" = queue.Queue()

        # Sim-thread -> socket-thread handoff of the latest camera frame,
        # same pattern as _status_lock/_latest_status above. Holds a single
        # already-JPEG-encoded frame (see publish_camera_frame()) — no
        # queue/backlog, a stale in-flight frame is simply overwritten,
        # since a live preview should always show the newest frame, not
        # catch up through old ones.
        self._camera_lock = threading.Lock()
        self._latest_frame_jpeg: Optional[bytes] = None

        # Same slot-and-lock pattern for the optional depth camera feed.
        self._depth_camera_lock = threading.Lock()
        self._latest_depth_frame_jpeg: Optional[bytes] = None

        self._clients = set()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._uvicorn_server: Optional[uvicorn.Server] = None

        # A plain FastAPI app exposing only /ws today. Stage B mounts the
        # static web UI and docs/ onto this SAME app (before serve_in_thread
        # is called) rather than standing up a second server/port.
        self.app = FastAPI()
        self.app.add_api_websocket_route("/ws", self._ws_endpoint)
        # No token gate here — same precedent as /config and the web/docs
        # StaticFiles mounts rugiar_driver.py adds below: --token protects
        # the command surface reachable over /ws, not general content this
        # server serves. See publish_camera_frame()/get_camera_frame() (
        # adapter.py) for where the actual frames come from.
        self.app.add_api_route("/camera.mjpg", self._camera_stream_endpoint, methods=["GET"])
        self.app.add_api_route("/depth.mjpg", self._depth_camera_stream_endpoint, methods=["GET"])

        # StaticFiles (mounted by rugiar_driver.py for web/ and docs/)
        # sends no Cache-Control header by default, so browsers fall back to
        # heuristic caching and can keep serving a stale web/app.js or
        # index.html for a long time — even across a hard reload, since a
        # conditional request isn't guaranteed either. This is a local dev
        # tool whose files change every run; there is never a reason to
        # cache them. Force revalidation-free fetches on every request.
        @self.app.middleware("http")
        async def _no_cache(request, call_next):
            response = await call_next(request)
            response.headers["Cache-Control"] = "no-store"
            return response

        if host not in ("localhost", "127.0.0.1", "::1") and token is None:
            print(f"[ControlServer] WARNING: binding to non-localhost host "
                  f"'{host}' with no token — commands (incl. request_switch, "
                  f"estop) will be reachable, unauthenticated, from the network.")

    # ---- called from the sim loop thread, once per tick ----

    def publish_status(self, status: dict) -> None:
        with self._status_lock:
            self._latest_status = status

    def publish_camera_frame(self, jpeg_bytes: bytes) -> None:
        """Sim-thread -> socket-thread handoff of one already-JPEG-encoded
        camera frame — see rugiar_driver.py's control loop, which calls
        this every N ticks (RgbCameraCfg.decimation) with whatever
        adapter.get_camera_frame() returned, re-encoded to JPEG. Picked up
        by _mjpeg_stream() below and pushed to every client on /camera.mjpg.
        A no-op call with nothing new to show is fine — callers just don't
        call this on ticks with no frame (get_camera_frame() returned None)."""
        with self._camera_lock:
            self._latest_frame_jpeg = jpeg_bytes

    def publish_depth_frame(self, jpeg_bytes: bytes) -> None:
        """Same handoff pattern as publish_camera_frame(), for the depth
        camera feed on /depth.mjpg."""
        with self._depth_camera_lock:
            self._latest_depth_frame_jpeg = jpeg_bytes

    def drain_commands(self) -> None:
        """Execute every command queued since the last tick, on THIS
        (the sim loop's) thread — never on the socket thread, no exceptions
        (estop included: on RealAdapter, estop() is a real DDS write, and
        the whole point of this queue is that ControlService is only ever
        touched from the sim thread). Call once per tick, right alongside
        service.tick(obs). estop messages are executed first within a
        batch so they never wait behind unrelated queued commands."""
        pending = []
        while True:
            try:
                pending.append(self.commands.get_nowait())
            except queue.Empty:
                break
        pending.sort(key=lambda item: item[1].get("method") != "estop")

        for websocket, msg in pending:
            reply = self._dispatch(msg)
            self._send_threadsafe(websocket, reply)

    def _dispatch(self, msg: dict) -> dict:
        msg_id = msg.get("id")
        method = msg.get("method")
        params = msg.get("params") or {}

        if method not in METHODS:
            return {"id": msg_id, "error": f"unknown method '{method}'. Valid: {sorted(METHODS)}"}

        try:
            fn = getattr(self.service, method)
            result = fn(**params)
        except Exception as e:  # noqa: BLE001 - report to the caller, don't crash the sim loop
            return {"id": msg_id, "error": f"{type(e).__name__}: {e}"}

        return {"id": msg_id, "result": result}

    # ---- socket-side (runs on the server's own thread/event loop) ----

    async def _ws_endpoint(self, websocket: WebSocket) -> None:
        if self.token is not None and websocket.query_params.get("token") != self.token:
            # Reject before accept() — the client never gets a usable
            # connection, just an HTTP 403 at the handshake. web/app.js
            # forwards the page's own ?token=... query param here (see
            # index.html), and any other client (a home-made joystick
            # bridge, say) must do the same — see docs/index.html §13.
            await websocket.close(code=4401)
            return
        await websocket.accept()
        self._clients.add(websocket)
        try:
            while True:
                raw = await websocket.receive_text()
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError as e:
                    await websocket.send_text(json.dumps({"error": f"invalid JSON: {e}"}))
                    continue
                if not isinstance(msg, dict):
                    # Reject here, on the socket thread — never enqueue a
                    # non-dict payload. drain_commands()/dispatch() assume
                    # dict .get() access; a bad payload must not be able to
                    # crash the sim thread over a client typo.
                    await websocket.send_text(json.dumps({"error": "message must be a JSON object"}))
                    continue
                self.commands.put((websocket, msg))
        except WebSocketDisconnect:
            pass
        finally:
            self._clients.discard(websocket)

    async def _camera_stream_endpoint(self) -> StreamingResponse:
        return StreamingResponse(
            self._mjpeg_stream(), media_type="multipart/x-mixed-replace; boundary=frame",
        )

    async def _mjpeg_stream(self):
        """One multipart/x-mixed-replace stream per connected client —
        plain <img src="/camera.mjpg"> in the web UI is all a client needs;
        no JS, no WebSocket. Polls the shared _latest_frame_jpeg slot (see
        publish_camera_frame()) rather than pushing on every sim tick — the
        sim's control rate (~50-200Hz) is far higher than any human needs
        to watch a preview at, and this decouples the stream's own pace
        from however often the sim thread actually captures a frame."""
        last_sent = None
        while True:
            await asyncio.sleep(0.08)  # ~12Hz — plenty for a live preview
            with self._camera_lock:
                frame = self._latest_frame_jpeg
            if frame is None or frame is last_sent:
                continue
            last_sent = frame
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: " + str(len(frame)).encode() + b"\r\n\r\n"
                + frame + b"\r\n"
            )

    async def _depth_camera_stream_endpoint(self) -> StreamingResponse:
        return StreamingResponse(
            self._mjpeg_depth_stream(), media_type="multipart/x-mixed-replace; boundary=frame",
        )

    async def _mjpeg_depth_stream(self):
        """Same multipart/x-mixed-replace pattern as _mjpeg_stream(), for
        the depth camera feed on /depth.mjpg."""
        last_sent = None
        while True:
            await asyncio.sleep(0.08)  # ~12Hz
            with self._depth_camera_lock:
                frame = self._latest_depth_frame_jpeg
            if frame is None or frame is last_sent:
                continue
            last_sent = frame
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: " + str(len(frame)).encode() + b"\r\n\r\n"
                + frame + b"\r\n"
            )

    def _send_threadsafe(self, websocket, payload: dict) -> None:
        if self._loop is None:
            return
        asyncio.run_coroutine_threadsafe(
            self._safe_send(websocket, json.dumps(payload)), self._loop,
        )

    @staticmethod
    async def _safe_send(websocket, text: str) -> None:
        try:
            await websocket.send_text(text)
        except Exception:  # noqa: BLE001 - client disconnected mid-send; nothing to do
            pass

    async def _broadcast_status_loop(self) -> None:
        while True:
            await asyncio.sleep(0.1)  # ~10 Hz
            with self._status_lock:
                status = dict(self._latest_status)
            if not status or not self._clients:
                continue
            payload = json.dumps({"method": "status", "result": status})
            for ws in list(self._clients):
                await self._safe_send(ws, payload)

    def serve_in_thread(self) -> None:
        """Starts uvicorn serving `self.app` on a background thread and
        blocks until the port is actually bound (or raises if it couldn't
        be) — the sim loop keeps running on the calling thread once this
        returns. uvicorn logs a bind failure (e.g. port already in use) but
        does not raise it back to the caller, so this polls `Server.started`
        with a timeout and treats "thread died without starting" or
        "timed out" as failure, rather than letting rugiar_driver.py print
        a false 'listening' message and silently drop every reply."""
        config = uvicorn.Config(self.app, host=self.host, port=self.port, log_level="warning")
        self._uvicorn_server = uvicorn.Server(config)

        async def _run_and_capture_loop():
            self._loop = asyncio.get_running_loop()
            await self._uvicorn_server.serve()

        def _run():
            asyncio.run(_run_and_capture_loop())

        self._thread = threading.Thread(target=_run, daemon=True, name="ControlServer")
        self._thread.start()

        for _ in range(250):  # ~5s
            if self._uvicorn_server.started:
                break
            if not self._thread.is_alive():
                raise RuntimeError(
                    f"ControlServer failed to bind ws://{self.host}:{self.port} "
                    f"(port likely already in use — see stderr above for uvicorn's error)"
                )
            self._thread.join(timeout=0.02)
        else:
            raise RuntimeError(f"ControlServer on port {self.port} did not start within 5s")

        # The broadcast loop is independent of any single connection; start
        # it once the server's event loop is confirmed running.
        asyncio.run_coroutine_threadsafe(self._broadcast_status_loop(), self._loop)
