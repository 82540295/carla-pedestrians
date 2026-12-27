"""Collect a rectified stereo run in CARLA, the input the dorsal path now needs.

The KBS frames were single-camera. The dorsal path reads metres from disparity, so the
frames have to come in pairs with a known baseline, on a route whose ground truth is
recorded in the same clock. This does exactly that and nothing else:

    python tools/collect_stereo.py --town Town03 --seconds 120 --out D:\\bilm_tip\\data\\frames\\stereo_Town03

Output layout, matching what the experiments expect:

    image_0/000000.png ...   left
    image_1/000000.png ...   right
    ground_truth.txt         x y z yaw per frame, camera frame, metres
    meta.txt                 town, baseline, fps, intrinsics, frame count

Both cameras sit on one rigid mount at +/- baseline/2, same rotation, so a pair is
rectified by construction and disparity maps to depth with f*baseline. The vehicle
drives on autopilot at a fixed speed; the run is synchronous at a fixed delta so the
20 Hz clock is exact and reproducible rather than wall-clock dependent.
"""
from __future__ import annotations

import argparse
import math
import queue
import sys
from pathlib import Path

import carla
import numpy as np

W, H = 640, 480
FOV = 90.0
BASELINE = 0.54          # metres between the two optical centres
FPS = 20.0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--town", default="Town03")
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--width", type=int, default=W)
    ap.add_argument("--height", type=int, default=H)
    ap.add_argument("--speed", type=float, default=8.0, help="m/s target speed")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    global W, H
    W, H = a.width, a.height
    out = Path(a.out)
    (out / "image_0").mkdir(parents=True, exist_ok=True)
    (out / "image_1").mkdir(parents=True, exist_ok=True)

    client = carla.Client(a.host, a.port)
    client.set_timeout(30.0)
    # Clear any synchronous state a previous run left behind: with synchronous_mode still
    # on, load_world waits for a tick that nobody sends and dies on the client timeout.
    try:
        cur = client.get_world()
        s0 = cur.get_settings()
        s0.synchronous_mode = False
        cur.apply_settings(s0)
        if cur.get_map().name.split("/")[-1] != a.town:
            world = client.load_world(a.town)
        else:
            world = cur
    except RuntimeError:
        world = client.load_world(a.town)
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 1.0 / FPS
    world.apply_settings(settings)
    tm = client.get_trafficmanager()
    tm.set_synchronous_mode(True)

    lib = world.get_blueprint_library()
    bp = next(b for b in lib.filter("vehicle.*")
              if b.id.startswith("vehicle.") and b.has_attribute("color"))
    spawn = world.get_map().get_spawn_points()[0]
    ego = world.spawn_actor(bp, spawn)
    ego.set_autopilot(True, tm.get_port())
    tm.set_desired_speed(ego, a.speed * 3.6)

    q0, q1, poses = queue.Queue(), queue.Queue(), []

    def grab(q):
        def cb(img):
            q.put(img)
        return cb

    cam_bp = world.get_blueprint_library().find("sensor.camera.rgb")
    cam_bp.set_attribute("image_size_x", str(W))
    cam_bp.set_attribute("image_size_y", str(H))
    cam_bp.set_attribute("fov", str(FOV))
    cam_bp.set_attribute("sensor_tick", "0")

    cams = []
    for side, q in ((-1, q0), (1, q1)):
        t = carla.Transform(carla.Location(y=side * BASELINE / 2.0))
        c = world.spawn_actor(cam_bp, t, attach_to=ego, attachment_type=carla.AttachmentType.Rigid)
        c.listen(grab(q))
        cams.append(c)

    total = int(round(a.seconds * FPS))
    written = 0
    try:
        for i in range(total):
            world.tick()
            im0, im1 = q0.get(), q1.get()
            im0.save_to_disk(str(out / "image_0" / f"{i:06d}.png"))
            im1.save_to_disk(str(out / "image_1" / f"{i:06d}.png"))
            tf = ego.get_transform()
            yaw = math.radians(tf.rotation.yaw)
            poses.append((tf.location.x, tf.location.y, tf.location.z, yaw))
            written += 1
            if i % 200 == 0:
                print(f"{i}/{total} {tf.location.x:.1f} {tf.location.y:.1f}", flush=True)
    finally:
        for c in cams:
            c.stop()
            c.destroy()
        ego.destroy()
        settings.synchronous_mode = False
        world.apply_settings(settings)

    np.savetxt(out / "ground_truth.txt", np.array(poses), fmt="%.6f")
    f = W / 2.0 / math.tan(math.radians(FOV) / 2.0)
    (out / "meta.txt").write_text(
        f"town {a.town}\nframes {written}\nfps {FPS}\nwidth {W}\nheight {H}\n"
        f"fov {FOV}\nfx {f:.4f}\nfy {f:.4f}\ncx {W/2:.1f}\ncy {H/2:.1f}\n"
        f"baseline {BASELINE}\nspeed_mps {a.speed}\n", encoding="utf-8")
    print({"frames": written, "out": str(out)})
    return 0


if __name__ == "__main__":
    sys.exit(main())