# main.py
# -*- coding: utf-8 -*-

import os
import sys
import csv
import math
import shutil
import pickle
import argparse
import subprocess
from dataclasses import dataclass, field
from hashlib import md5
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import numpy as np
import pretty_midi
import pygame
from pygame import gfxdraw
import yaml


# ---------------------------
# Config & helpers
# ---------------------------

def _expand(p: str) -> str:
    return os.path.expandvars(os.path.expanduser(p))

def _audio_md5(path: Path) -> str:
    with path.open("rb") as f:
        return md5(f.read()).hexdigest()

@dataclass
class PathsConfig:
    # Inputs
    audio_in: str = "tmp.mp3"
    some_root: str = r"E:\BaiduNetdiskDownload\some"
    some_ckpt: str = r"E:\BaiduNetdiskDownload\some\dpcda\0918_continuous128_clean_3spk\model_ckpt_steps_104000_simplified.ckpt"

    # Naming/layout
    work_prefix: str = "./workdir_"  # + md5(audio)
    stems_subdir: str = "stems"
    midi_name: str = "extracted.mid"
    video_name: str = "output.mp4"

    # Derived (set in finalize)
    work_dir: str = field(init=False)
    stems_dir: str = field(init=False)
    midi_out: str = field(init=False)
    video_out: str = field(init=False)
    some_py: str = field(init=False)
    some_infer: str = field(init=False)

    # Runtime audio alias
    vocals_wav_name: str = "vocal.wav"

    def finalize(self):
        audio = Path(_expand(self.audio_in))
        root = Path(_expand(self.some_root))
        ckpt = Path(_expand(self.some_ckpt))
        if not audio.exists():
            raise FileNotFoundError(f"audio_in not found: {audio}")
        if not root.exists():
            raise FileNotFoundError(f"some_root not found: {root}")
        if not ckpt.exists():
            raise FileNotFoundError(f"some_ckpt not found: {ckpt}")

        h = _audio_md5(audio)
        work_dir = Path(_expand(self.work_prefix + h)).resolve()
        self.work_dir = str(work_dir)
        self.stems_dir = str(work_dir / self.stems_subdir)
        self.midi_out = str(work_dir / self.midi_name)
        self.video_out = str(work_dir / self.video_name)
        self.some_py = str(root / "python" / "python.exe")
        self.some_infer = str(root / "infer.py")
        self.audio_in = str(audio.resolve())
        self.some_root = str(root.resolve())
        self.some_ckpt = str(ckpt.resolve())
        

    def path_vocals(self) -> str:
        return str(Path(self.work_dir) / self.vocals_wav_name)

@dataclass
class PhysicsConfig:
    plane_half_len: float = 0.05
    dt: float = 1/240.0
    camera_smooth_tau: float = 0.5
    follow_window: Tuple[float, float] = (2.0, 2.0)

@dataclass
class DemucsConfig:
    enabled: bool = True
    python_path: str = "demucs/Scripts/python"
    two_stems: str = "vocals"          # demucs --two-stems=...
    extra_args: List[str] = field(default_factory=list)

@dataclass
class SomeConfig:
    use_vocals_track: bool = True
    infer_args: List[str] = field(default_factory=list)

@dataclass
class InitGuessConfig:
    limit_N: int = 200
    init_v0: float = 1.0
    pitch_to_angle: Dict[str, float] = field(default_factory=lambda: {
        "min_pitch": 40, "max_pitch": 80, "min_angle": -45.0, "max_angle": 45.0
    })
    init_ttl: float = 3.0

@dataclass
class OptimizeConfig:
    iters: int = 200
    c: float = 0.6
    c_decay: float = 0.99
    lr: float = 0.2
    betas: Tuple[float, float] = (0.9, 0.999)
    adam_eps: float = 1e-8
    weight_decay: float = 1e-4
    patience: int = 25
    min_delta: float = 1e-4
    grad_tol: float = 1e-6
    ang_bounds: Tuple[float, float] = (-80.0, 80.0)
    use_all_collisions: bool = True
    seed: int = 432
    # scoring/spacing
    lambda_dist: float = 0.4
    eps_norm: float = 1e-3
    target_deg: float = 45.0

@dataclass
class RenderBGConfig:
    mode: str = "grid"                 # "grid" or "none"
    grid_step: float = 0.5
    major_every: int = 1
    minor_px: int = 1
    major_px: int = 2
    color_minor: Tuple[int,int,int] = (28,32,44)
    color_major: Tuple[int,int,int] = (44,54,72)

@dataclass
class RenderConfig:
    fps: int = 70
    size: Tuple[int,int] = (900, 900)
    world_bounds: Tuple[float,float,float,float] = (-10,10,-10,10)
    follow: bool = True
    trail_seconds: float = 2.0
    record: bool = False
    tmp_dir: str = "frames"
    plane_width: int = 5
    play_audio: bool = True
    ball_radius_px: int = 6
    alpha_alive: int = 90
    alpha_dead: int = 10
    fade_min_factor: float = 0.3      # remaining alpha floor for alive planes
    path_color: Tuple[int,int,int] = (80,160,255)
    plane_color: Tuple[int,int,int] = (200,200,255)
    plane_glow_color: Tuple[int,int,int] = (180,180,255)
    # hud_color: Tuple[int,int,int] = (220,220,230)
    bg: RenderBGConfig = field(default_factory=RenderBGConfig)

@dataclass
class NumericConfig:
    eps_time: float = 1e-9
    eps_parallel: float = 1e-12
    eps_den: float = 1e-18
    eps_graze: float = 1e-3
    eps_push: float = 1e-6
    max_bounce_per_step: int = 8
    # clipping / normalization
    cos_clip: float = 1.0

@dataclass
class StaticAnalysisConfig:
    tol_speed: float = 1e-6
    tol_graze: float = 1e-3
    tol_loops: float = 2e-3

@dataclass
class Config:
    paths: PathsConfig = field(default_factory=PathsConfig)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    demucs: DemucsConfig = field(default_factory=DemucsConfig)
    some: SomeConfig = field(default_factory=SomeConfig)
    init_guess: InitGuessConfig = field(default_factory=InitGuessConfig)
    optimize: OptimizeConfig = field(default_factory=OptimizeConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    numeric: NumericConfig = field(default_factory=NumericConfig)
    static: StaticAnalysisConfig = field(default_factory=StaticAnalysisConfig)

    @staticmethod
    def from_yaml(path: str) -> "Config":
        def merge(dc, src):
            for k, v in (src or {}).items():
                if hasattr(dc, k):
                    cur = getattr(dc, k)
                    if hasattr(cur, "__dataclass_fields__") and isinstance(v, dict):
                        merge(cur, v)
                    else:
                        setattr(dc, k, v)
            return dc

        cfg = Config()
        if path and Path(path).exists():
            with open(path, "r", encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}
            merge(cfg, raw)
        # finalize path derivations
        cfg.paths.finalize()
        cfg.optimize.eps_norm = float(cfg.optimize.eps_norm)
        cfg.optimize.adam_eps = float(cfg.optimize.adam_eps)
        cfg.optimize.min_delta = float(cfg.optimize.min_delta)
        cfg.optimize.lr = float(cfg.optimize.lr)
        cfg.optimize.c = float(cfg.optimize.c)
        cfg.optimize.c_decay = float(cfg.optimize.c_decay)
        cfg.optimize.lambda_dist = float(cfg.optimize.lambda_dist)
        cfg.optimize.target_deg = float(cfg.optimize.target_deg)
        cfg.optimize.weight_decay = float(cfg.optimize.weight_decay)
        cfg.optimize.grad_tol = float(cfg.optimize.grad_tol)
        cfg.physics.dt = float(cfg.physics.dt)
        cfg.physics.plane_half_len = float(cfg.physics.plane_half_len)
        cfg.physics.camera_smooth_tau = float(cfg.physics.camera_smooth_tau)

        if cfg.render.record and cfg.render.play_audio:
            print("[Render] 录制模式下，实时音频和画面不同步，强制关闭音频播放。")
            cfg.render.play_audio = False
        return cfg


# ---------------------------
# Utilities
# ---------------------------

def run_cmd(cmd: List[str], cwd: Optional[str] = None) -> str:
    print("[CMD]", " ".join(cmd))
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr, file=sys.stderr)
        raise RuntimeError(f"Command failed: {cmd}")
    return r.stdout

# Cohen–Sutherland helpers
INSIDE, LEFT, RIGHT, BOTTOM, TOP = 0, 1, 2, 4, 8

def _cs_code(x, y, xmin, xmax, ymin, ymax):
    c = INSIDE
    if x < xmin: c |= LEFT
    elif x > xmax: c |= RIGHT
    if y < ymin: c |= BOTTOM
    elif y > ymax: c |= TOP
    return c

def seg_intersects_rect(ax, ay, bx, by, xmin, xmax, ymin, ymax) -> bool:
    c1 = _cs_code(ax, ay, xmin, xmax, ymin, ymax)
    c2 = _cs_code(bx, by, xmin, xmax, ymin, ymax)
    while True:
        if not (c1 | c2):
            return True
        if c1 & c2:
            return False
        c_out = c1 or c2
        if c_out & TOP:
            x = ax + (bx-ax) * (ymax - ay) / ((by - ay) + 1e-12)
            y = ymax
        elif c_out & BOTTOM:
            x = ax + (bx-ax) * (ymin - ay) / ((by - ay) + 1e-12)
            y = ymin
        elif c_out & RIGHT:
            y = ay + (by-ay) * (xmax - ax) / ((bx - ax) + 1e-12)
            x = xmax
        else:
            y = ay + (by-ay) * (xmin - ax) / ((bx - ax) + 1e-12)
            x = xmin
        if c_out == c1:
            ax, ay = x, y
            c1 = _cs_code(ax, ay, xmin, xmax, ymin, ymax)
        else:
            bx, by = x, y
            c2 = _cs_code(bx, by, xmin, xmax, ymin, ymax)


def rect_from_center(center: np.ndarray, win_size: Tuple[float,float]):
    hw, hh = win_size[0]*0.5, win_size[1]*0.5
    return (center[0]-hw, center[0]+hw, center[1]-hh, center[1]+hh)


# ---------------------------
# Audio/MIDI I/O
# ---------------------------

def separate_vocals(cfg: Config, input_audio: str, out_dir: str) -> Tuple[str, str]:
    """
    Use Demucs to split vocals and accompaniment. Returns (vocals_wav, accomp_wav).
    """
    if not cfg.demucs.enabled:
        os.makedirs(out_dir, exist_ok=True)
        # Fallback: no separation; duplicate input as "vocals"
        fake_vocals = Path(out_dir) / "fake_vocals.wav"
        if not fake_vocals.exists():
            shutil.copy(input_audio, fake_vocals)
        return str(fake_vocals), input_audio

    os.makedirs(out_dir, exist_ok=True)

    cmd = [cfg.demucs.python_path, "-m", "demucs", f"--two-stems={cfg.demucs.two_stems}", "-o", out_dir] + cfg.demucs.extra_args + [input_audio]
    run_cmd(cmd)
    base = os.path.splitext(os.path.basename(input_audio))[0]
    stem_root = os.path.join(out_dir, "htdemucs", base)
    vocals = os.path.join(stem_root, "vocals.wav")
    other = os.path.join(stem_root, "no_vocals.wav")
    if not os.path.exists(other):
        other = os.path.join(stem_root, "accompaniment.wav")
    return vocals, other

def some_extract_midi(cfg: Config, wav_path: str, midi_out: str):
    """
    Call SOME's infer.py to export MIDI.
    """
    wav_path = os.path.abspath(wav_path)
    cmd = [cfg.paths.some_py, cfg.paths.some_infer, "--model", cfg.paths.some_ckpt, "--wav", wav_path] + cfg.some.infer_args
    run_cmd(cmd, cwd=cfg.paths.some_root)

    # Guess output
    guess = os.path.splitext(wav_path)[0] + ".mid"
    if not os.path.exists(guess):
        # Search near SOME_ROOT for a recent .mid
        found = None
        for root, _, files in os.walk(cfg.paths.some_root):
            for f in files:
                if f.lower().endswith(".mid"):
                    fp = os.path.join(root, f)
                    try:
                        if abs(os.path.getmtime(fp) - os.path.getmtime(wav_path)) < 300:
                            found = fp
                    except Exception:
                        pass
        if not found:
            raise FileNotFoundError("未能找到 SOME 生成的 MIDI")
        os.replace(found, midi_out)
    else:
        os.replace(guess, midi_out)
    print("[SOME] MIDI =>", midi_out)

def load_notes(midi_path: str, min_velocity: int = 1) -> List[Tuple[float,int,int,float]]:
    """
    Returns [(t_on, pitch, velocity, duration_sec), ...] for NoteOn events.
    """
    pm = pretty_midi.PrettyMIDI(midi_path)
    events = []
    for inst in pm.instruments:
        for n in inst.notes:
            if n.velocity >= min_velocity:
                events.append((n.start, n.pitch, n.velocity, n.end - n.start))
    events.sort(key=lambda x: x[0])
    return events


# ---------------------------
# Physics & simulation
# ---------------------------

@dataclass
class Plane:
    pos: np.ndarray
    angle: float
    t_birth: float
    ttl: float
    half_len: float

    def normal(self) -> np.ndarray:
        theta = math.radians(self.angle + 90.0)
        return np.array([math.cos(theta), math.sin(theta)], dtype=float)

    def tangent(self) -> np.ndarray:
        th = math.radians(self.angle)
        return np.array([math.cos(th), math.sin(th)], dtype=float)

    def alive(self, t: float) -> bool:
        return (t - self.t_birth) <= self.ttl

    def signed_dist(self, x: np.ndarray) -> float:
        n = self.normal()
        return float(np.dot(x - self.pos, n))

    def endpoints(self) -> Tuple[np.ndarray, np.ndarray]:
        tdir = self.tangent()
        a = self.pos - self.half_len * tdir
        b = self.pos + self.half_len * tdir
        return a, b

def reflect(v: np.ndarray, n: np.ndarray) -> np.ndarray:
    n = n / (np.linalg.norm(n) + 1e-12)
    return v - 2.0 * np.dot(v, n) * n

@dataclass
class BounceLog:
    t: float
    with_note: bool
    plane_idx: int
    plane_angle: float
    v_in_x: float; v_in_y: float
    v_out_x: float; v_out_y: float
    speed_in: float; speed_out: float
    n_x: float; n_y: float
    d0: float; d1: float
    s_hit: float
    grazed: bool

class Scene:
    def __init__(self, v0: float, physics: PhysicsConfig, numeric: NumericConfig, max_time: float):
        self.dt = physics.dt
        self.max_time = max_time
        self.physics = physics
        self.numeric = numeric
        self.reset(v0)

    def reset(self, v0: float):
        self.t = 0.0
        self.x = np.array([0.0, 0.0], dtype=float)
        self.v = np.array([v0, 0.0], dtype=float)
        self.planes: List[Plane] = []
        self.path = [self.x.copy()]
        self.t_list = [0.0]
        self.collisions: List[Tuple[float, bool, int]] = []
        self.bounce_logs: List[BounceLog] = []

    def step(self):
        t_remain = self.dt
        bounces = 0
        eps_time = self.numeric.eps_time
        eps_parallel = self.numeric.eps_parallel
        eps_den = self.numeric.eps_den
        eps_push = self.numeric.eps_push
        max_bounce = self.numeric.max_bounce_per_step

        while t_remain > eps_time and bounces < max_bounce:
            hit_i = None
            s_best = 1.0
            d0_best = 0.0
            d1_best = 0.0
            n_best = None

            for i, p in enumerate(self.planes):
                if not p.alive(self.t):
                    continue
                n = p.normal()
                vn = float(np.dot(self.v, n))
                if vn >= -eps_parallel:
                    continue

                d0 = float(p.signed_dist(self.x))
                d1 = d0 + vn * t_remain
                if d0 * d1 > 0.0:
                    continue
                denom = (d0 - d1)
                if abs(denom) < eps_den:
                    continue
                s = d0 / denom
                if s < -eps_time or s > 1.0 + eps_time:
                    continue

                s_clamped = max(0.0, min(1.0, s))
                dt_hit_tmp = s_clamped * t_remain
                x_hit = self.x + self.v * dt_hit_tmp

                tdir = p.tangent()
                proj = float(np.dot(x_hit - p.pos, tdir))
                if abs(proj) > (p.half_len + 1e-6):
                    continue

                if s_clamped < s_best:
                    s_best = s_clamped
                    hit_i = i
                    d0_best, d1_best = d0, d1
                    n_best = n

            if hit_i is None:
                self.x = self.x + self.v * t_remain
                self.t = self.t + t_remain
                t_remain = 0.0
                break

            dt_hit = s_best * t_remain
            self.x = self.x + self.v * dt_hit
            self.t = self.t + dt_hit

            v_in = self.v.copy()
            speed_in = float(np.linalg.norm(v_in))
            n = n_best / (np.linalg.norm(n_best) + 1e-12)

            self.v = reflect(self.v, n)
            speed_out = float(np.linalg.norm(self.v))

            self.x = self.x + self.v * eps_push
            bounces += 1

            grazed = abs(np.dot(v_in, n)) < self.numeric.eps_graze
            self.bounce_logs.append(BounceLog(
                t=self.t, with_note=False, plane_idx=hit_i, plane_angle=float(self.planes[hit_i].angle),
                v_in_x=float(v_in[0]), v_in_y=float(v_in[1]),
                v_out_x=float(self.v[0]), v_out_y=float(self.v[1]),
                speed_in=speed_in, speed_out=speed_out,
                n_x=float(n[0]), n_y=float(n[1]),
                d0=float(d0_best), d1=float(d1_best), s_hit=float(s_best), grazed=bool(grazed)
            ))

            t_remain = t_remain - dt_hit

        self.path.append(self.x.copy())
        self.t_list.append(self.t)

    def add_note_plane(self, angle_deg: float, ttl: float):
        p = Plane(self.x.copy(), angle_deg, self.t, ttl, self.physics.plane_half_len)
        self.planes.append(p)
        n = p.normal()
        v_in = self.v.copy()
        speed_in = float(np.linalg.norm(v_in))
        self.v = reflect(self.v, n)
        speed_out = float(np.linalg.norm(self.v))
        self.x = self.x + self.v * self.numeric.eps_push
        grazed = abs(np.dot(v_in, n/ (np.linalg.norm(n) + 1e-12))) < self.numeric.eps_graze
        self.collisions.append((self.t, True, len(self.planes)-1))
        self.bounce_logs.append(BounceLog(
            t=self.t, with_note=True, plane_idx=len(self.planes)-1, plane_angle=float(angle_deg),
            v_in_x=float(v_in[0]), v_in_y=float(v_in[1]),
            v_out_x=float(self.v[0]), v_out_y=float(self.v[1]),
            speed_in=speed_in, speed_out=speed_out,
            n_x=float(n[0]), n_y=float(n[1]),
            d0=0.0, d1=0.0, s_hit=0.0, grazed=bool(grazed)
        ))

    def run(self, note_schedule: List[Tuple[float, float, float]]):
        """
        note_schedule: [(t_on, angle_deg, ttl), ...] sorted by time.
        """
        self.collisions.clear()
        ni = 0
        while self.t < self.max_time:
            if ni < len(note_schedule) and self.t >= note_schedule[ni][0]:
                _, ang, ttl = note_schedule[ni]
                self.add_note_plane(ang, ttl)
                ni += 1
            self.step()


# ---------------------------
# Scoring & optimization
# ---------------------------

def extract_thetas(scene: Scene, use_all_collisions: bool = True) -> np.ndarray:
    thetas = []
    for b in scene.bounce_logs:
        if (not use_all_collisions) and (not b.with_note):
            continue
        v = np.array([b.v_in_x, b.v_in_y], dtype=float)
        n = np.array([b.n_x,   b.n_y  ], dtype=float)
        denom = (np.linalg.norm(v) * np.linalg.norm(n)) + 1e-12
        cos_phi = - float(np.dot(v, n)) / denom
        cos_phi = max(-1.0, min(1.0, cos_phi))
        phi = math.degrees(math.acos(cos_phi))
        phi = max(0.0, min(90.0, phi))
        thetas.append(phi)
    return np.array(thetas, dtype=float)

def extract_plane_positions(scene: Scene, use_all_planes: bool = True) -> np.ndarray:
    ps = []
    if use_all_planes:
        for p in scene.planes:
            ps.append([float(p.pos[0]), float(p.pos[1])])
            # if p.alive(scene.t):
    else:
        for (t, with_note, idx) in scene.collisions:
            if with_note:
                pp = scene.planes[idx].pos
                ps.append([float(pp[0]), float(pp[1])])
    return np.array(ps, dtype=float)

def distance_penalty_and_grad(P: np.ndarray,
                              eps_dist: float,
                              smooth_abs: bool = False,
                              smooth_delta: float = 1e-6) -> tuple[float, np.ndarray]:
    N = len(P)
    if N < 2:
        return 0.0, np.zeros_like(P)

    K = N * (N - 1) // 2
    G = np.zeros_like(P, dtype=float)
    phi_sum = 0.0

    for i in range(N):
        xi, yi = P[i]
        for j in range(i + 1, N):
            xj, yj = P[j]
            dx = xi - xj
            dy = yi - yj
            if smooth_abs:
                ax = math.sqrt(dx*dx + smooth_delta)
                ay = math.sqrt(dy*dy + smooth_delta)
                d = ax + ay + eps_dist
                ddx = dx / ax if ax > 0 else 0.0
                ddy = dy / ay if ay > 0 else 0.0
            else:
                ax = abs(dx); ay = abs(dy)
                d = ax + ay + eps_dist
                ddx = 1.0 if dx > 0 else (-1.0 if dx < 0 else 0.0)
                ddy = 1.0 if dy > 0 else (-1.0 if dy < 0 else 0.0)

            inv = 1.0 / d
            phi_sum += inv
            c = inv * inv
            G[i, 0] += -(ddx) * c / K
            G[i, 1] += -(ddy) * c / K
            G[j, 0] += (ddx) * c / K
            G[j, 1] += (ddy) * c / K

    phi = phi_sum / K
    return float(phi), G

def score_theta(thetas: np.ndarray, target_deg: float) -> float:
    if thetas.size == 0:
        return 0.0
    n = float(len(thetas))
    T = float(target_deg)
    mse_norm = np.mean(((thetas - T) / T) ** 2)
    score = 1.0 - float(np.clip(mse_norm, 0.0, 1.0))
    return score

def score_combo_and_grads(scene: Scene,
                          target_deg: float,
                          eps_norm: float,
                          lambda_dist: float,
                          use_all_collisions: bool) -> tuple[float, float, float]:
    thetas = extract_thetas(scene, use_all_collisions)
    S_theta = score_theta(thetas, target_deg=target_deg)
    P = extract_plane_positions(scene, use_all_planes=True)
    phi, g_pos = distance_penalty_and_grad(P, eps_dist=eps_norm, smooth_abs=True)
    S_total = S_theta - lambda_dist * (phi)
    return float(S_total), S_theta, phi

def build_schedule(notes, angles, ttls):
    return [(t, angles[i], ttls[i]) for i,(t,_,_,_) in enumerate(notes)]

def optimize_angles_vjp(cfg: Config,
                        notes,
                        sim_time: float,
                        init_angles: np.ndarray,
                        ttl_fixed: np.ndarray,
                        v0_fixed: float,postfix:str):
    """
    SPSA-like VJP estimator with Adam, combining angle-target term and spacing penalty.
    """

    ckptFile = cfg.paths.work_dir+"/checkpoint_"+postfix+".pkl"
    if os.path.exists(ckptFile):
        with open(ckptFile, "rb") as f:
            data = pickle.load(f)
        init_angles = data.get("angle")
        start0 = data.get("start0")
        print(f"[VJP-Adam] Loaded checkpoint: start at {start0}")
    else:
        start0 = 0

    opt = cfg.optimize
    pos_tol         = float(getattr(opt, "hess_pos_tol", 1e-4))   # 认为正定的阈值
    neg_tol         = float(getattr(opt, "hess_neg_tol", 1e-4))   # 认为存在负曲率的阈值
    hess_M          = int(getattr(opt, "hess_M", 3))              # 2SPSA 外层次数
    hess_R          = int(getattr(opt, "hess_R", 2))              # 一阶 SPSA 平均次数
    hess_c1         = float(getattr(opt, "hess_c1", max(1e-3, 0.5*opt.c)))  # 内层扰动
    hess_c2         = float(getattr(opt, "hess_c2", max(2e-3, 1.0*opt.c)))  # 外层扰动
    newton_mu       = float(getattr(opt, "newton_mu", 1e-2))      # 阻尼 (LM)
    newton_max_step = float(getattr(opt, "newton_max_step", 5.0)) # 牛顿步最大范数（度）
    escape_alpha    = float(getattr(opt, "escape_alpha", 2.0))    # 逃逸步步长（度）
    rng = np.random.default_rng(opt.seed)
    ang = np.clip(np.array(init_angles, dtype=float), *opt.ang_bounds)
    N = len(ang)
    lr_vec = (np.ones(N) * float(opt.lr))
    c0 = float(opt.c)

    b1, b2 = opt.betas
    m = np.zeros(N, dtype=float)
    v = np.zeros(N, dtype=float)
    t_adam = 0

    def run_with_angles(angles_deg: np.ndarray):
        scene = Scene(v0=v0_fixed, physics=cfg.physics, numeric=cfg.numeric, max_time=sim_time)
        schedule = build_schedule(notes[:len(angles_deg)], angles_deg, ttl_fixed)
        scene.run(schedule)
        return scene
    
    # 用于 Hessian 的纯函数接口：给角度 -> 得分
    def score_at(angles_deg: np.ndarray) -> float:
        scene = run_with_angles(angles_deg)
        return total_score(scene, opt.lambda_dist)

    # 数值 Hessian（中心差分），会在角度边界内裁剪
    def grad_spsa(f, x, c, R):
        """一阶 SPSA 梯度估计，平均 R 次降噪。"""
        x = np.asarray(x, dtype=float)
        g = np.zeros_like(x)
        for _ in range(R):
            Delta = rng.choice([-1.0, 1.0], size=x.shape)
            xp = np.clip(x + c*Delta, *opt.ang_bounds)
            xm = np.clip(x - c*Delta, *opt.ang_bounds)
            fp = f(xp); fm = f(xm)
            g += ((fp - fm) / (2.0*c)) * (1.0 / Delta)  # Δ^{-1} = Δ (因±1)
        return g / R

    def hessian_2spsa(f, x, c1, c2, M, R):
        """2SPSA 粗略 Hessian：外层 M 次；内层一阶 SPSA 平均 R 次。"""
        x = np.asarray(x, dtype=float)
        Nloc = x.size
        H = np.zeros((Nloc, Nloc), dtype=float)
        for _ in range(M):
            Delta = rng.choice([-1.0, 1.0], size=Nloc)
            x_plus  = np.clip(x + c2*Delta, *opt.ang_bounds)
            x_minus = np.clip(x - c2*Delta, *opt.ang_bounds)
            g_plus  = grad_spsa(f, x_plus,  c1, R)
            g_minus = grad_spsa(f, x_minus, c1, R)
            q = (g_plus - g_minus) / (2.0 * c2)   # 近似 H Δ
            H_sample = 0.5 * (np.outer(q, Delta) + np.outer(Delta, q))  # 对称化
            H += H_sample
        return H / M

    best_ang = ang.copy()
    best_score = -np.inf
    no_improve = 0
    c = opt.c
    saveat=0
    
    recent = []
    err_at = []

    for k in range(start0,opt.iters):
        lam = opt.lambda_dist
        delta = rng.choice([-1.0, 1.0], size=N)
        ang_p = np.clip(ang + c * delta, *opt.ang_bounds)
        ang_m = np.clip(ang - c * delta, *opt.ang_bounds)

        scene_p = run_with_angles(ang_p)
        scene_m = run_with_angles(ang_m)

        def total_score(scene, lam):
            S_tot, _, _ = score_combo_and_grads(
                scene, target_deg=opt.target_deg,
                eps_norm=opt.eps_norm, lambda_dist=lam,
                use_all_collisions=opt.use_all_collisions
            )
            return S_tot

        S_p = total_score(scene_p, lam)
        S_m = total_score(scene_m, lam)

        g_est = (S_p - S_m) / (2.0 * c) * delta


        if opt.weight_decay > 0:
            g_est = g_est - opt.weight_decay * ang

        if np.linalg.norm(g_est) < opt.grad_tol:
            print(f"[VJP-Adam] stop by grad_tol at iter={k}")
            break

        t_adam += 1
        m = b1 * m + (1 - b1) * g_est
        v = b2 * v + (1 - b2) * (g_est ** 2)
        m_hat = m / (1 - (b1 ** t_adam))
        v_hat = v / (1 - (b2 ** t_adam))
        step = lr_vec * (m_hat / (np.sqrt(v_hat) + opt.adam_eps))

        ang_new = np.clip(ang + step, *opt.ang_bounds)

        scene_new = run_with_angles(ang_new)
        S_new, theta_new, phi_new = score_combo_and_grads(
            scene_new, target_deg=opt.target_deg,
            eps_norm=opt.eps_norm, lambda_dist=lam,
            use_all_collisions=opt.use_all_collisions
        )

        ang = ang_new
        
        gnorm = float(np.linalg.norm(g_est))

        if gnorm < 0.1 or abs(S_new - best_score)/abs(best_score) >= 1:
            if abs(S_new - best_score)/abs(best_score) >= 1:
                err_at.append(k)
                tmp = np.array(err_at)
                if tmp.size >= 5 and np.all(tmp[:5]>k-10):
                    print(f"[VJP-Adam] Too many hessian, try restart.")
                    no_improve = opt.patience + 1
                    recent = [-np.inf]
            recent = []
            H = hessian_2spsa(score_at, best_ang, c1=hess_c1, c2=hess_c2, M=hess_M, R=hess_R)
            Hs = 0.5*(H + H.T)  # 数值对称化更稳
            # 2) 光谱分析
            eigvals, eigvecs = np.linalg.eigh(Hs)
            ev_min, ev_max = float(eigvals.min()), float(eigvals.max())
            print(f"[VJP-Adam][2SPSA] eigs: min={ev_min:.3e}, max={ev_max:.3e}")

            # 工具：评估并尝试接受候选点
            def try_accept(x_candidate, S_current):
                x_candidate = np.clip(x_candidate, *opt.ang_bounds)
                scene_cand = run_with_angles(x_candidate)
                S_cand = total_score(scene_cand, opt.lambda_dist)
                accept = (S_cand > S_current + opt.min_delta)
                return accept, S_cand, x_candidate

            did_second_order = False

            # 3) 正定 -> 阻尼牛顿步
            if ev_min > pos_tol:
                H_reg = Hs + newton_mu*np.eye(N)
                try:
                    p = -np.linalg.solve(H_reg, g_est)  # 牛顿方向
                except np.linalg.LinAlgError:
                    # 退化时再加大阻尼
                    H_reg = Hs + (10.0*newton_mu)*np.eye(N)
                    p = -np.linalg.solve(H_reg, g_est)

                # 步长裁剪，避免跨越太大
                p_norm = float(np.linalg.norm(p))
                if p_norm > newton_max_step:
                    p = p * (newton_max_step / p_norm)

                ang_try = ang + p
                ok, S_try, x_try = try_accept(ang_try, S_new)
                if ok:
                    ang = x_try
                    S_new = S_try
                    print(f"[VJP-Adam] +Damped-Newton accepted: Δ={np.linalg.norm(p):.3f}, S={S_new:.3f}")
                    did_second_order = True
                else:
                    print("[VJP-Adam] Damped-Newton rejected (no improvement).")

            # 4) 负曲率 -> 逃逸步（只在没走成牛顿或牛顿未提升时尝试）
            if (ev_min < -neg_tol) and (not did_second_order):
                vmin = eigvecs[:, 0]  # 最小特征值方向
                # 两侧各试一步，取更优
                cand1 = ang + escape_alpha * vmin
                cand2 = ang - escape_alpha * vmin
                ok1, S1, x1 = try_accept(cand1, S_new)
                ok2, S2, x2 = try_accept(cand2, S_new)

                if ok1 or ok2:
                    if ok1 and (not ok2 or S1 >= S2):
                        ang, S_new = x1, S1
                        print(f"[VJP-Adam] +Escape ( +v_min ) accepted: S={S_new:.3f}")
                    else:
                        ang, S_new = x2, S2
                        print(f"[VJP-Adam] +Escape ( -v_min ) accepted: S={S_new:.3f}")
                else:
                    print("[VJP-Adam] Escape step rejected (no improvement).")


        if S_new > best_score + opt.min_delta:
            best_score = S_new
            best_ang = ang.copy()
            saveat+=1
            no_improve = 0
            if saveat%10==0:
                # print(f"[VJP-Adam] Saving checkpoint: {ckptFile}")
                with open(ckptFile, "wb") as f:
                    pickle.dump({"angle": best_ang, "start0": k+1}, f)
        else:
            no_improve += 1

        recent.append(S_new)
        while len(recent)>15:
            recent.pop(0)
        tmp = np.array(recent)
        if np.average(tmp[1:]-tmp[:1])<0 and no_improve >= opt.patience and abs(S_new-best_score)/abs(best_score) > 0.5:
        # if no_improve >= opt.patience:
            ang = best_ang + rng.normal(0, 2.0, size=N)   # 2 的局部抖动
            ang = np.clip(ang, *opt.ang_bounds)
            # 重置优化器状态与探索半径
            m[:] = 0; v[:] = 0; t_adam = 0
            c = c0
            no_improve = 0
            recent = []
            print(f"[VJP-Adam] restart around best at iter={k}, score={best_score:.3f}")
            continue

        # if no_improve >= opt.patience:
        #     print(f"[VJP-Adam] early stop by patience at iter={k}, best={best_score:.6f}")
        #     break

        c0 = opt.c
        gamma = 0.101
        c = c0 / ((k+1)**gamma)

       
        print(f"[Iter {k+1}] S_new={S_new:.3f} the={theta_new:.3f} phi={phi_new:.3f} |g|={np.linalg.norm(g_est):.3f} best={best_score:.3f}")

    with open(ckptFile, "wb") as f:
        print("dumped")
        pickle.dump({"angle": best_ang, "start0": opt.iters}, f)
    return {"score": float(best_score), "v0": float(v0_fixed), "ang": best_ang, "ttl": ttl_fixed}


# ---------------------------
# Rendering
# ---------------------------

def dump_bounce_logs(path, logs: List[BounceLog]):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t","with_note","plane_idx","plane_angle","v_in_x","v_in_y","v_out_x","v_out_y",
                    "speed_in","speed_out","n_x","n_y","d0","d1","s_hit","grazed"])
        for b in logs:
            w.writerow([b.t,b.with_note,b.plane_idx,b.plane_angle,b.v_in_x,b.v_in_y,b.v_out_x,b.v_out_y,
                        b.speed_in,b.speed_out,b.n_x,b.n_y,b.d0,b.d1,b.s_hit,b.grazed])

def render_pygame(cfg: Config,
                  scene: Scene,
                  planes: List[Plane],
                  audio_path: str,
                  out_path: Optional[str] = None):
    """
    Real-time render with pygame; optional audio playback; optional frame recording to compose video (no audio).
    """
    r = cfg.render
    phys = cfg.physics
    os.makedirs(cfg.paths.work_dir, exist_ok=True)

    pygame.init()

    audio_enabled = False
    if r.play_audio:
        try:
            pygame.mixer.init()
            pygame.mixer.music.load(audio_path)
            pygame.mixer.music.play(loops=0)
            audio_enabled = True
        except Exception as e:
            print("[Audio] 播放失败，改为静音渲染：", e)

    W, H = r.size
    screen = pygame.display.set_mode((W, H), 0, vsync=0)  # 或 vsync=1 显示器同步

    pygame.display.set_caption("Music Ball - pygame")
    clock = pygame.time.Clock()

    xmin, xmax, ymin, ymax = r.world_bounds

    def world_to_screen(xy: np.ndarray):
        sx = int((xy[0]-xmin)/(xmax-xmin)*W)
        sy = int(H - (xy[1]-ymin)/(ymax-ymin)*H)
        return sx, sy

    xs = np.array(scene.path)
    Ts = len(xs)
    cam_center = xs[0].copy()
    t_prev = 0.0
    step = max(1, int(1/(r.fps*scene.dt)))
    frames = int(math.ceil(Ts/step))
    
    start_ms = pygame.time.get_ticks()
    music_start_delay = 0.0  # 如需，可测一次校正

    def pick_index_by_time(t_play: float):
        # 基于时间直接算索引，避免 step/kvis 误差累积
        i = int(t_play / scene.dt)
        return max(0, min(Ts-1, i))

    def plane_endpoints(p: Plane) -> Tuple[np.ndarray, np.ndarray]:
        th = math.radians(p.angle)
        tdir = np.array([math.cos(th), math.sin(th)], dtype=float)
        a = p.pos - phys.plane_half_len*tdir
        b = p.pos + phys.plane_half_len*tdir
        return a, b

    plane_ab = [plane_endpoints(p) for p in planes]

    if r.record:
        tmp_dir = Path(cfg.paths.work_dir) / r.tmp_dir
        tmp_dir.mkdir(parents=True, exist_ok=True)
        for f in os.listdir(tmp_dir):
            try:
                os.remove(os.path.join(tmp_dir, f))
            except Exception:
                pass
    paused = False
    kvis = 0
    running = True
    if audio_enabled and r.record:
        print("[Render] 录制模式下，实时音频和画面不同步。")

    while running and kvis < frames:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                    if audio_enabled:
                        if paused: pygame.mixer.music.pause()
                        else: pygame.mixer.music.unpause()

        if paused:
            clock.tick(r.fps)
            continue

        
        if r.record:
            # 离线渲染：严格按固定时间步进
            t_play = kvis / r.fps
            i = pick_index_by_time(t_play)
        elif audio_enabled:
            # 实时：以音频为主时钟（可加启动偏移）
            t_audio = pygame.mixer.music.get_pos() / 1000.0
            if t_audio < 0: t_audio = 0.0
            t_play = t_audio + music_start_delay
            i = pick_index_by_time(t_play)
        else:
            # 实时：以墙钟为时钟
            now_ms = pygame.time.get_ticks()
            t_play = (now_ms - start_ms) / 1000.0
            i = pick_index_by_time(t_play)



        t_now = scene.t_list[i]
        ball_pos = xs[i]

        if r.follow:
            dt_world = max(0.0, t_now - t_prev)
            if phys.camera_smooth_tau <= cfg.numeric.eps_time:
                alpha = 1.0
            else:
                alpha = 1.0 - math.exp(-dt_world / phys.camera_smooth_tau)
                alpha = max(0.0, min(1.0, alpha))
            cam_center = cam_center + alpha * (ball_pos - cam_center)
            xmin, xmax, ymin, ymax = rect_from_center(cam_center, phys.follow_window)
        else:
            xmin, xmax, ymin, ymax = r.world_bounds

        # Background
        if r.bg.mode == "grid":
            screen.fill((31,31,31))
            # vertical lines
            x0 = math.floor(xmin / r.bg.grid_step) * r.bg.grid_step
            kk = 0
            while x0 + kk*r.bg.grid_step <= xmax:
                xw = x0 + kk*r.bg.grid_step
                p0 = world_to_screen(np.array([xw, ymin]))
                p1 = world_to_screen(np.array([xw, ymax]))
                is_major = (int(round(xw / r.bg.grid_step)) % r.bg.major_every) == 0
                w = r.bg.major_px if is_major else r.bg.minor_px
                c = r.bg.color_major if is_major else r.bg.color_minor
                pygame.draw.line(screen, c, p0, p1, w)
                kk += 1
            # horizontal lines
            y0 = math.floor(ymin / r.bg.grid_step) * r.bg.grid_step
            mm = 0
            while y0 + mm*r.bg.grid_step <= ymax:
                yw = y0 + mm*r.bg.grid_step
                p0 = world_to_screen(np.array([xmin, yw]))
                p1 = world_to_screen(np.array([xmax, yw]))
                is_major = (int(round(yw / r.bg.grid_step)) % r.bg.major_every) == 0
                w = r.bg.major_px if is_major else r.bg.minor_px
                c = r.bg.color_major if is_major else r.bg.color_minor
                pygame.draw.line(screen, c, p0, p1, w)
                mm += 1
        else:
            screen.fill((12,12,16))

        # Path trail
        if r.trail_seconds and r.trail_seconds > 0:
            t_cut = scene.t_list[i] - r.trail_seconds
            j0 = 0
            for j in range(i, -1, -1):
                if scene.t_list[j] < t_cut:
                    j0 = j
                    break
        else:
            j0 = 0
        trail_stride = max(1, step//2)
        for j in range(max(0, j0), i, trail_stride):
            p0w = xs[j]
            p1w = xs[min(i, j+trail_stride)]
            if not seg_intersects_rect(p0w[0], p0w[1], p1w[0], p1w[1], xmin, xmax, ymin, ymax):
                continue
            p0 = world_to_screen(p0w)
            p1 = world_to_screen(p1w)
            pygame.draw.aaline(screen, r.path_color, p0, p1)

        # Planes
        for (p, (a,b)) in zip(planes, plane_ab):
            alive = p.alive(t_now)
            if not seg_intersects_rect(a[0], a[1], b[0], b[1], xmin, xmax, ymin, ymax):
                continue
            base_alpha = r.alpha_alive if alive else r.alpha_dead
            if alive:
                remain = max(0.0, p.ttl - (t_now - p.t_birth))
                fade = r.fade_min_factor + (1.0 - r.fade_min_factor) * (remain/max(1e-6, p.ttl))
                alpha = int(base_alpha * fade)
            else:
                alpha = base_alpha

            surf = pygame.Surface((W, H), pygame.SRCALPHA)
            surf.set_alpha(int(alpha))
            pa = world_to_screen(a)
            pb = world_to_screen(b)
            if alive:
                pygame.draw.line(surf, r.plane_glow_color, pa, pb, max(1, int(r.plane_width)+2))
            pygame.draw.line(surf, r.plane_color, pa, pb, max(1, int(r.plane_width)))
            screen.blit(surf, (0, 0))

        # Ball
        bx, by = world_to_screen(ball_pos)
        gfxdraw.filled_circle(screen, bx, by, r.ball_radius_px, (255,255,255))
        gfxdraw.aacircle(screen, bx, by, r.ball_radius_px, (255,255,255))

        # HUD
        # font = pygame.font.SysFont("Consolas", 16)
        # txt = f"t={t_now:.2f}s  fps={r.fps}  collisions={len(scene.collisions)}  planes={len(planes)}"
        # hud = font.render(txt, True, r.hud_color)
        # screen.blit(hud, (10,10))

        pygame.display.flip()

        if r.record:
            frame_path = os.path.join(cfg.paths.work_dir, r.tmp_dir, f"frame_{kvis:04d}.png")
            pygame.image.save(screen, frame_path)
        else:
            clock.tick(r.fps)
        t_prev = t_now
        kvis += 1

    pygame.quit()

    # Compose video (no audio) via ffmpeg if recording
    if r.record and out_path:
        try:
            cmd = [
                "ffmpeg","-y","-framerate",str(r.fps),
                "-i", os.path.join(cfg.paths.work_dir, r.tmp_dir, "frame_%04d.png"),
                "-i", cfg.paths.audio_in,
                "-map", "0:v", "-map", "1:a",
                "-pix_fmt","yuv420p", out_path
            ]
            run_cmd(cmd)
            print("[Video] saved to", out_path)
        except Exception as e:
            print("[Record] 合成失败：", e, "帧已保存在", os.path.join(cfg.paths.work_dir, r.tmp_dir))


# ---------------------------
# Diagnostics
# ---------------------------

def static_analysis(cfg: Config, logs: List[BounceLog]):
    if not logs:
        print("[Static] 没有碰撞日志"); return
    spd_ratio = [abs(b.speed_out - b.speed_in)/max(1e-9,b.speed_in) for b in logs]
    graze_cnt = sum(1 for b in logs if b.grazed)
    near_zero_s = sum(1 for b in logs if b.s_hit < 1e-4 or b.s_hit>0.9999)
    times = np.array([b.t for b in logs])
    rapid_pairs = int(np.sum((times[1:]-times[:-1]) < cfg.static.tol_loops))
    print(f"[Static] 日志数={len(logs)}, 速度不守恒嫌疑={sum(r>cfg.static.tol_speed for r in spd_ratio)} 次, "
          f"近切(graze)={graze_cnt}, s≈0/1={near_zero_s}, 超密集连续碰撞={rapid_pairs}")
    from collections import Counter
    bad_angles = Counter(int(round(b.plane_angle/5)*5) for b in logs if b.grazed)
    if bad_angles:
        top = bad_angles.most_common(5)
        print("[Static] 近切高发角度(约5°分箱)：", top)


# ---------------------------
# Main
# ---------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", default="config.yaml", help="Path to config YAML")
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config)
    Path(cfg.paths.work_dir).mkdir(parents=True, exist_ok=True)

    # 1) Demucs separation (if enabled)
    vocals_path = cfg.paths.path_vocals()
    if not os.path.exists(vocals_path) and cfg.demucs.enabled:
        voc, accomp = separate_vocals(cfg, cfg.paths.audio_in, cfg.paths.stems_dir)
        shutil.copy(voc, vocals_path)
    else:
        if not cfg.demucs.enabled:
            # If disabled and no vocals exist, use source audio as "vocals"
            vocal = Path(".").glob("vocal.*")
            if len(list(vocal)) > 0:
                print(f'[Demucs] 使用{list(vocal)[0]}作为人声')
                shutil.copy(list(vocal)[0], vocals_path)
            else:
                print('[Demucs] 未找到人声文件，使用源音频作为人声')
                shutil.copy(cfg.paths.audio_in, vocals_path)
            
    print("[Demucs] vocals:", vocals_path)

    # 2) SOME MIDI extraction
    src_for_some = vocals_path if cfg.some.use_vocals_track else cfg.paths.audio_in
    if not os.path.exists(cfg.paths.midi_out):
        some_extract_midi(cfg, src_for_some, cfg.paths.midi_out)

    # 3) Load notes
    notes = load_notes(cfg.paths.midi_out)
    if not notes:
        print("MIDI 中未识别到音符，程序结束。")
        return
    total_time = max(t + d for t,_,_,d in notes)

    # 4) Initial guess
    N = min(cfg.init_guess.limit_N, len(notes))
    init_v0 = cfg.init_guess.init_v0
    mp = cfg.init_guess.pitch_to_angle
    init_angles = np.interp([n[1] for n in notes[:N]],
                            [mp["min_pitch"], mp["max_pitch"]],
                            [mp["min_angle"], mp["max_angle"]]).tolist()
    init_ttls = [cfg.init_guess.init_ttl] * N
    init_angles  = np.array(init_angles)
    np.random.seed(cfg.optimize.seed)
    init_angles += np.random.randint(-5,5,size=init_angles.shape)
    init_angles /= (np.max(init_angles)-np.min(init_angles))
    init_angles *= (mp["max_angle"]-mp["min_angle"])

    # 5) optimize angles
    best = None
    for i in range(1):
        
        x = optimize_angles_vjp(
            cfg,
            notes=notes,
            sim_time=total_time+2.0,
            init_angles=init_angles,
            ttl_fixed=np.array(init_ttls, dtype=float),
            v0_fixed=init_v0,
            postfix=str(i)
        )
        if best is None:
            best = x
        elif best["score"] < x["score"]:
            best = x
            print(f"[best] updated to {best['score']}")
        

    print(f'[Best] score: {best["score"]}')

    # 6) Re-simulate and render
    scene = Scene(v0=best["v0"], physics=cfg.physics, numeric=cfg.numeric, max_time=total_time+2.0)
    final_schedule = build_schedule(notes[:N], best["ang"], best["ttl"])
    scene.run(final_schedule)

    render_pygame(
        cfg=cfg,
        scene=scene,
        planes=scene.planes,
        audio_path=cfg.paths.audio_in,
        out_path=cfg.paths.video_out
    )

    # 7) Logs & analysis
    dump_bounce_logs(os.path.join(cfg.paths.work_dir, "bounce_logs.csv"), scene.bounce_logs)
    static_analysis(cfg, scene.bounce_logs)


if __name__ == "__main__":
    main()
