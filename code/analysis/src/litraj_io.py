"""Minimal readers for LiTraj nebDFT2k extended-xyz trajectories (read straight from the zip)."""
import re
import numpy as np


def read_frames(text):
    lines = text.splitlines(); frames = []; i = 0
    while i < len(lines):
        if not lines[i].strip(): i += 1; continue
        n = int(lines[i]); head = lines[i + 1]
        lat = np.array([float(x) for x in re.search(r'Lattice="([^"]+)"', head).group(1).split()]).reshape(3, 3)
        m = re.search(r'(?<![_a-z])energy=([-\d.eE+]+)', head); E = float(m.group(1)) if m else np.nan
        sp, pos = [], []
        for ln in lines[i + 2:i + 2 + n]:
            t = ln.split(); sp.append(t[0]); pos.append([float(t[1]), float(t[2]), float(t[3])])
        frames.append((lat, np.array(sp), np.array(pos), E)); i += 2 + n
    return frames


def mover(frames, ion='Li'):
    lat, sp, p0, _ = frames[0]; p1 = frames[-1][2]
    inv = np.linalg.inv(lat); d = (p1 - p0) @ inv; d -= np.round(d)
    disp = np.linalg.norm(d @ lat, axis=1); cand = np.where(sp == ion)[0]
    k = int(cand[np.argmax(disp[cand])])
    return k, p0[k], p0[k] + d[k] @ lat
