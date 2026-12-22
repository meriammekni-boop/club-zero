"""Usage: python analyze.py club_zero_football_tracks.csv (or .xlsx)"""
import io, sys, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

FPS, THR, MIN_DUR, WIN = 25, 3.0, 0.3, 15   # m/s2, seconds, frames

def load(path):
    if path.lower().endswith(".csv"):
        return pd.read_csv(path)
    import openpyxl
    best = None
    for ws in openpyxl.load_workbook(path, read_only=True):
        rows = list(ws.iter_rows(values_only=True))
        if len(rows[0]) == 1:   # whole CSV line in one cell
            d = pd.read_csv(io.StringIO("\n".join(r[0] for r in rows)))
        else:
            d = pd.DataFrame(rows[1:], columns=rows[0]).apply(
                lambda c: c if c.name == "track_id" else pd.to_numeric(c))
        best = d
    return best

df = load(sys.argv[1])
X = df.pivot(index="frame", columns="track_id", values="x_m")
Y = df.pivot(index="frame", columns="track_id", values="y_m")
raw_X, raw_Y = X.copy(), Y.copy()

# Fix 1: T07 and T09 exchange IDs when they cross. Pick the smoothest swap frame.
def roughness(k):
    total = 0
    for A in (X, Y):
        a, b = A["T07"].copy(), A["T09"].copy()
        a.loc[k:], b.loc[k:] = A["T09"].loc[k:], A["T07"].loc[k:]
        for s in (a, b):
            total += (s.loc[k-10:k+10].diff().diff() ** 2).sum()
    return total
swap = min(range(468, 483), key=roughness)
for A in (X, Y):
    tmp = A.loc[swap:, "T07"].copy()
    A.loc[swap:, "T07"] = A.loc[swap:, "T09"]
    A.loc[swap:, "T09"] = tmp

# Fix 2: T11 jitter burst. Remove and interpolate.
X.loc[374:386, "T11"] = np.nan
Y.loc[374:386, "T11"] = np.nan

# Fix 3: fill gaps (T04, and the T11 frames removed above)
filled = {t: [int(f) for f in X.index[X[t].isna()]] for t in X if X[t].isna().any()}
X, Y = X.interpolate(), Y.interpolate()

def speed_acc(x, y, win):
    vx = savgol_filter(x, win, 2, deriv=1, delta=1/FPS)
    vy = savgol_filter(y, win, 2, deriv=1, delta=1/FPS)
    v = np.hypot(vx, vy)
    return v, savgol_filter(v, win, 2, deriv=1, delta=1/FPS)

def events(a, thr):
    out = {"speed_up": [], "slow_down": []}
    for name, mask in (("speed_up", a > thr), ("slow_down", a < -thr)):
        start = None
        for i, m in enumerate(list(mask) + [False]):
            if m and start is None:
                start = i
            elif not m and start is not None:
                if (i - start) / FPS >= MIN_DUR:
                    out[name].append({"start_s": round(start/FPS, 2), "end_s": round(i/FPS, 2),
                                      "peak_ms2": round(float(np.abs(a[start:i]).max()), 1)})
                start = None
    return out

players = {}
for t in X:
    v, a = speed_acc(X[t].values, Y[t].values, WIN)
    e = events(a, THR)
    players[t] = {"hard_speed_ups": len(e["speed_up"]), "hard_slow_downs": len(e["slow_down"]),
                  "max_speed_ms": round(float(v.max()), 2),
                  "distance_m": round(float(v.sum()/FPS), 1), "events": e}

print("swap frame:", swap)
for t, p in players.items():
    print(t, p["hard_speed_ups"], p["hard_slow_downs"], p["max_speed_ms"], p["distance_m"])
print("T07 events:", players["T07"]["events"])

print("\nSensitivity (speed-ups/slow-downs) for window, threshold:")
for win, thr in [(11,3),(15,3),(25,3),(15,2.5),(15,3.5)]:
    row = []
    for t in X:
        e = events(speed_acc(X[t].values, Y[t].values, win)[1], thr)
        row.append(f"{t}:{len(e['speed_up'])}/{len(e['slow_down'])}")
    print((win, thr), " ".join(row))

risk = {"T07": [{"time_s": 15.5, "what": "hard sprint (about 7.6 m/s, held about 2 s) after two right hamstring strains"}]}
out = {"case_1_football": {
    "data": "club_zero_football_tracks.csv",
    "fps": FPS,
    "players": [{"id": t, "hard_speed_ups": p["hard_speed_ups"],
                 "hard_slow_downs": p["hard_slow_downs"],
                 "risky_moves": risk.get(t, [])} for t, p in players.items()],
    "tracking_fails": [
        f"T07 and T09 swap IDs when they cross (frame {swap}, {swap/FPS:.1f} s)",
        "T04 is missing from frame 149 to 167",
        "T11 position jumps by several metres around frames 375-385, next to T10"]}}
json.dump(out, open("results.json", "w"), indent=2)

fig, ax = plt.subplots(2, 2, figsize=(12, 10))
for col, (A, B, title) in enumerate(((raw_X, raw_Y, "Before fix"), (X, Y, "After fix"))):
    for t, c in (("T07", "C0"), ("T09", "C1")):
        ax[0, col].plot(A.loc[455:500, t], B.loc[455:500, t], ".-", color=c, label=t)
        v = speed_acc(A[t].values, B[t].values, WIN)[0]
        ax[1, col].plot(np.arange(len(v))/FPS, v, color=c, label=t)
    ax[0, col].set(title=f"{title}: paths, frames 455-500", xlabel="x (m)", ylabel="y (m)")
    ax[1, col].set(title=f"{title}: speed", xlabel="time (s)", ylabel="m/s")
    ax[0, col].legend()
plt.tight_layout(); plt.savefig("id_swap_T07_T09.png", dpi=90)

plt.figure(figsize=(9, 11))
for t in X:
    line, = plt.plot(X[t], Y[t], lw=1, label=t)
    plt.plot(X[t].iloc[0], Y[t].iloc[0], "o", color=line.get_color())
    plt.text(X[t].iloc[0], Y[t].iloc[0], t)
plt.axis("equal"); plt.legend(); plt.xlabel("x (m)"); plt.ylabel("y (m)")
plt.title("Rebuilt paths (dot = start)"); plt.savefig("paths.png", dpi=90)