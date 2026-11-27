"""
Ultimate field template and image <-> field homographies for the bird's-eye view.

Field coordinates are metres on the ground plane, origin at the centre of the
ultimate field, x along the length (to the right as seen from the camera),
y across (positive = far side, away from the camera).

Calibration constraints ("correspondences"), all with image points in pixels:
    point     one image point = a known field point (cone, brick, grid point)     2 equations
    line      >= 2 image points on a known field line (painted sideline, goal line) 2 equations
    parallel  >= 2 image points on any straight ground line parallel to the
              sidelines ("length") or to the goal lines ("width"), at an unknown
              position (e.g. lines of other sports painted on the same pitch)      1 equation
The image -> field mapping is the homography of a pinhole camera (focal length,
orientation, position: 7 unknowns), so 7 equations are needed, with at least 2
cones / field lines. Parallel lines only fix the vanishing point of their
direction (at most 2 equations per direction). Example that works: the 2 cones
of one goal line + 3 lines (2 parallel to the sidelines, 1 parallel to the goal line).

Fitted by least squares on pixel residuals, started from a linear DLT solution
when there are 8+ equations, else from a grid of plausible broadcast cameras.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

DIRECTIONS = {"length": (1.0, 0.0), "width": (0.0, 1.0)}  # parallel to sidelines / goal lines


@dataclass
class FieldLine:
    name: str
    p0: tuple  # (x, y) metres
    p1: tuple

    def distance(self, xy):
        """Distance of points (N, 2) to the segment."""
        p0, p1 = np.asarray(self.p0, float), np.asarray(self.p1, float)
        xy = np.atleast_2d(np.asarray(xy, float))
        d = p1 - p0
        t = np.clip(((xy - p0) @ d) / (d @ d), 0, 1)
        return np.linalg.norm(xy - (p0 + t[:, None] * d), axis=1)


@dataclass
class FieldTemplate:
    name: str
    lines: list               # [FieldLine] painted (or cone-marked) boundary lines
    points: list              # [(name, (x, y))] selectable landmarks
    length: float             # outer extent along x (metres)
    width: float              # outer extent along y
    params: dict = field(default_factory=dict)
    kinds: dict = field(default_factory=dict)    # point name -> "cone" | "brick" | "grid"
    guides: list = field(default_factory=list)   # [FieldLine] unpainted helper lines (drawn dashed)
    grid_x: list = field(default_factory=list)   # [(short label, x)] grid columns, for the map axes
    grid_y: list = field(default_factory=list)   # [(short label, y)] grid rows


def ultimate(length=100.0, width=37.0, endzone=18.0, brick=18.0):
    """Ultimate field, WFDF defaults: 100 x 37 m, 18 m end zones.

    Selectable points on a grid of
        columns (x): end line, middle of the end zone, goal line, brick mark,
                     quarter of the field length, midfield (both halves)
        rows (y):    near sideline, near quarter, centre, far quarter, far sideline
    The 8 cones (end line and goal line x sidelines) and the 2 brick marks (centre
    row) are marked on a real field; the other points are unmarked but can often be
    judged (middle of the end zone, brick level at the sideline, ...).
    brick: distance of the brick marks from the goal lines (WFDF 18 m; check for your
    event, USA Ultimate uses 20 yd; None = no brick column).
    Names as seen from the camera: L/R = left/right half, near/far = sideline.
    """
    hl, hw, g = length / 2, width / 2, length / 2 - endzone
    lines = [
        FieldLine("L end line", (-hl, -hw), (-hl, hw)),
        FieldLine("L goal line", (-g, -hw), (-g, hw)),
        FieldLine("R goal line", (g, -hw), (g, hw)),
        FieldLine("R end line", (hl, -hw), (hl, hw)),
        FieldLine("near sideline", (-hl, -hw), (hl, -hw)),
        FieldLine("far sideline", (-hl, hw), (hl, hw)),
    ]
    # (name, short label, x) for the left half; mirrored for the right
    cols = [("end line", "end", hl), ("end zone mid", "EZ mid", (hl + g) / 2), ("goal line", "goal", g)]
    if brick:
        cols.append(("brick", "brick", g - brick))
    cols.append(("quarter", "¼", hl / 2))
    cols = sorted(cols, key=lambda c: -c[2])
    columns = ([(f"L {n}", f"L {s}", -x) for n, s, x in cols] + [("midfield", "mid", 0.0)]
               + [(f"R {n}", f"R {s}", x) for n, s, x in reversed(cols)])
    rows = [("near sideline", "near", -hw), ("near quarter", "near ¼", -hw / 2), ("centre", "centre", 0.0),
            ("far quarter", "far ¼", hw / 2), ("far sideline", "far", hw)]

    points, kinds = [], {}
    for cname, _, x in columns:
        for rname, _, y in rows:
            name = f"{cname} × {rname}"
            on_side = rname.endswith("sideline")
            if on_side and cname.endswith(("end line", "goal line")):
                kind = "cone"
            elif rname == "centre" and cname.endswith("brick"):
                kind = "brick"
            else:
                kind = "grid"
            points.append((name, (float(x), float(y))))
            kinds[name] = kind
    painted_x = {-hl, -g, g, hl}
    guides = [FieldLine(c, (x, -hw), (x, hw)) for c, _, x in columns if x not in painted_x]
    guides += [FieldLine(r, (-hl, y), (hl, y)) for r, _, y in rows if abs(y) != hw]
    return FieldTemplate("ultimate", lines, points, length, width,
                         {"length": length, "width": width, "endzone": endzone, "brick": brick},
                         kinds, guides,
                         [(s, x) for _, s, x in columns], [(s, y) for _, s, y in rows])


TEMPLATES = {"ultimate": ultimate}


def make_template(name, **params):
    return TEMPLATES[name](**params)


# --------------------------------------------------------------------------
# Homography
# --------------------------------------------------------------------------

def apply_h(H, pts):
    """Apply a homography to (N, 2) points. Points mapped behind the camera /
    above the horizon (w <= 0) become NaN."""
    pts = np.atleast_2d(np.asarray(pts, float))
    p = np.c_[pts, np.ones(len(pts))] @ np.asarray(H).T
    out = p[:, :2] / p[:, 2:3]
    out[p[:, 2] <= 1e-12] = np.nan
    return out


def n_equations(corrs):
    return sum({"point": 2, "line": 2, "parallel": 1}[c["type"]] for c in corrs)


def _normalizer(pts):
    pts = np.asarray(pts, float)
    c = pts.mean(0)
    s = np.sqrt(2) / max(np.linalg.norm(pts - c, axis=1).mean(), 1e-9)
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])


def _image_line(pts):
    """Total-least-squares line (a, b, c) with a^2 + b^2 = 1 through image points."""
    pts = np.asarray(pts, float)
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c)
    n = vt[-1]
    return np.array([n[0], n[1], -n @ c])


def _dist_to_line(l, pts):
    l = l / np.hypot(l[0], l[1])
    return np.c_[pts, np.ones(len(pts))] @ l


def _residuals_px(G, c):
    """Pixel residuals of one correspondence under G (field -> image)."""
    img = np.asarray(c["img"], float)
    if c["type"] == "point":
        q = G @ [*c["world"], 1.0]
        return q[:2] / q[2] - img[0]
    if c["type"] == "line":
        a, b = G @ [*c["world"][0], 1.0], G @ [*c["world"][1], 1.0]
        return _dist_to_line(np.cross(a, b), img)
    # parallel: the clicked line must point at the vanishing point v of its direction.
    # Residual = how far the line's ends move (px) when it is turned about its centre to aim at v.
    v = G @ [*DIRECTIONS[c["direction"]], 0.0]
    centre = img.mean(0)
    l = _image_line(img)
    line_dir = np.array([-l[1], l[0]])
    to_v = v[:2] - centre * v[2]            # direction centre -> v (also for v at infinity)
    n = np.linalg.norm(to_v)
    if n < 1e-12:
        return np.array([1e3])
    half_len = np.linalg.norm(img - centre, axis=1).max()
    sin = (line_dir[0] * to_v[1] - line_dir[1] * to_v[0]) / n
    return np.array([half_len * sin])


def _dlt(corrs, template):
    """Linear estimate of G (field -> image) from >= 8 equations, or None if degenerate."""
    if n_equations(corrs) < 8:
        return None
    all_img = np.vstack([c["img"] for c in corrs])
    hl, hw = template.length / 2, template.width / 2
    Ti = _normalizer(all_img)
    Tw = _normalizer([(-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw)])
    rows = []
    for c in corrs:
        if c["type"] == "point":
            X = Tw @ [*c["world"], 1.0]
            u, v, _ = Ti @ [*c["img"][0], 1.0]
            rows.append(np.r_[-X, np.zeros(3), u * X])
            rows.append(np.r_[np.zeros(3), -X, v * X])
        else:
            pts = (np.c_[c["img"], np.ones(len(c["img"]))] @ Ti.T)[:, :2]
            l = _image_line(pts)
            if c["type"] == "line":
                Xs = [Tw @ [*w, 1.0] for w in c["world"]]
            else:
                Xs = [Tw @ [*DIRECTIONS[c["direction"]], 0.0]]
            for X in Xs:  # l^T G X = 0
                rows.append(np.r_[l[0] * X, l[1] * X, l[2] * X])
    _, s, vt = np.linalg.svd(np.array(rows))
    if len(s) < 8 or s[7] < 1e-6 * s[0]:
        return None
    return np.linalg.inv(Ti) @ vt[-1].reshape(3, 3) @ Tw


# ---- pinhole camera: G = K [r1 r2 t], principal point at the image centre, square pixels.
# Parameters: rotation vector (3), camera centre in field coordinates with z up (3), log focal (1).

def _rotation(rvec):
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(rvec).as_matrix()


def camera_to_g(params, image_size):
    rvec, C, logf = params[:3], params[3:6], params[6]
    f = np.exp(logf)
    K = np.array([[f, 0, image_size[0] / 2], [0, f, image_size[1] / 2], [0, 0, 1]])
    R = _rotation(rvec)
    return K @ np.c_[R[:, 0], R[:, 1], -R @ C]


def _look_at(C, target):
    fwd = np.asarray(target, float) - C
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(np.array([right, down, fwd])).as_rotvec()


def _camera_from_g(G, image_size):
    """Initial camera parameters from a (DLT) homography, or None."""
    K0 = np.array([[1, 0, image_size[0] / 2], [0, 1, image_size[1] / 2], [0, 0, 1]])
    M = np.linalg.inv(K0) @ G
    g1, g2 = M[:, 0], M[:, 1]
    if abs(g1[2] * g2[2]) < 1e-12:
        return None
    f2 = -(g1[0] * g2[0] + g1[1] * g2[1]) / (g1[2] * g2[2])
    if f2 <= 0:
        return None
    f = np.sqrt(f2)
    M = np.diag([1 / f, 1 / f, 1]) @ M
    M /= np.sqrt(np.linalg.norm(M[:, 0]) * np.linalg.norm(M[:, 1]))
    for sign in (1, -1):
        r1, r2, t = sign * M[:, 0], sign * M[:, 1], sign * M[:, 2]
        u, _, vt = np.linalg.svd(np.c_[r1, r2, np.cross(r1, r2)])
        R = u @ vt
        C = -R.T @ t
        if C[2] > 0:  # camera above the ground
            from scipy.spatial.transform import Rotation
            return np.r_[Rotation.from_matrix(R).as_rotvec(), C, np.log(f)]
    return None


def fit_homography(corrs, template, image_size=(1920, 1080), camera_position=None, click_px=1.0,
                   init=()):
    """Fit the image -> field homography of a pinhole camera (principal point at the
    image centre, square pixels, no lens distortion).

    Unknowns: orientation (3), focal length (1) and, unless camera_position is given,
    the camera position (3). A broadcast camera stays in place during a clip, so after
    one frame with enough references its position can be fixed for all other frames
    (4 unknowns, e.g. 2 cones are enough).

    corrs: [{"type": "point", "img": [[u, v]], "world": [x, y]},
            {"type": "line", "img": [[u, v], ...], "world": [[x0, y0], [x1, y1]]},
            {"type": "parallel", "img": [[u, v], ...], "direction": "length" | "width"}]
    init: extra start values (info["params"] of other frames' fits, e.g. neighbouring
        keyframes); the camera barely changes between frames, so these are good starts.
    Returns (H, errors, info): H (3x3) maps image pixels -> field metres; errors = RMS
    pixel residual per correspondence; info = {"focal_px", "position_m", "rms_px",
    "uncertainty_m": (median, max) std of field positions over the frame for click_px
    click noise}. Or (None, reason, None).
    """
    fixed = camera_position is not None
    n_unknown = 4 if fixed else 7
    ne = n_equations(corrs)
    if ne < n_unknown:
        return None, (f"need {n_unknown} equations (cone 2, field line 2, parallel line 1), "
                      f"have {ne}"), None
    known = [c for c in corrs if c["type"] in ("point", "line")]
    if len(known) < (1 if fixed else 2):
        return None, f"need at least {1 if fixed else 2} cones / field lines", None

    C_fixed = None if not fixed else np.asarray(camera_position, float)

    def full(p):
        return np.r_[p[:3], C_fixed, p[3]] if fixed else p

    def g_of(p):
        return camera_to_g(full(p), image_size)

    def f(p):
        G = g_of(p)
        return np.concatenate([_residuals_px(G, c) for c in corrs])

    # starts: from the linear solution if there is one, else a few plausible broadcast cameras
    starts = []
    G0 = _dlt(corrs, template)
    if G0 is not None:
        p0 = _camera_from_g(G0, image_size)
        if p0 is not None:
            starts.append(np.r_[p0[:3], p0[6]] if fixed else p0)
    target = np.mean([c["world"] if c["type"] == "point" else np.mean(c["world"], 0)
                      for c in known], 0)
    hw = template.width / 2
    for p_other in init:
        p_other = np.asarray(p_other, float)
        starts.insert(0, np.r_[p_other[:3], p_other[6]] if fixed else p_other)
    if fixed:
        rv = _look_at(C_fixed, [*target, 0])
        starts += [np.r_[rv, np.log(fl)] for fl in (800, 1500, 3000, 6000)]
        lb, ub = [-np.inf] * 3 + [np.log(100)], [np.inf] * 3 + [np.log(50000)]
    else:
        for dist, height in ((40, 20), (15, 8), (80, 40)):
            for dx in (0, -30, 30):
                C = np.array([target[0] + dx, -hw - dist, height])
                rv = _look_at(C, [*target, 0])
                starts.append(np.r_[rv, C, np.log(2500)])
        lb = [-np.inf] * 5 + [0.5, np.log(100)]
        ub = [np.inf] * 6 + [np.log(50000)]

    best = None
    for p0 in starts:
        p0 = np.clip(p0, np.array(lb) + 1e-9, np.array(ub) - 1e-9)
        try:
            sol = least_squares(f, p0, bounds=(lb, ub), x_scale="jac", max_nfev=100)
        except ValueError:
            continue
        if best is None or sol.cost < best.cost:
            best = sol
        if np.sqrt(np.mean(best.fun ** 2)) < max(2.0, 2 * click_px):
            break  # fits the clicks; ambiguous solutions show up in uncertainty_m
    if best is None:
        return None, "fit failed", None

    # uncertainty: parameter covariance from the Jacobian, propagated to field positions
    J = best.jac
    JtJ = J.T @ J
    sv = np.linalg.svd(JtJ, compute_uv=False)
    if sv[-1] < 1e-12 * sv[0]:
        return None, "degenerate: add cones or lines in other places / directions", None
    sigma = max(click_px, np.sqrt(2 * best.cost / max(len(best.fun) - len(best.x), 1)))
    cov = sigma ** 2 * np.linalg.inv(JtJ)
    w, h = image_size
    grid = np.array([(u * w, v * h) for u in np.linspace(0.1, 0.9, 5) for v in (0.5, 0.7, 0.9)])

    def mapped(p):
        return apply_h(np.linalg.inv(g_of(p)), grid).ravel()

    m0 = mapped(best.x)
    Jm = np.zeros((len(m0), len(best.x)))
    for k in range(len(best.x)):
        dp = np.zeros(len(best.x))
        dp[k] = 1e-6 * max(1.0, abs(best.x[k]))
        Jm[:, k] = (mapped(best.x + dp) - m0) / dp[k]
    var = np.einsum("ij,jk,ik->i", Jm, cov, Jm).reshape(-1, 2).sum(1)
    on_field = ~np.isnan(m0.reshape(-1, 2)).any(1) & ~np.isnan(var)
    std = np.sqrt(np.maximum(var[on_field], 0)) if on_field.any() else np.array([np.inf])

    G = g_of(best.x)
    H = np.linalg.inv(G)
    H /= np.abs(H).max()
    all_img = np.vstack([c["img"] for c in corrs])
    if (np.c_[all_img, np.ones(len(all_img))] @ H[2]).mean() < 0:
        H = -H
    errors = np.array([np.sqrt(np.mean(_residuals_px(G, c) ** 2)) for c in corrs])
    pf = full(best.x)
    info = {"focal_px": float(np.exp(pf[6])), "position_m": [float(v) for v in pf[3:6]],
            "position_fixed": fixed, "rms_px": float(np.sqrt(np.mean(best.fun ** 2))),
            "params": [float(v) for v in pf],
            "uncertainty_m": (float(np.median(std)), float(std.max()))}
    return H, errors, info


def fit_joint(frames, template, image_size=(1920, 1080), init=None):
    """Fit one camera position shared by several frames (a broadcast camera stays in
    place), with orientation and zoom per frame.

    frames: {frame_idx: corrs}; frames that can't contribute (no references) are skipped.
    init: {frame_idx: info["params"]} start values, e.g. from single-frame fits.
    Returns (position_m, {frame_idx: rms_px}) or (None, reason).
    """
    frames = {f: c for f, c in frames.items() if c}
    if not frames:
        return None, "no calibrated frames"
    init = dict(init or {})
    # start values per frame; frames without one get a single-frame fit
    for f, corrs in frames.items():
        if f not in init:
            H, _, info = fit_homography(corrs, template, image_size)
            if H is not None:
                init[f] = info["params"]
    known = [f for f in frames if f in init]
    if not known:
        return None, "no frame can be solved on its own yet"
    C0 = np.median([init[f][3:6] for f in known], axis=0)
    order = sorted(frames)
    x0 = [C0]
    for f in order:
        if f in init:
            x0.append(np.r_[init[f][:3], init[f][6]])
        else:
            x0.append(np.r_[_look_at(C0, [0, 0, 0]), np.log(3000)])
    x0 = np.concatenate(x0)

    def unpack(x):
        C = x[:3]
        return C, {f: np.r_[x[3 + 4 * i: 6 + 4 * i], C, x[6 + 4 * i]] for i, f in enumerate(order)}

    def res(x):
        _, per = unpack(x)
        out = []
        for f in order:
            G = camera_to_g(per[f], image_size)
            out.extend(np.concatenate([_residuals_px(G, c) for c in frames[f]]))
        return np.array(out)

    n_eq = sum(n_equations(frames[f]) for f in order)
    if n_eq < 3 + 4 * len(order):
        return None, f"need {3 + 4 * len(order)} equations over all frames, have {n_eq}"
    lb = np.full(len(x0), -np.inf); ub = np.full(len(x0), np.inf)
    lb[2] = 0.5
    lb[6::4] = np.log(100); ub[6::4] = np.log(50000)
    x0 = np.clip(x0, lb + 1e-9, ub - 1e-9)
    sol = least_squares(res, x0, bounds=(lb, ub), x_scale="jac", max_nfev=2000)
    C, per = unpack(sol.x)
    rms = {}
    for f in order:
        G = camera_to_g(per[f], image_size)
        r = np.concatenate([_residuals_px(G, c) for c in frames[f]])
        rms[f] = float(np.sqrt(np.mean(r ** 2)))
    return [float(v) for v in C], rms


def project_template_lines(template, H_world_to_img, n=100, guides=False):
    """Sample the template lines (or the guide lines) and map them into the image:
    [(line, (n, 2) pixels)]."""
    out = []
    t = np.linspace(0, 1, n)[:, None]
    for line in (template.guides if guides else template.lines):
        pts = (1 - t) * np.asarray(line.p0) + t * np.asarray(line.p1)
        out.append((line, apply_h(H_world_to_img, pts)))
    return out
