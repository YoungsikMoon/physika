# SPDX-License-Identifier: MIT OR Apache-2.0
"""Physika's cloth from Python: include/physika_cloth.h with numpy arrays, nothing added.

  lib = Library('libphysika_cloth.so')
  cloth = lib.cloth(rest=x, triangle=t, fabric=dict(density=.1, warp=2000, weft=2000, shear=30,
                    bend_warp=4e-6, bend_weft=4e-6, friction=.4, thickness=3e-4), hold=h)
  for frame in range(100):
      report = cloth.step(seconds=1 / 24, gravity=(0, 0, -9.81), target=where(frame))
      x, v = cloth.read()

Names and units are those of the header. A call gives up Python's lock while it computes,
so that other threads go on."""
import atexit
import ctypes as C
import re
import numpy as np

_i, _d, _p, _s = C.c_int, C.c_double, C.c_void_p, C.c_size_t
_GO_ON = C.CFUNCTYPE(_i, _p)


def asked(go_on, q):
    """What the options take for go_on: a function, or a C int that says 1 as long as it may go on. That one asks no Python."""
    if isinstance(go_on, _i):
        return dict(go_on=_GO_ON(('cloth_going', q)), user=C.addressof(go_on))
    return dict(go_on=_GO_ON(lambda _: bool(go_on())) if go_on else _GO_ON())


def _struct(name, *fields):
    return type(name, (C.Structure,), {'_fields_': list(fields)})


Fabric = _struct('Fabric', *((k, _d) for k in (
    'density warp weft shear linearity load bend_warp bend_weft friction thickness drag damping flat grip').split()))
Solid = _struct('Solid', *((k, _d) for k in 'density young poisson damping friction thickness grip drag size'.split()))
Scene = _struct('Scene', ('size', _s), *((k, _i) for k in (
    'points triangles fabrics seams struts body_points body_triangles').split()),
    *((k, _p) for k in 'rest start triangle grain fabric fabric_of shrink hold seam seam_force'.split()),
    *((k, _p) for k in 'strut strut_length strut_pull strut_push ghost body body_triangle body_friction'.split()),
    ('body_thickness', _d), ('blown', _p), ('between', _p), ('body_number', _i),
    *((k, _p) for k in 'seam_break hold_break strut_break solid'.split()), ('solids', _i),
    *((k, _p) for k in 'solid_of body_layer mass drag strut_damping hold_damping times away same velocity body_grip interior strut_crush strut_lip mass_area self_contact'.split()))
Press = _struct('Press', ('push', _d * 3), ('pressure', _d), ('gas', _d), ('filling', _d), ('more', _d))
Options = _struct('Options', ('size', _s), ('device', C.c_char_p), ('threads', _i), ('steps', _i), ('count', _i), ('go_on', _GO_ON), ('user', _p))
Motion = _struct('Motion', ('size', _s), ('seconds', _d), ('target', _p), ('body', _p), ('gravity', _d * 3), ('wind', _d * 3),
                 ('air', _d), ('press', _p), ('presses', _i), ('pull', _p), ('settle', _p), ('stream', _p), ('magnetic', _p))
Report = _struct('Report', ('size', _s), *((k, _i) for k in 'steps unsolved crossed through'.split()), ('gap', _d), ('seconds', _d), ('parted', _i), ('conflict', _i))

# Shape of each array, and which count it gives.
_SCENE = dict(mass_area=('f8', 1, 'triangles'), strut_lip=('u1', 1, 'struts'), strut_crush=('f8', 1, 'struts'), interior=('i4', 1, 'points'), velocity=('f8', 3, 'points'), rest=('f8', 3, 'points'), start=('f8', 3, 'points'), triangle=('i4', 3, 'triangles'), grain=('f8', 3, 'triangles'),
              fabric_of=('i4', 1, 'triangles'), shrink=('f8', 1, 'triangles'), hold=('f8', 1, 'points'), seam=('i4', 2, 'seams'), seam_force=('f8', 1, 'seams'), seam_break=('f8', 1, 'seams'), hold_break=('f8', 1, 'points'), strut_break=('f8', 1, 'struts'),
              strut=('i4', 2, 'struts'), strut_length=('f8', 1, 'struts'), strut_pull=('f8', 1, 'struts'), strut_push=('f8', 1, 'struts'),
              ghost=('u1', 1, 'triangles'), body=('f8', 3, 'body_points'), body_triangle=('i4', 3, 'body_triangles'),
              body_friction=('f8', 1, 'body_points'), body_layer=('f8', 1, 'body_points'), blown=('f8', 1, 'triangles'), solid_of=('i4', 1, 'triangles'),
              mass=('f8', 1, 'points'), drag=('f8', 1, 'points'), strut_damping=('f8', 1, 'struts'), hold_damping=('f8', 1, 'points'), times=('f8', 3, 'triangles'), same=('i4', 1, 'points'))
_MOTION = dict(target='points', body='body_points', pull='points', stream='points', magnetic='points')


class Error(RuntimeError):
    """The solver can't, in its own words."""


class Stopped(Exception):
    """go_on said no. The cloth is as it was before the step."""


def _scene(fabric, scene):
    fabrics = [fabric] if isinstance(fabric, dict) else list(fabric or ())
    fabrics = (Fabric * len(fabrics))(*(Fabric(**f) for f in fabrics))
    s = Scene(size=C.sizeof(Scene), fabric=C.addressof(fabrics), fabrics=len(fabrics))
    keep, sizes, solid = [], {}, scene.get('solid') or ()
    for key, value in scene.items():
        if value is None:
            continue
        if key == 'solid': # a dict or some of them
            solids = [value] if isinstance(value, dict) else list(value)
            keep.append((Solid * len(solids))(*(Solid(**{k: v for k, v in row.items() if k != 'name'}) for row in solids)))
            s.solids, value = len(solids), C.addressof(keep[-1])
        if key in ('between', 'away', 'self_contact', 'body_grip'): # a row for each fabric and solid
            a, n = np.ascontiguousarray(value, 'f8'), len(fabrics) + (1 if isinstance(solid, dict) else len(solid))
            if a.shape != {'between': (n, n), 'away': (n, 2), 'self_contact': (n, 2), 'body_grip': (n,)}[key]:
                raise ValueError(f'{key}: {a.shape} for {n} fabrics and solids')
            keep.append(a)
            value = a.ctypes.data
        if key not in _SCENE:
            setattr(s, key, value)
            continue
        kind, wide, of = _SCENE[key]
        a = np.ascontiguousarray(value, kind).reshape(-1, wide)
        if sizes.setdefault(of, len(a)) != len(a):
            raise ValueError(f'{key}: {len(a)} given for {sizes[of]} {of.replace("_", " ")}')
        if len(a):
            keep.append(a)
            setattr(s, key, a.ctypes.data)
    for key, n in sizes.items():
        setattr(s, key, n)
    return s, sizes, keep + [fabrics]


class Library:
    def __init__(self, path):
        q = self.q = C.CDLL(str(path))
        for name, gives, *takes in (
                ('new', _p, C.POINTER(Scene), C.POINTER(Options)), ('step', _i, _p, C.POINTER(Motion), C.POINTER(Report)),
                ('breaks', None, _p, _p), ('read', None, _p, _p, _p), ('save', _s, _p, _p, _s), ('load', _i, _p, _p, _s), ('free', None, _p),
                ('enclosed', _i, _i, _p, _i, _p, _i, _p),
                ('loose', None, _p, _p),
                ('cuts', _i, C.POINTER(Scene)), ('full', _i, _i, _p, _i, _p, _p, _p), ('tangled', _i, _p, _p), ('volume', _d, _p, _i), ('crossed', _i, _p, _i, _p, _i, _p, _i), ('error', C.c_char_p), ('version', C.c_char_p), ('device', C.c_char_p, _p), ('devices', C.c_char_p), ('trouble', C.c_char_p), ('preparing', _i), ('leave', None),
                ('gate_expect', None, _i), ('gate_open', None), ('gate_shut', _i, _d), ('gate_worker', None), ('gate_turn', C.c_longlong), ('gate_rest', None, C.c_longlong, _d),
                ('gate_pause', None, _d), ('gate_last', None, _p)):
            f = getattr(q, 'cloth_' + name)
            f.restype, f.argtypes = gives, takes
        atexit.register(q.cloth_leave)
        self.version = q.cloth_version().decode()
        self.devices = dict(k.split('\t') for k in q.cloth_devices().decode().splitlines()) # name: what it is, best first
        self.trouble = q.cloth_trouble().decode(errors='replace') # why no card is among them, and what helps

    def error(self):
        return self.q.cloth_error().decode(errors='replace')

    def preparing(self):
        """Whether a cloth waits for the card's driver, which makes our kernels ready once, for up to a minute."""
        return bool(self.q.cloth_preparing())

    def cloth(self, fabric, device=None, threads=0, steps=0, count=False, go_on=None, **scene):
        return Cloth(self, fabric, device, threads, steps, count, go_on, scene)

    def cuts(self, fabric, **scene):
        """How many times to cut every triangle into four before cloth(): rest, triangle and fabric_of are read."""
        s, _, keep = _scene(fabric, scene)
        n = self.q.cloth_cuts(C.byref(s))
        if n < 0:
            raise Error(self.error())
        return n

    def full(self, points, triangle):
        """Which triangles have something inside behind them, and how much there is, m3."""
        x, t = np.ascontiguousarray(points, 'f8').reshape(-1, 3), np.ascontiguousarray(triangle, 'i4').reshape(-1, 3)
        full, volume = np.zeros(len(t), 'u1'), _d()
        if self.q.cloth_full(len(x), x.ctypes.data, len(t), t.ctypes.data, full.ctypes.data, C.byref(volume)) < 0:
            raise Error(self.error())
        return full.astype(bool), volume.value


    def enclosed(self, points, triangle, query):
        x = np.ascontiguousarray(points, 'f8').reshape(-1, 3)
        t = np.ascontiguousarray(triangle, 'i4').reshape(-1, 3)
        p = np.ascontiguousarray(query, 'f8').reshape(-1, 3)
        found = self.q.cloth_enclosed(len(x), x.ctypes.data, len(t), t.ctypes.data, len(p), p.ctypes.data)
        if found < 0:
            raise Error(self.error())
        return bool(found)

    def crossed(self, x, triangle, other):
        """How many pairs of a triangle and one of the others go through each other."""
        x, a, b = np.ascontiguousarray(x, 'f8'), np.ascontiguousarray(triangle, 'i4'), np.ascontiguousarray(other, 'i4')
        n = self.q.cloth_crossed(x.ctypes.data, len(x), a.ctypes.data, len(a), b.ctypes.data, len(b))
        if n < 0:
            raise Error(self.error())
        return n


class Cloth:
    solver = None

    def __init__(self, lib, fabric, device, threads, steps, count, go_on, scene):
        self.lib = lib
        s, sizes, keep = _scene(fabric, scene) # keep: what s points at
        self.count = {k: sizes.get(k, 0) for k in ('points', 'body_points', 'struts')}
        self.go_on = go_on, asked(go_on, lib.q) # lives as long as the solver
        o = Options(size=C.sizeof(Options), device=device.encode() if device else None, threads=threads, steps=steps, count=count, **self.go_on[1])
        self.solver = lib.q.cloth_new(C.byref(s), C.byref(o))
        if not self.solver:
            text = lib.error()
            if grid := re.fullmatch(r'solid (\d+) at point \d+: (Cell Size .+)', text):
                solids = scene['solid']
                row = solids if isinstance(solids, dict) else solids[int(grid[1]) - 1]
                if name := row.get('name'):
                    text = f'{name} — {grid[2]}'
            raise Stopped() if text == 'stopped' else Error(text)

    def step(self, seconds, **motion):
        m = Motion(size=C.sizeof(Motion), seconds=seconds)
        keep = []
        for key, value in motion.items():
            if value is None:
                continue
            if key in _MOTION:
                a = np.ascontiguousarray(value, 'f8').reshape(-1, 3)
                if len(a) != self.count[_MOTION[key]]:
                    raise ValueError(f'{key}: {len(a)} given for {self.count[_MOTION[key]]} points')
                keep.append(a)
                value = a.ctypes.data if len(a) else None
            elif key == 'settle': # which points
                a = np.ascontiguousarray(value, 'u1')
                if len(a) != self.count['points']:
                    raise ValueError(f"settle: {len(a)} given for {self.count['points']} points")
                keep.append(a)
                value = a.ctypes.data if a.any() else None
            elif key in ('gravity', 'wind'):
                value = (_d * 3)(*value)
            elif key == 'press': # one, or one a fabric
                many = [value] if isinstance(value, dict) else value
                keep.append((Press * len(many))(*(Press(**dict(k, push=(_d * 3)(*k.get('push', (0, 0, 0))))) for k in many)))
                m.presses, value = len(many), C.addressof(keep[-1])
            setattr(m, key, value)
        r = Report(size=C.sizeof(Report))
        self._ok(self.lib.q.cloth_step(self.solver, C.byref(m), C.byref(r)))
        return {k: getattr(r, k) for k, _ in Report._fields_[1:]}

    def _ok(self, got):
        if got == 2:
            raise Stopped()
        if got:
            raise Error(self.lib.error())

    def device(self):
        """What does the work: a key of Library.devices."""
        return self.lib.q.cloth_device(self.solver).decode(errors='replace')

    def breaks(self):
        events = np.empty((self.count['struts'], 3))
        self.lib.q.cloth_breaks(self.solver, events.ctypes.data)
        return events

    def read(self):
        x, v = np.empty((2, self.count['points'], 3))
        self.lib.q.cloth_read(self.solver, x.ctypes.data, v.ctypes.data)
        return x, v

    def tangled(self):
        """Which points belong to what goes through something and has done so since the start."""
        is_ = np.zeros(self.count['points'], 'u1')
        if self.lib.q.cloth_tangled(self.solver, is_.ctypes.data) < 0:
            raise Error(self.lib.error())
        return is_ > 0

    def loose(self):
        """Skin points on solids where the grid misses a thin connection."""
        points = np.empty(self.count['points'], 'u1')
        self.lib.q.cloth_loose(self.solver, points.ctypes.data)
        return points > 0

    def volume(self, solid=0):
        """How much room a solid takes now, over that at rest. Below 0: there is no such solid."""
        return self.lib.q.cloth_volume(self.solver, solid)

    def save(self):
        n = self.lib.q.cloth_save(self.solver, None, 0)
        to = C.create_string_buffer(n)
        if not n or self.lib.q.cloth_save(self.solver, to, n) != n:
            raise Error(self.lib.error())
        return to.raw

    def load(self, state):
        self._ok(self.lib.q.cloth_load(self.solver, state, len(state)))

    def free(self):
        if self.solver:
            self.lib.q.cloth_free(self.solver)
            self.solver = None

    __del__ = free
