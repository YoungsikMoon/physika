# SPDX-License-Identifier: MIT OR Apache-2.0
"""physika_hair.h with numpy arrays."""
import ctypes as C
import numpy as np

_d, _i, _p, _s = C.c_double, C.c_int, C.c_void_p, C.c_size_t
_GO_ON = C.CFUNCTYPE(_i, _p)


def asked(go_on, q):
    """As in physika_cloth."""
    if isinstance(go_on, _i):
        return dict(go_on=_GO_ON(('cloth_going', q)), user=C.addressof(go_on))
    return dict(go_on=_GO_ON(lambda _: bool(go_on())) if go_on else _GO_ON())


class Error(RuntimeError):
    pass


class Stopped(Exception):
    pass


class Fibre(C.Structure):
    _fields_ = [(k, _d) for k in 'diameter young density twist damping friction grip cling air'.split()]


class Scene(C.Structure):
    _fields_ = [('size', _s), ('hairs', _i), ('points', _i), ('body_points', _i), ('body_triangles', _i), ('first', _p), ('point', _p), ('fibre', Fibre),
                ('thick', _p), ('stands_for', _p), ('hold', _d), ('gravity', _d * 3), ('stay', _p), ('body', _p), ('body_triangle', _p), ('gap', _d), ('root_condition', _i),
                ('fibres', _p), ('conditions', _p)]


class Options(C.Structure):
    _fields_ = [('size', _s), ('device', C.c_char_p), ('threads', _i), ('steps', _i), ('tolerance', _d), ('go_on', _GO_ON), ('user', _p)]


class Motion(C.Structure):
    _fields_ = [('size', _s), ('seconds', _d), ('root', _p), ('turn', _p), ('body', _p), ('gravity', _d * 3), ('wind', _d * 3), ('pull', _p), ('breeze', _p), ('springs', _i), ('spring_point', _p), ('spring', _p), ('spring_limit', _p)]


class Report(C.Structure):
    _fields_ = [('size', _s), ('steps', _i), ('unsolved', _i), ('through', _i), ('rounds', _d), ('seconds', _d), ('turned', _i), ('caught', _i), ('caught_hair', _i), ('longest_command_ms', _d)]


class Library:
    def __init__(self, path):
        q = self.q = C.CDLL(str(path))
        for name, gives, *takes in (
                ('hair_new', _p, C.POINTER(Scene), C.POINTER(Options)), ('hair_breaks', None, _p, _p), ('hair_step', _i, _p, C.POINTER(Motion), C.POINTER(Report)), ('hair_read', None, _p, _p, _p),
                ('hair_save', _s, _p, _p, _s), ('hair_load', _i, _p, _p, _s), ('hair_device', C.c_char_p, _p), ('hair_free', None, _p),
                ('cloth_error', C.c_char_p), ('cloth_version', C.c_char_p), ('cloth_devices', C.c_char_p)):
            f = getattr(q, name)
            f.restype, f.argtypes = gives, takes

    def error(self):
        return self.q.cloth_error().decode(errors='replace')

    def hair(self, first, point, fibre, body=None, body_triangle=None, **more):
        return Hair(self, first, point, fibre, body, body_triangle, **more)


class Hair:
    solver = None

    def __init__(self, lib, first, point, fibre, body, body_triangle, thick=None, stands_for=None, stay=None, hold=1., gravity=(0, 0, -9.81), gap=0.,
                 device=None, threads=0, steps=0, tolerance=0., go_on=None, root_condition=0, fibres=None, conditions=None):
        self.lib, self.hairs, self.points = lib, len(first) - 1, len(point)
        self.body_points = 0 if body is None else len(body)
        s = Scene(size=C.sizeof(Scene), hairs=self.hairs, points=self.points, body_points=self.body_points, body_triangles=0 if body_triangle is None else len(body_triangle),
                  fibre=Fibre(**fibre), hold=hold, gravity=(_d * 3)(*gravity), gap=gap, root_condition=root_condition)
        keep = []
        if fibres is not None:
            if len(fibres) != self.hairs:
                raise ValueError('Supply one fibre per hair.')
            keep.append((Fibre * self.hairs)(*(Fibre(**f) for f in fibres)))
            s.fibres = C.addressof(keep[-1])
        for key, value, kind, n in (('conditions', conditions, 'i4', self.hairs),
                                    ('first', first, 'i4', self.hairs + 1), ('point', point, 'f8', 3 * self.points), ('thick', thick, 'f8', self.points),
                                    ('stands_for', stands_for, 'f8', self.hairs), ('stay', stay, 'f8', self.points), ('body', body, 'f8', 3 * self.body_points),
                                    ('body_triangle', body_triangle, 'i4', 3 * s.body_triangles)):
            if value is not None and n:
                setattr(s, key, self._array(keep, key, value, kind, n))
        self.go_on = go_on, asked(go_on, lib.q) # lives as long as the solver
        o = Options(size=C.sizeof(Options), device=device.encode() if device else None, threads=threads, steps=steps, tolerance=tolerance, **self.go_on[1])
        self.solver = lib.q.hair_new(C.byref(s), C.byref(o))
        if not self.solver:
            text = lib.error()
            raise Stopped() if text == 'stopped' else Error(text)

    @staticmethod
    def _array(keep, key, value, kind, n):
        a = np.ascontiguousarray(value, kind)
        if a.size != n:
            raise ValueError(f'{key}: {a.size} numbers given, {n} needed')
        keep.append(a)
        return a.ctypes.data

    def step(self, seconds, root=None, turn=None, body=None, gravity=(0, 0, -9.81), wind=(0, 0, 0), pull=None, breeze=None, spring=None):
        m, keep = Motion(size=C.sizeof(Motion), seconds=seconds, gravity=(_d * 3)(*gravity), wind=(_d * 3)(*wind)), []
        for key, value, n in (('root', root, 3 * self.hairs), ('turn', turn, 4 * self.hairs), ('body', body, 3 * self.body_points), ('pull', pull, 3 * self.points), ('breeze', breeze, 3 * self.points)):
            if value is not None and n:
                setattr(m, key, self._array(keep, key, value, 'f8', n))
        if spring is not None:
            ids, values, limits = spring
            m.springs = len(ids)
            m.spring_point = self._array(keep, "spring_point", ids, "i4", len(ids))
            m.spring = self._array(keep, "spring", values, "f8", 9*len(ids))
            if limits is not None:
                m.spring_limit = self._array(keep, "spring_limit", limits, "f8", 2*len(ids))
        r = Report(size=C.sizeof(Report))
        self._ok(self.lib.q.hair_step(self.solver, C.byref(m), C.byref(r)))
        result = {k: getattr(r, k) for k, _ in Report._fields_[1:]}
        if m.spring_limit:
            events = np.empty((m.springs, 3))
            self.lib.q.hair_breaks(self.solver, events.ctypes.data)
            result["guide_breaks"] = events
        return result

    def _ok(self, got):
        if got == 2:
            raise Stopped()
        if got:
            raise Error(self.lib.error())

    def device(self):
        return self.lib.q.hair_device(self.solver).decode()

    def read(self):
        x, v = np.empty((2, self.points, 3))
        self.lib.q.hair_read(self.solver, x.ctypes.data, v.ctypes.data)
        return x, v

    def save(self):
        n = self.lib.q.hair_save(self.solver, None, 0)
        to = C.create_string_buffer(n)
        if not n or self.lib.q.hair_save(self.solver, to, n) != n:
            raise Error(self.lib.error())
        return to.raw

    def load(self, state):
        self._ok(self.lib.q.hair_load(self.solver, state, len(state)))

    def free(self):
        if self.solver:
            self.lib.q.hair_free(self.solver)
            self.solver = None

    __del__ = free
