# SPDX-License-Identifier: MIT OR Apache-2.0
"""Shared world-space liquid reconstruction without Blender dependencies."""
from collections import OrderedDict, namedtuple
from contextlib import contextmanager
import ctypes
from functools import cache
from threading import Lock
import warnings
import numpy as np


# CDLL attributes share mutable argument converters across frame workers.
# Indexing creates a private function even if two workers race to fill the cache.
@cache
def _kernels():
    from .physika_vsim import _native
    lib = _native()
    array = np.ctypeslib.ndpointer
    vectors = array(dtype="<f4", ndim=2, flags="C_CONTIGUOUS")
    grid = array(dtype="<f4", ndim=3, flags="C_CONTIGUOUS")
    points = array(dtype="<f8", ndim=2, flags="C_CONTIGUOUS")
    weights = array(dtype="<f8", ndim=1, flags="C_CONTIGUOUS")
    doubles = array(dtype="<f8", flags="C_CONTIGUOUS")
    integers = array(dtype="<i4", ndim=1, flags="C_CONTIGUOUS")
    faces = array(dtype="<i4", ndim=2, flags="C_CONTIGUOUS")
    flags = array(dtype=np.bool_, ndim=1, flags="C_CONTIGUOUS")
    integer, real = ctypes.c_int, ctypes.c_double
    volume = ctypes.POINTER(real)
    ids = array(dtype="<u8", ndim=1, flags="C_CONTIGUOUS")

    def bind(name, result, *arguments):
        fn = lib["physika_liquid_" + name]
        fn.argtypes = arguments
        fn.restype = result
        return fn

    return dict(
        cut_mesh=bind("cut_mesh", ctypes.c_bool, grid, integer, integer, integer, weights, ctypes.c_void_p, ctypes.c_void_p),
        crossings=bind("crossings", ctypes.c_bool, doubles, integer, points, integer, integer, real, real, flags),
        support=bind("support_mesh", ctypes.c_void_p, doubles, integer),
        query=bind("query_mesh", ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p, points, integer, points),
        release=bind("release_mesh", None, ctypes.c_void_p),
        cap_fields=bind("cap_fields", ctypes.c_bool, vectors, integer, faces, integer, points, integer,
                        vectors, array(dtype="<f4", ndim=1, flags="C_CONTIGUOUS")),
        film_surface=bind("film_surface", ctypes.c_void_p, vectors, integer, faces, integer),
        film_project=bind("film_project", ctypes.c_bool, ctypes.c_void_p, vectors, integer,
                          ctypes.c_float, vectors, vectors, integers),
        release_surface=bind("release_surface", None, ctypes.c_void_p),
        draw=bind("film_draw", integer, ids, weights, integer, weights, integer, ids, points, integer),
        velocity=bind("velocity", ctypes.c_bool, points, integer, points, integer, real, doubles,
                      integer, array(dtype="<f4", ndim=2, flags="C_CONTIGUOUS")),
        clip=bind("clip_film", ctypes.c_bool, points, points, integer, doubles, integer),
        moments=bind("film_moments", ctypes.c_bool, points, integer, points, integer, real,
                     doubles, integer, array(dtype="<f4", ndim=2, flags="C_CONTIGUOUS")),
        aperture=bind("aperture", ctypes.c_bool, points, integer, points, integer, real,
                      doubles, integer, weights),
        film=bind("film_cuts", ctypes.c_bool, points, integer, points, ctypes.c_void_p, integer, real,
                  doubles, integer, array(dtype="<f4", ndim=1, flags="C_CONTIGUOUS")),
        open=bind("open_regions", ctypes.c_bool, ctypes.POINTER(ctypes.c_void_p), faces, integer, integer),
        drops=bind("visible_drops", ctypes.c_bool, points, weights, flags, integer, integers, integer,
                   integers, integers, doubles, integer, doubles, integer),
        contour=bind("contour_regions", ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), faces, integer, ctypes.c_float, volume, ctypes.POINTER(ctypes.c_void_p), integer),
        contacts=bind("contacts", ctypes.c_void_p, doubles, integer, faces, integer, doubles, doubles,
                      integer, doubles, integer, doubles, integer, real, doubles, doubles, integer),
        candidates=bind("candidates", integer, ctypes.c_void_p, integer, integer, points, integer),
        release_contacts=bind("release_contacts", None, ctypes.c_void_p),
        fit=bind("fit_region", ctypes.c_bool, doubles, integer, faces, integer, real, doubles, doubles,
                 integer, doubles, integer, doubles, integer, integer, real, doubles, integers, volume),
        project=bind("project", ctypes.c_bool, doubles, integer, doubles, integer, doubles, integer, real),
        components=bind("components", ctypes.c_bool, points, integer, real, weights, integers),
        rims=bind("rims", ctypes.c_bool, grid, integer, integer, integer, points, weights, integer, real, integer,
                  ctypes.POINTER(ctypes.c_void_p), integer, integers),
        rows=bind("rows", ctypes.c_bool, vectors, integer, real, faces),
        chords=bind("pool_chords", ctypes.c_bool, faces, ids, integer, ids, vectors, integer, real, integers, vectors),
        backing=bind("backing", ctypes.c_bool, integers, points, weights, integer,
                     array(dtype="<f4", ndim=1, flags="C_CONTIGUOUS")),
        density=bind("row_density", ctypes.c_bool, grid, integer, integer, integer, points, weights, integer,
                     ctypes.c_void_p, integer, integer),
        smooth=bind("smooth", integer, grid, integer, integer, integer, integer),
    )


def coverage(foam, coords, h, cuts=()):
    """Scatter projected bubble area and interpolate optical depth at mesh vertices."""
    depth = np.zeros(len(coords),"f")
    if not len(foam):
        return depth
    points = np.ascontiguousarray(foam[:,:4],dtype=np.float64)
    vertices = np.ascontiguousarray(coords,dtype=np.float64)
    if points.shape != (len(points),4) or vertices.shape != (len(vertices),3):
        raise ValueError("Invalid liquid coverage samples.")
    walls = np.ascontiguousarray(cuts,dtype="<f8").reshape(-1,16)
    if not _kernels()["film"](points,len(points),vertices,None,len(vertices),h,walls,len(walls),depth):
        raise ValueError("Cannot rasterize entrained air.")
    return depth


def surface_velocity(water, coords, h, bodies=()):
    """Mass-weighted velocity from the visible primary markers in m/s."""
    donors = np.ascontiguousarray(water[:,:7],dtype="<f8")
    vertices = np.ascontiguousarray(coords,dtype="<f8")
    cuts = np.ascontiguousarray(bodies,dtype="<f8")
    velocity = np.empty((len(coords),3),"<f4")
    if (donors.shape!=(len(water),7) or vertices.shape!=(len(coords),3) or
            (len(cuts) and cuts.shape!=(len(cuts),16))):
        raise ValueError("Invalid liquid velocity samples.")
    if not _kernels()["velocity"](donors,len(water),vertices,len(coords),h,cuts,len(cuts),velocity):
        raise ValueError("Cannot transfer liquid surface velocity.")
    return velocity


_FACE_BLOCK = 16384


def _triangle_blocks(coords, faces):
    # Frame workers can hold several large surfaces at once. Gather
    # coordinates only for the triangles currently being integrated.
    for first in range(0, len(faces), _FACE_BLOCK):
        part = slice(first, first+_FACE_BLOCK)
        a, b, c = coords[faces[part]].astype(float).transpose(1,0,2)
        yield part, a, b, c


def _optical_cuts(walls,bodies):
    # frame_cuts supplies rotated boxes in both lists.
    cuts = [np.append(box,0.) for box in walls]
    if len(bodies):
        known = {tuple(row) for row in cuts}
        cuts.extend(body for body in bodies if tuple(body) not in known)
    return np.asarray(cuts,dtype="<f8").reshape(-1,16)


def _bodies(cuts):
    """A negative count introduces that many normalized triangles."""
    i = 0
    while i < len(cuts):
        count = max(0, -int(cuts[i][15]))
        if i+count >= len(cuts):
            raise ValueError("Truncated liquid collision mesh.")
        yield i, cuts[i:i+count+1].reshape(-1) if count else cuts[i]
        i += count+1


@contextmanager
def mesh_queries():
    """Share immutable poses for the lifetime of a set of queries."""
    meshes = OrderedDict()
    idle = []

    def discard(key):
        _,handle = meshes.pop(key)
        _kernels()["release"](handle)

    def end_pool():
        # Pin every receiver used by this pool through its last batch.
        # Carry only the most recent two shutter poses to the next pool.
        while len(meshes)>2:
            discard(next(iter(meshes)))
        idle[:] = meshes

    def index(body):
        # Hold the pose as well as its id for the lifetime of this query.
        key = id(body)
        if key in meshes:
            if key in idle:
                idle.remove(key)
            meshes.move_to_end(key)
        else:
            if idle:
                discard(idle.pop(0))
            handle = _kernels()["support"](body,body.size//16)
            if not handle:
                raise ValueError("Cannot index liquid collision mesh.")
            meshes[key] = body,handle
        return meshes[key][1]

    def support(xyz,body,old=None):
        points = np.ascontiguousarray(xyz,dtype="<f8")
        result = np.empty((len(points),5),dtype="<f8")
        if points.shape!=(len(points),3) or not _kernels()["query"](
                index(body),index(old) if old is not None else None,points,len(points),result):
            raise ValueError("Cannot locate the liquid contact plane.")
        return result[:,:3],result[:,3],result[:,4] if old is not None else None

    try:
        support.index = index
        support.end_pool = end_pool
        yield support
    finally:
        for _,handle in meshes.values():
            _kernels()["release"](handle)
        del meshes


def mesh_support(xyz,body,old=None):
    with mesh_queries() as support:
        return support(xyz,body,old)


@contextmanager
def film_surface(coords, faces):
    """Share one immutable index between the film anchors and all their disks."""
    kernels = _kernels()
    vertices = np.ascontiguousarray(coords,dtype="<f4")
    indices = np.ascontiguousarray(faces,dtype="<i4")
    if vertices.shape!=(len(vertices),3) or indices.shape!=(len(indices),3):
        raise ValueError("Invalid liquid film geometry.")
    tree = kernels["film_surface"](vertices,len(vertices),indices,len(indices))
    if not tree:
        raise ValueError("Cannot index the exposed liquid surface.")

    def project(samples, radius):
        p = np.ascontiguousarray(samples,dtype="<f4")
        if tree is None or p.shape!=(len(p),3):
            raise ValueError("Invalid liquid film samples.")
        hits = np.empty_like(p)
        normals = np.empty_like(p)
        ids = np.empty(len(p),"<i4")
        if not kernels["film_project"](tree,p,len(p),radius,hits,normals,ids):
            raise ValueError("Cannot project liquid film.")
        return hits,normals,ids

    try:
        yield project
    finally:
        kernels["release_surface"](tree)
        tree = None


def free_film(centers, eps, bounds, solids, bodies):
    """Keep the requested clearance from each analytic contact."""
    free = np.ones(len(centers),bool)
    if bounds is not None:
        lo,hi = _mesh_planes(bounds,True)
        lower,upper = lo+eps,hi-eps
        for x,a,b in zip(centers.T,lower.T,upper.T,strict=True):
            free &= (x>a)&(x<b)
    for solid in solids:
        lo,hi = _mesh_planes(solid,False)
        inside = np.ones(len(centers),bool)
        lower,upper = lo-eps,hi+eps
        for x,a,b in zip(centers.T,lower.T,upper.T,strict=True):
            inside &= (x>=a)&(x<=b)
        free &= ~inside
    for _,cut in _bodies(bodies):
        if cut[15]<0:
            free &= mesh_support(centers,cut)[1]>np.asarray(eps).reshape(-1)
            continue
        frame = cut[:15].reshape(5,3)
        q = (centers-frame[0]) @ frame[2:].T
        inside = np.abs(q)<=frame[1]+eps
        if cut[15]:
            free &= ~(inside[:,2] & (np.hypot(q[:,0],q[:,1])<=frame[1,0]+np.asarray(eps).reshape(-1)))
        else:
            free &= ~inside.all(axis=1)
    return free


def packed_air(foam, water, voxel, coords, faces, bounds=None, solids=(), bodies=()):
    """Estimate the visible gas fraction at each packet centre.

    This samples the local mixture. Overlapping clouds can still cross
    the wet boundary after dispersion.
    """
    if not len(foam):
        return foam, np.empty(0,"f"), foam
    return _aperture(foam,voxel,coords,faces,bounds,solids,bodies,
                     _mixture(foam,water,voxel,solids,bodies))[:3]


def _mixture(foam, water, voxel, solids, bodies):
    # coverage divides the splat by h². Supply V/h for volume fraction.
    # Both fields must use the same basis, including at thin tips.
    cuts = _optical_cuts(aligned_frames(solids),bodies)
    wet = water[:,:4].astype(float)
    wet[:,3] *= -voxel**2/8
    liquid = coverage(wet,foam[:,:3],voxel,cuts)
    gas = foam[:,:4].astype(float)
    radius = particle_radii(gas[:,3],voxel)
    # The area specifies extinction. The independent gas volume
    # specifies packing. A hand-supplied eight-field point is one sphere.
    volume = foam[:,8].astype(float) if foam.shape[1]>8 else -(4/3)*gas[:,3]*radius
    if not (np.isfinite(volume) & (volume>0)).all():
        raise ValueError("Air packets require a positive gas volume.")
    sample = -.75*volume/gas[:,3]
    count = (radius/sample)**2
    gas[:,3] = -volume/voxel
    occupied = coverage(gas,foam[:,:3],voxel,cuts)
    # Random close packing of spheres fills about 64% of an envelope.
    # The reconstructed interface has no extra volume for dry froth.
    # Vent excess area at the original bubble scale before sampling
    # either the discrete films or the multiple scattering term.
    result = foam.copy()
    fraction = np.minimum(1,.64*liquid/np.maximum(occupied,1.e-20))
    result[:,3] *= fraction
    return cuts,count,result,fraction


def _aperture(foam, voxel, coords, faces, bounds, solids, bodies, mixture):
    cuts,count,result,fraction = mixture
    # Exposed films share one free interface. A volume packing limit
    # alone admits many layers on a small detached slug. Distribute
    # each triangle's disk budget among the packets sampling it. The
    # hat scatter/gather is symmetric, so summing the shares cannot
    # spend more than the available area, even across nearby sheets.
    exposed = (foam[:,7]>0) & (result[:,3]<0)
    eligible = np.empty(0,np.intp)
    if exposed.any():
        centers = np.empty((len(faces),3))
        area = np.empty(len(faces))
        upward = np.empty(len(faces),bool)
        for part, a, b, c in _triangle_blocks(coords, faces):
            centers[part] = (a+b+c)/3
            normal = np.cross(b-a,c-a)
            area[part] = .5*np.linalg.norm(normal,axis=1)
            upward[part] = normal[:,2]>0
        # Classify at the same quadrature point that spends the area.
        # A triangle bridging two contact planes can cut through a box.
        # Allow for roundoff when returning from local raster space.
        eps = voxel*np.finfo(np.float32).eps
        eligible = np.flatnonzero(upward)
        eligible = eligible[free_film(centers[eligible],eps,bounds,solids,bodies)]
        # The solver already projects exposed packets. Condition on
        # reachable area within the same one-cell radius as the caps.
        disks = np.ascontiguousarray(result[exposed,:4],dtype=float)
        patches = np.column_stack((centers[eligible],area[eligible]))
        keep = np.empty(len(disks))
        if not _kernels()["aperture"](disks,len(disks),patches,len(patches),voxel,cuts,len(cuts),keep):
            raise ValueError("Cannot distribute exposed gas over the free surface.")
        fraction[exposed] *= keep
        result[exposed,3] *= keep
    if result.shape[1]>8:
        result[:,8] *= fraction
    # Round up the surviving share of the original sample count.
    # Recomputing from area can turn two small bubbles into one
    # larger bubble, increasing gas volume during venting.
    # Caps, optical depth and export all spend the same aperture.
    return result, np.ceil(count*fraction), result[:,:4].copy(), eligible


def stretch_air(layer, air, h, walls=(), bodies=(), *, shift=None):
    """Spread a moving cloud along local extension, conserving disk area."""
    # Submerged packets scatter in the volume.
    active = (air[:,7]>0) & (layer[:,3]<0)
    if not active.any():
        return layer
    film = layer[active].astype(float)
    if shift is None:
        shift = film_shift(film,air[active],h,walls,bodies)
    # Space the symmetric samples at most one pitch apart. Preserve
    # both the first moment and the total cross section of the cloud.
    pitch = h/3
    count = 1 + 2*np.ceil(np.linalg.norm(shift,axis=1)/pitch).astype(int)
    index = np.repeat(np.arange(len(film)),count)
    samples = film[index]
    lane = np.arange(len(index)) - np.repeat(count.cumsum()-count,count)
    t = (2*lane+1)/count[index]-1
    samples[:,:3] += shift[index]*t[:,None]
    samples[:,3] /= count[index]
    return np.concatenate((layer[~active],samples))


# A concurrent world playback in Blender 4.5.18 failed in the bundled
# DSYEVD workspace query (LWORK). Share this call across frame workers.
_film_eigh = Lock()


def film_shift(film, air, h, walls=(), bodies=()):
    """Half-length vectors of the active patches along local extension."""
    xyz = film[:,:3]
    speed = air[:,4:7].astype(float)
    # Use the same hat as packing. Translation cancels, and a rigid
    # rotation has no radial extension about the local area centroid.
    cuts = _optical_cuts(walls,bodies)
    if not len(film):
        return np.empty((0,3))
    points = np.ascontiguousarray(xyz,dtype=float)
    def gather(field):
        field = np.ascontiguousarray(field,dtype=float)
        depth = np.empty((len(film),field.shape[1]-3),"f")
        if not _kernels()["moments"](field,len(film),points,depth.shape[1],h,cuts,len(cuts),depth):
            raise ValueError("Cannot transfer film moments.")
        return depth

    # Subtract a common origin before single precision scatter.
    relative = np.column_stack((xyz-xyz[0],speed-speed[0]))
    moments = gather(np.column_stack((film[:,:4],film[:,3:4]*relative)))
    total = np.maximum(moments[:,:1],1.e-20)
    relative -= moments[:,1:]/total
    arm,slip = relative[:,:3],relative[:,3:]
    direction = arm/np.maximum(np.linalg.norm(arm,axis=1,keepdims=True),1.e-12)
    opening = np.maximum(0,(direction*slip).sum(axis=1))
    # Neighbouring patches share a direction of extension. Average
    # the unsigned axes as dyads, so opposite ends of a line agree.
    # A rigid spin has no opening, an isotropic spread has no axis.
    tensor = np.empty((len(film),3,3))
    i,j = np.triu_indices(3)
    field = np.empty((len(film),9))
    field[:,:3] = xyz
    field[:,3:] = (film[:,3]*opening)[:,None]*direction[:,i]*direction[:,j]
    tensor[:,i,j] = tensor[:,j,i] = gather(field)/total
    with _film_eigh:
        values,axes = np.linalg.eigh(tensor)
    # A swarm stretches over its residence time while the individual
    # bubbles relax. Stop at the edge of the neighbourhood measured.
    time = np.abs(air[:,7])
    shift = axes[:,:,2]*np.minimum(h,(values[:,2]-values[:,1])*time)[:,None]
    if len(cuts):
        shift = np.ascontiguousarray(shift,dtype=float)
        if not _kernels()["clip"](points,shift,len(xyz),cuts,len(cuts)):
            raise ValueError("Cannot clip liquid film.")
    return shift


def film_depth(patches, coords, faces, h, walls=(), bodies=()):
    """Sample the moving air along the surface normal, at a third of a cell."""
    if not len(patches):
        return np.zeros(len(coords),'f')
    # The old 3-D hat blurred the film across two grid cells on each
    # side. Keep its depth of field through the interface, resolving
    # tangential gaps down to the surface sampling pitch instead.
    area = np.empty((len(faces),3))
    for part, a, b, c in _triangle_blocks(coords, faces):
        area[part] = np.cross(b-a,c-a)
    # Scatter one component at a time in the original corner order.
    # Keep the contiguous index copy bounded even for large sheets.
    normal = np.zeros((len(coords),3))
    for corner in faces.T:
        for first in range(0,len(faces),_FACE_BLOCK):
            part = slice(first,first+_FACE_BLOCK)
            ids = np.ascontiguousarray(corner[part],dtype=np.intp)
            for axis in range(3):
                np.add.at(normal[:,axis],ids,area[part,axis])
    del area
    length = np.linalg.norm(normal,axis=1,keepdims=True)
    np.divide(normal,length,out=normal,where=length>0)
    pitch = h/3
    depth = np.zeros(len(coords),'f')
    # Integrate both faces of a thin sheet. The trilinear splat and
    # gather have variance pitch²/3. The seven quadrature offsets add
    # 8/3 pitch², restoring the original h²/3 along the normal.
    # coverage divides disk area by pitch², so a uniform concentration
    # contributes pitch times area/volume. Integrate a full depth h.
    gas = np.ascontiguousarray(patches[:,:4],dtype=float)
    vertices = np.ascontiguousarray(coords,dtype=float)
    normal = np.ascontiguousarray(normal)
    boxes = _optical_cuts(walls,bodies)
    if (gas.shape!=(len(gas),4) or vertices.shape!=(len(vertices),3) or
            (len(boxes) and boxes.shape!=(len(boxes),16))):
        raise ValueError("Invalid air patch or optical boundary.")
    if not _kernels()["film"](gas,len(gas),vertices,normal.ctypes.data,len(vertices),pitch,boxes,len(boxes),depth):
        raise ValueError("Cannot integrate visible entrained air.")
    return depth


def _drop_components(centers,radii,micro,roots,cuts,bodies):
    order, ends = np.empty_like(roots), np.zeros_like(roots)
    fn = _kernels()["drops"]
    if not fn(centers,np.ascontiguousarray(radii,dtype=np.float64),micro,len(micro),
              roots,len(roots),order,ends, np.ascontiguousarray(cuts,dtype="<f8"),len(cuts),
              np.ascontiguousarray(bodies,dtype="<f8"),len(bodies)):
        raise ValueError("Cannot index unresolved liquid drops.")
    return order, ends


def box_bounds(corners):
    lo, hi = corners.min(0), corners.max(0)
    # Tolerance follows the box size, independent of world translation.
    if (hi <= lo).any() or (np.minimum(corners-lo, hi-corners) > 1e-6*(hi-lo)).any():
        raise ValueError("Use axis-aligned boxes for liquid study inputs.")
    return (lo+hi)/2, (hi-lo)/2


def collider_frames(reader, tick, *, assets=None, slab_keys=None, poses=None):
    """Return world-space collider frames for clipping and optical paths."""
    boxes, cylinders = [], []
    rows = reader.collider_instances(tick) if assets is None else assets.collider_instances(tick,columns=reader)
    for row in rows:
        p,q,scale,size,axis = row
        q = np.asarray(q,dtype=float)
        q /= np.linalg.norm(q)
        v = q[:3]
        axes = np.eye(3)
        axes += 2*np.cross(v,np.cross(v,axes)+q[3]*axes)
        if isinstance(size,memoryview):
            vertices = np.asarray(size).reshape(-1,3)*scale
            lo,hi = vertices.min(0),vertices.max(0)
            mid = .5*(lo+hi)
            half = np.maximum(.5*(hi-lo),np.finfo(float).eps)
            # Keep the pose first, as for primitives. Dimensionless
            # corners survive world-to-contour rescaling unchanged.
            rows = np.zeros((1+len(vertices)//3,16))
            # The bounds centre can move when a distant triangle
            # deforms. Retain its offset from the translating origin.
            rows[1,:3] = mid @ axes
            rows[0,:15] = np.vstack((p+rows[1,:3],half,axes)).ravel()
            rows[0,15] = 1-len(rows)
            rows[1:,6:15] = ((vertices-mid)/half).reshape(-1,9)
            rows[1:,15] = -1
            cylinders.append(rows)
            if poses is not None:
                poses.append((getattr(row,"key",None),rows.ravel()))
            continue
        scale = np.abs(scale)
        if axis is None:
            boxes.append(np.vstack((p,scale*size,axes)))
            if poses is not None:
                pose = np.append(boxes[-1],0.)
                if _aligned(boxes[-1]):
                    pose[6:15] = np.rint(pose[6:15])
                poses.append((getattr(row,"key",None),pose))
            if slab_keys is not None and _aligned(boxes[-1]):
                slab_keys.append(getattr(row,"key",None))
        else:
            # Same circular section as the collider service. Store the
            # cylinder axis last regardless of its local axis in the asset.
            order = [(axis+1)%3,(axis+2)%3,axis]
            radius = size[0]*max(scale[order[:2]])
            cylinders.append(np.vstack((p,(radius,radius,size[1]*scale[axis]),axes[order])))
            if poses is not None:
                poses.append((getattr(row,"key",None),np.append(cylinders[-1],1.)))
    return boxes, cylinders


def aligned_frames(solids):
    return [np.vstack(((lo+hi)*.5,(hi-lo)*.5,np.eye(3))) for lo,hi in np.asarray(solids)]


def _aligned(frame):
    axes = frame[2:]
    return np.max(abs(axes - np.rint(axes))) <= 1e-6


def body_cuts(boxes, cylinders):
    # Oriented cuts use the same five rows as the optical path, plus
    # a flag for the circular section. Aligned boxes use exact free slabs.
    cuts = [np.append(b,0.) for b in boxes if not _aligned(b)]
    for c in cylinders:
        if c.shape[1]==16:
            cuts.extend(c)
        else:
            cuts.append(np.append(c,1.))
    return np.asarray(cuts, dtype="<f8").reshape(-1,16)


def aligned_cuts(frames):
    boxes = []
    for frame in frames:
        p,axes = frame[0],frame[2:]
        # A signed permutation of local axes still gives an aligned box.
        if not _aligned(frame):
            continue
        half = frame[1] @ abs(np.rint(axes))
        boxes.append((p-half,p+half))
    return boxes


def frame_cuts(reader, tick, row, slab_keys=None, poses=None):
    """Return optical walls, slab cuts and oriented cuts for the same tick."""
    if "solids" in row:
        walls, cylinders = aligned_frames(row["solids"][tick]), []
        if slab_keys is not None:
            # Authored collider arrays follow the same object list at
            # every tick. Negative indices cannot alias uint64 piece IDs.
            indices = row["solid_ids"][tick] if "solid_ids" in row else range(len(walls))
            slab_keys.extend(-1-i for i in indices)
    else:
        walls, cylinders = collider_frames(reader,tick,slab_keys=slab_keys,poses=poses)
    if "receiver_assets" in row:
        boxes, drums = collider_frames(reader,tick,assets=row["receiver_assets"],slab_keys=slab_keys,poses=poses)
        walls.extend(boxes)
        cylinders.extend(drums)
    return walls, aligned_cuts(walls), body_cuts(walls,cylinders)


class Receivers:
    """Cuts for one tick and the identities needed to measure wall motion."""
    def __init__(self,reader,tick,row):
        keys,poses = [],[]
        self.walls,self.solids,self.bodies = frame_cuts(reader,tick,row,keys,poses)
        # Authored slabs come first. A rigid box is still tracked by piece
        # even when its rotation happens to give an axis-aligned cut.
        count = len(row["solids"][tick]) if "solids" in row else 0
        self.boxes = self.solids[:count]
        self.keys = keys[:count]
        self.poses = poses
        self.frames = [pose for _,pose in poses]

    def history(self):
        return (dict(zip(self.keys,self.boxes,strict=True)),
                {key:pose for key,pose in self.poses if key is not None})

    def motion(self,previous,dt):
        # Keep clipping at the authored pose, without a motion interval.
        if previous is None or dt==0:
            return None,None
        slabs,bodies = previous
        rates = _slab_motion(self.keys,self.boxes,slabs,dt) if slabs and self.boxes else None
        old = [bodies.get(key,pose) for key,pose in self.poses]
        moved = any(not np.array_equal(a,b) for a,b in zip(old,self.frames))
        return rates,(old,dt) if moved else None


def _slab_motion(keys,solids,previous,dt):
    """Normal motion of both ends of each interval, including rescaling."""
    speeds = []
    for key,box in zip(keys,solids,strict=True):
        if key is None or key not in previous:
            speeds.append(np.zeros((2,3)))
        else:
            speeds.append((np.asarray(box)-previous[key])/dt)
    return speeds if np.any(speeds) else None


# A wet optical interface sits this far inside the receiver, in cells.
_WET_INSET = .001


def _analytic_plane(xyz,body):
    """Local unit normal and signed distance to a box or drum face."""
    local = (xyz-body[:3]) @ body[6:15].reshape(3,3).T
    normal = np.zeros_like(local)
    if not body[15]:
        distance = abs(local)-body[3:6]
        face = np.arange(len(local)),distance.argmax(axis=1)
        normal[face] = np.where(local[face]>=0,1.,-1.)
        return normal,distance[face]
    radius = np.hypot(local[:,0],local[:,1])
    radial = radius-body[3]
    axial = abs(local[:,2])-body[5]
    rim = radial>axial
    normal[rim,:2] = local[rim,:2]/np.maximum(radius[rim,None],1.e-30)
    normal[~rim,2] = np.where(local[~rim,2]>=0,1.,-1.)
    return normal,np.maximum(radial,axial)


def _support_plane(xyz,body,old=None,dt=None,support=mesh_support):
    """Outward normal, clearance and normal speed at the same wall feature."""
    if body[15]<0:
        normal,gap,travel = support(xyz,body,old)
        return normal,gap,None if old is None else travel/dt
    local,gap = _analytic_plane(xyz,body)
    normal = local @ body[6:15].reshape(3,3)
    if old is None:
        return normal,gap,None
    # Subtract the two clearances in a translating frame. Use today's
    # feature even if a different cap or side was closer last tick.
    offset = xyz-body[:3]
    axes = old[6:15].reshape(3,3)
    before = (offset*(local @ axes)).sum(axis=1)-abs(local) @ old[3:6]
    if body[15]:
        rim = local[:,2]==0
        xy = offset[rim] @ axes[:2].T
        before[rim] = np.hypot(xy[:,0],xy[:,1])-old[3]
    speed = normal @ ((body[:3]-old[:3])/dt)+(before-gap)/dt
    return normal,gap,speed


def _slab_speed(normal,rates):
    low,high = rates
    return (normal*np.where(normal>0,high,low)).sum(axis=1)


def _wall_speed(poses,travel,slabs,h,gravity,support=mesh_support):
    """Release when the water can clear the optical inset against gravity."""
    drift = np.sqrt(2*gravity*_WET_INSET*h)
    if slabs is None and travel is None:
        return lambda walls,xyz: drift

    def sample(walls,xyz):
        speed = np.zeros(len(walls))
        for i in np.unique(walls):
            if slabs is not None and i<len(slabs):
                mask = walls==i
                speed[mask] = _slab_speed(_support_plane(xyz[mask],poses[i])[0],slabs[i])
            elif travel is not None and not np.array_equal(poses[i],travel[0][i]):
                mask = walls==i
                speed[mask] = _support_plane(xyz[mask],poses[i],travel[0][i],travel[1],support)[2]
        return speed+drift

    return sample


def _chord_depth(x,normal,triangles):
    """Cover a wet triangle's midpoint error on each tangent plane."""
    depth = np.zeros(len(x))
    for j in range(3):
        a,b = triangles[:,j-1],triangles[:,j]
        delta = x[b]-x[a]
        cosine = (normal[a]*normal[b]).sum(axis=1)
        rise = np.maximum((normal[a]*delta).sum(axis=1),-(normal[b]*delta).sum(axis=1))
        extra = np.where(cosine>.9,.5*rise/np.maximum(cosine,.9),0)
        np.maximum.at(depth,a,extra)
        np.maximum.at(depth,b,extra)
    return depth


def _wet_boundary(coords,faces,velocity,h,owner,frames,motion,slab_motion=None,support=mesh_support):
    """Seat pinned vertices just inside solid walls and carry them through the shutter."""
    wet = np.flatnonzero(owner>=0)
    if not len(wet):
        return
    # Group once for all receivers. Only triangulated walls can form
    # concave folds that require extra overlap along a wet edge.
    curved = np.array([body[15]<0 for body in frames]+[False])
    triangles = faces[curved[owner[faces[:,0]]]]
    labels = owner[triangles[:,0]]
    order = labels.argsort()
    labels,triangles = labels[order],triangles[order]
    index = np.full(len(coords),-1,"i")
    wet = wet[owner[wet].argsort()]
    for ids in np.split(wet,np.flatnonzero(np.diff(owner[wet]))+1):
        i = owner[ids[0]]
        body = frames[i]
        old = dt = None
        if motion is not None and not np.array_equal(body,motion[0][i]):
            old,dt = motion[0][i],motion[1]
        xyz = coords[ids].astype(float)
        normal,gap,speed = _support_plane(xyz,body,old,dt,support)
        # At a crease a whole quad can share a supporting plane. Use
        # each vertex's own foot, within the physical contact range.
        keep = abs(gap)<=.22*h
        if not keep.any():
            continue
        ids,normal = ids[keep],normal[keep]
        foot = xyz[keep]-gap[keep,None]*normal
        if velocity is not None:
            slip = (velocity[ids]*normal).sum(axis=1)
            if slab_motion is not None and i<len(slab_motion):
                slip -= _slab_speed(normal,slab_motion[i])
            elif speed is not None:
                slip -= speed[keep]
            velocity[ids] -= slip[:,None]*normal

        depth = _WET_INSET*h
        if curved[i]:
            start,end = labels.searchsorted([i,i+1])
            index[ids] = np.arange(len(ids))
            local = index[triangles[start:end]]
            index[ids] = -1
            local = local[(local>=0).all(axis=1)]
            depth = depth+np.minimum(.04*h,_chord_depth(foot,normal,local))
            step = depth[:,None]*normal
            distance = support(foot-2*step,body)[1]
        else:
            step = depth*normal
            distance = _analytic_plane(foot-2*step,body)[1]
        # Leave open sheets and solids thinner than the overlap alone.
        inside = distance < -depth
        coords[ids[inside]] = (foot-step)[inside]


def wet_contacts(boxes,frames,motion,body_motion,voxel,gravity):
    """Map receiver motion to contour order for both playback and export."""
    poses = [np.append(b,0.) for b in aligned_frames(boxes)]
    if isinstance(frames,np.ndarray):
        frames = [body for _,body in _bodies(frames)]
        order = range(len(frames))
    else:
        # The contour numbers aligned boxes, oriented boxes, then curved
        # shapes. Apply this tick's permutation to both poses.
        def kind(j):
            body = frames[j]
            if body[15]:
                return 2
            return int(not _aligned(body[:15].reshape(5,3)))
        order = sorted(range(len(frames)),key=kind)
    poses.extend(frames[j] for j in order)
    travel = None
    if body_motion is not None:
        before,dt = body_motion
        travel = poses[:len(boxes)]+[before[j] for j in order],dt

    def contacts(support):
        def finish(coords,faces,velocity,owner):
            _wet_boundary(coords,faces,velocity,voxel,owner,poses,travel,motion,support)
        return _wall_speed(poses,travel,motion,voxel,gravity,support),finish

    return contacts


def box_colliders(reader, tick, *, assets=None):
    """World-space cuts for analytic collision boxes aligned with the raster."""
    return aligned_cuts(collider_frames(reader,tick,assets=assets)[0])


def ligament_count(weight):
    """Fastest growing wavelengths on a cell-long cylinder of volume weight*h³/8."""
    neck = np.sqrt(weight/(8*np.pi))
    return np.clip(np.floor(.5+1/(9.02*neck)),1,512)


def carrier_count(weight, radii, specific_weight):
    """Solver constituents before sustained wind breakup."""
    counts = ligament_count(weight)
    ratio = radii*np.sqrt(specific_weight/.072)
    return np.maximum(counts, np.minimum(512, np.ceil(ratio**3)))


def _mix(x):
    x = (x^(x>>30))*np.uint64(0xbf58476d1ce4e5b9)
    x = (x^(x>>27))*np.uint64(0x94d049bb133111eb)
    return x^(x>>31)


def drop_ids(ids, slot):
    return _mix(ids+np.uint64(0xa0761d6478bd642f))+slot.astype("u8")


def _offset(ids, slot, count):
    # Opposite pairs in a uniform ball. An odd last drop stays at the centre.
    key = _mix(ids+np.uint64(0x9e3779b97f4a7c15))+np.uint64(3)*(slot//2).astype("u8")
    u, v, w = ((_mix(key+i)>>11)*2.**-53 for i in range(3))
    z = 2*u-1
    xy = np.sqrt(1-z*z)
    angle = 2*np.pi*v
    distance = np.cbrt(w)*(1-2*(slot%2))*((slot^1)<count)
    return np.stack((xy*np.cos(angle),xy*np.sin(angle),z),axis=-1)*distance[...,None]


def drop_batches(ids, radii, counts):
    """Yield complete sets by count, indexed into the original parcel order."""
    # Villermaux & Bossa (2009), before Eq. 13: gamma n=4 for one corrugated ligament.
    counts = counts.astype(np.intp)
    order = np.argsort(counts,kind="stable")
    for n,start,length in zip(*np.unique(counts[order],return_index=True,return_counts=True)):
        rows = order[start:start+length]
        if n==1:
            yield rows,radii[rows,None].astype(float)
            continue
        slot = np.arange(n,dtype="u8")
        # Keep temporary draws bounded even for a whole sheet of 512s.
        for batch in np.array_split(rows,1+len(rows)*n//262144):
            key = _mix(ids[batch,None]+np.uint64(0xa0761d6478bd642f))+slot*np.uint64(0xe7037ed1a0b428db)
            product = np.ones(key.shape)
            for j in range(1,5):
                bits = _mix(key+np.uint64((j*0x9e3779b97f4a7c15)%(1<<64)))
                product *= ((bits>>12).astype(float)+.5)*2.**-52
            # Round the variate before normalizing. Vector log kernels can
            # differ in the last bit when a parcel moves within a batch.
            draw = -np.log(product).astype("f").astype(float)
            draw *= (radii[batch]/np.cbrt((draw*draw*draw).sum(axis=1)))[:,None]
            yield batch,draw


MIST_RADIUS = .0001
# Slots 0..511 belong to individual drops, even as the fine fraction changes.
MIST_SLOT = 512


def mist_share(draw):
    """One sphere with the combined volume of the fine drops in each row."""
    small = draw <= MIST_RADIUS
    radius = np.cbrt(np.where(small, draw**3, 0.).sum(axis=1))
    return small, radius, small.sum(axis=1, dtype=np.int32)


def drop_radii(ids, radii, counts):
    """Ragged rows in parcel order. The cubic mean is fixed by the carrier."""
    counts = counts.astype(np.intp)
    start = counts.cumsum()-counts
    result = np.empty(counts.sum())
    for rows,draw in drop_batches(ids,radii,counts):
        result[start[rows,None]+np.arange(draw.shape[1])] = draw
    return result


_Flight = namedtuple("_Flight","ids age counts speed exposure travel recoil")


def spray_cloud(points, voxel, ids=None, previous=None, dt=None, specific_weight=9810.):
    """Carry only unresolved motion between samples of the same flight."""
    spray = (points[:,3]>0)&(points[:,7]!=0)
    tips = points[spray]
    keys = ids[spray] if ids is not None else None
    age = abs(tips[:,7])
    radii = particle_radii(tips[:,3],voxel)
    counts = carrier_count(tips[:,3],radii,specific_weight)
    speed = np.linalg.norm(tips[:,4:7],axis=1)
    exposure = np.zeros(len(tips))
    travel = np.zeros(len(tips))
    if previous is not None:
        _, now, then = np.intersect1d(keys,previous.ids,assume_unique=True,return_indices=True)
        # IDs survive a landing. Age must advance by the entire clock
        # interval, up to float accumulation over the solver substeps.
        flying = np.isclose(age[now],previous.age[then]+dt,rtol=1.e-5,atol=0)
        now, then = now[flying], then[flying]
        counts[now] = previous.counts[then]
        travel[now] = previous.travel[then]

    # Linearise sphere drag transverse to the carrier about its
    # measured speed. Schiller-Naumann, as for resolved flights, with
    # the Stokes relaxation rate at zero slip. For a fixed carrier
    # the displacement and its velocity integrate exactly together.
    size = radii/np.cbrt(counts)
    recoil = np.sqrt((.072/1000)/size)
    elapsed = age.copy()
    flow = speed.copy()
    if previous is not None:
        elapsed[now] = dt
        recoil[now] = previous.recoil[then]
        flow[now] = .5*(speed[now]+previous.speed[then])
    mu = 1.81e-5
    re = 2*size*1.225*flow/mu
    cd_re = np.where(re<1000,24*(1+.15*re**.687),.44*re)
    rate = .1875*mu*cd_re/(1000*size**2)
    travel += recoil*(-np.expm1(-rate*elapsed))/rate
    recoil *= np.exp(-rate*elapsed)

    # Air breakup needs a sustained diameter-based Weber number above
    # 12 for one deformation time D sqrt(rho_l/rho_g)/U. Integrate only
    # supercritical intervals. New daughters start with the existing
    # cloud width, and their own recoil from this instant forward.
    diameter = 2*size
    ratio = 1.225*speed**2*diameter/(12*.072)
    if previous is not None:
        exposure[now] = previous.exposure[then]
        elapsed[now[1.225*previous.speed[then]**2*diameter[now] <= 12*.072]] = 0
    exposure += flow*elapsed/(diameter*np.sqrt(1000/1.225))
    exposure[ratio<=1] = 0
    split = (exposure>=1)&(counts<512)
    counts[split] = np.minimum(512,np.ceil(counts[split]*ratio[split]**3))
    exposure[split] = 0
    recoil[split] = np.sqrt((.072/1000)*np.cbrt(counts[split])/radii[split])
    return _Flight(keys,age,counts,speed,exposure,travel,recoil)


def particle_radii(weight, voxel):
    """Positive spray weights encode volume in marker units, negative weights encode air area."""
    return np.where(weight > 0, voxel*.5*np.cbrt(3*weight/(4*np.pi)),
                    np.sqrt(np.maximum(-weight, 0)/np.pi))


_REGION_SAMPLES = 32_000_000


class _Raster:
    def __init__(self, shape, tiles):
        self.shape = shape
        self.meshes = ()
        self.blocks = [grid for grid, *_ in tiles]
        self.addresses = (ctypes.c_void_p * len(tiles))(*(g.ctypes.data for g in self.blocks))
        self.layout = np.array([(*g.shape, *origin, *low, *high)
                                for g, origin, low, high in tiles], dtype="<i4")


def _contour(grid, level):
    if isinstance(grid, np.ndarray):
        grid = np.ascontiguousarray(grid, dtype="<f4")
        grid = _Raster(grid.shape, [(grid, (0,)*3, (-1,)*3, grid.shape)])
    from .physika_vsim import _native
    native = _native()
    fn = _kernels()["contour"]
    volume = ctypes.c_double()
    ptr = fn(grid.addresses, grid.layout, len(grid.blocks), level, ctypes.byref(volume),
             (ctypes.c_void_p*len(grid.meshes))(*grid.meshes),len(grid.meshes))
    if not ptr:
        raise ValueError("Cannot allocate liquid surface")
    try:
        n, m = (ctypes.c_uint32 * 2).from_address(ptr)
        xyz = np.ctypeslib.as_array((ctypes.c_double * (3*n)).from_address(ptr+8)).copy()
        quads = np.ctypeslib.as_array((ctypes.c_int32 * (4*m)).from_address(ptr+8+24*n)).copy()
        return (xyz.reshape(-1, 3), np.empty((0, 3), "i"), quads.reshape(-1, 4)), volume.value
    finally:
        native.physika_free(ptr)


def _free_slabs(domain,solids,r):
    free = [(domain[0]+r,domain[1]-r)]
    for lo,hi in solids:
        free = [piece for a,b in free for piece in subtract(a,b,lo-r,hi+r)]
    if not free:
        raise ValueError("No space for a liquid sample between solid boundaries.")
    return free


def _project(vertices,bounds,solids,radii=None,bodies=()):
    # Project onto the complement of the union. Resolving the nearest
    # face of each obstacle in turn can push a point through the floor.
    if not len(vertices):
        return
    radius = 0. if radii is None else radii[:,None]
    if bounds is not None:
        if radii is not None and (bounds[1]-bounds[0]<2*radius).any():
            raise ValueError("Liquid drop diameter exceeds the space between boundaries.")
        np.clip(vertices,bounds[0]+radius,bounds[1]-radius,out=vertices)
    if not solids and not len(bodies):
        return
    # Inflate each obstacle by the drop radius. A whole unresolved
    # octahedron moves together, preserving its volume. Only split
    # drops by radius near a potential contact.
    inside = np.zeros(len(vertices),bool)
    for lo,hi in solids:
        inside |= ((vertices>lo-radius)&(vertices<hi+radius)).all(axis=1)
    bodies = np.ascontiguousarray(bodies,dtype="<f8").reshape(-1,16)
    for _,body in _bodies(bodies):
        extent = body[3:6] @ abs(body[6:15].reshape(3,3))
        inside |= (abs(vertices-body[:3])<extent+np.sqrt(3.)*radius).all(axis=1)
    hits = np.flatnonzero(inside)
    if not len(hits):
        return
    domain = bounds if bounds is not None else np.array([[-np.inf]*3,[np.inf]*3])
    for r in ([0.] if radii is None else np.unique(radii[hits])):
        rows = hits if radii is None else hits[radii[hits]==r]
        free = np.ascontiguousarray(_free_slabs(domain,solids,r), dtype="<f8")
        p = np.ascontiguousarray(vertices[rows],dtype="<f8")
        if not _kernels()["project"](p,len(p),free,len(free),bodies,len(bodies),r):
            raise ValueError("Cannot project liquid drops.")
        vertices[rows] = p


def _fit_region(vertices,quads,target,domain,solids,free,bodies,limit,epsilon,pitch,contact,flow=None):
    kernels = _kernels()
    mesh = vertices,len(vertices),quads,len(quads)
    solids = np.ascontiguousarray(solids,dtype="<f8").reshape(-1,2,3)
    free = np.ascontiguousarray(free,dtype="<f8").reshape(-1,2,3)
    cuts = domain,solids,len(solids),free,len(free),bodies,len(bodies)
    contact.fill(-1)
    proposal = np.empty((0,3))
    if flow is not None and pitch and (len(solids) or len(bodies)) and len(quads):
        markers,velocity,origin,step,ids,wall_speed = flow
        # Reserve at most 14 MiB for the seven doubles per proposal.
        receivers = len(solids)+sum(1 for _ in _bodies(bodies))
        batch = max(1,min(len(vertices),262144//receivers))
        buffer = np.empty((batch*receivers,7))
        proposal = np.empty_like(vertices)
        handle = kernels["contacts"](*mesh,*cuts,pitch,markers,velocity,len(markers))
        if not handle:
            raise ValueError("Cannot index liquid surface contacts.")
        try:
            for start in range(0,len(vertices),batch):
                count = min(batch,len(vertices)-start)
                size = kernels["candidates"](handle,start,count,buffer,len(buffer))
                if size<0:
                    raise ValueError("Cannot locate liquid surface contacts.")
                if not size:
                    continue
                rows = buffer[:size]
                rates = 0.
                if wall_speed is not None:
                    walls = np.asarray(ids)[rows[:,1].astype(int)]
                    rates = wall_speed(walls,(rows[:,2:5]+origin)*step)
                # Rows are nearest first within each vertex. Discard departing
                # receivers before assigning the closest continuing contact.
                wet = np.flatnonzero(rows[:,5]<=rates)
                if len(wet):
                    first = wet[np.r_[True,np.diff(rows[wet,0])!=0]]
                    at = rows[first,0].astype(int)
                    contact[at] = rows[first,1]
                    proposal[at] = rows[first,2:5]
        finally:
            kernels["release_contacts"](handle)
    volume = ctypes.c_double()
    if not kernels["fit"](*mesh,target,*cuts,limit,epsilon,proposal,contact,ctypes.byref(volume)):
        raise ValueError("Cannot fit liquid contour.")
    return volume.value


def _polygons(grid,target,peak,bounds,solids,bodies,samples=3,flow=None):
    # Adjust the density contour, preserving marker locations. Use a
    # bracketed secant search since topology can change between contours.
    if not target:
        vertices,tris,quads = _contour(grid, .5)[0]
        return vertices,tris,quads,np.full(len(vertices),-1,"i")
    low,high = 0.,float(peak)
    level = min(.5, high*.95)
    previous = best = None
    for iteration in range(12):
        polygons, volume = _contour(grid, level)
        error = volume-target
        if best is None or abs(error)<best[0]:
            best = abs(error),polygons
        if abs(error)<=.003*target:
            break
        if error>0:
            low = level
        else:
            high = level
        guess = level+.05*np.sign(error)
        if previous:
            guess = ((low+high)/2 if previous[1]==error else
                     level-error*(level-previous[0])/(error-previous[1]))
        previous = level,error
        # A tiny drop can cross a topology change with a steep volume
        # gradient. Force bracket contraction when secant steps stall.
        margin = .1*(high-low) if iteration>=4 else 0.
        level = guess if low+margin<guess<high-margin else (low+high)/2
    if not len(best[1][0]):
        raise ValueError("Source too small for liquid surface resolution.")
    # At a topology transition the polygon volume can jump across the
    # target. Finish the fit in vertex space along the volume gradient,
    # keeping displacements local even for widely separated components.
    vertices,tris,quads = best[1]
    # Keep clipped coordinates in the precision of the boundary planes.
    # Rounding inward to float32 would mark a pinned face as free again.
    vertices = vertices.astype(float)
    contact = np.full(len(vertices),-1,"i")
    if bounds is not None or len(solids) or len(bodies) or best[0]>.003*target:
        domain = np.asarray(bounds if bounds is not None else [[-np.inf]*3,[np.inf]*3],dtype="<f8")
        free = _free_slabs(domain,solids,0.)
        limit = min(2**31-1, int(np.ceil(4*np.linalg.norm(grid.shape))))
        # Use the same minimum bulk volume as the raster opening.
        # Even one marker can produce a whole quad on a thin plate.
        pitch = samples if target>=samples**3 else 0.
        volume = _fit_region(vertices,quads,target,domain,solids,free,bodies,limit,
                             np.spacing(float(max(grid.shape))),pitch,contact,flow)
        if abs(volume-target)>.003*target:
            warnings.warn(f"Liquid component volume residual {volume/target-1:+.3%}",RuntimeWarning)
    return vertices,tris,quads,contact


def _mesh_planes(box, inward):
    # Pick representable boundary planes before fitting. Rounding the
    # fitted vertices to float32 can then never cross these planes.
    exact = np.asarray(box,float)
    if exact.shape!=(2,3):
        raise ValueError("Expected two liquid boundary corners.")
    planes = exact.astype("f")
    sign = np.array([[1.],[-1.]]) * (1 if inward else -1)
    wrong = sign*planes < sign*exact
    np.nextafter(planes,(sign*np.inf).astype("f"),out=planes,where=wrong)
    return planes.astype(float)


def surface(points, voxel, smoothing=4, samples=3, bounds=None, solids=(), bodies=()):
    return surface_frame(points, voxel, smoothing, samples, bounds, solids, bodies)[:2]


def _mesh_crossings(xyz, body, axis, at, side):
    # Only the gap between facing layers can separate them. Extending
    # the probes across the whole mesh would count the far walls of
    # a channel, even when the markers share the same open interval.
    low,high = at[~side].max(),at[side].min()
    xyz = np.ascontiguousarray(xyz,dtype="<f8")
    crossed = np.empty(len(xyz),bool)
    if not _kernels()["crossings"](body,body.size//16,xyz,len(xyz),axis,low,high,crossed):
        raise ValueError("Cannot locate liquid mesh crossings.")
    return crossed


def _sheet_regions(markers, bodies, h, group=None):
    """Yield marker indices on each face of a spanning plate before grouping drops."""
    if group is None:
        group = np.arange(len(markers),dtype="<i4")
    if not len(bodies) or len(group)==1:
        yield group,()
        return
    axes = bodies[:,6:15].reshape(-1,3,3)
    thin = np.where(bodies[:,15]>0,2,bodies[:,3:6].argmin(1))
    normals = axes[np.arange(len(thin)),thin]
    depths = bodies[np.arange(len(thin)),thin+3]
    headers = np.fromiter((i for i,_ in _bodies(bodies)),dtype=int)
    candidates = headers[depths[headers]<h]
    pending = [(group,(),candidates)]
    while pending:
        rows,planes,possible = pending.pop()
        if len(rows)>1 and len(possible):
            points = markers if len(rows)==len(markers) else markers[rows,:4]
            lo,hi = points[:,:3].min(0).astype(float),points[:,:3].max(0).astype(float)
            # A plane that misses this box cannot split a descendant.
            # Reconsider shorter foils after a split at a T junction.
            n = normals[possible]
            dist = np.einsum("ij,ij->i",n,bodies[possible,:3]-(lo+hi)*.5)
            possible = possible[abs(dist)<=abs(n) @ ((hi-lo)*.5)]
        else:
            possible = ()
        outer = None
        for i in possible:
            body,axis = bodies[i],thin[i]
            if body[15]<0:
                # A receiver that misses an extreme wet marker
                # cannot partition the whole connected sheet.
                if outer is None:
                    xyz = points[:,:3]
                    outer = xyz[np.r_[xyz.argmin(0),xyz.argmax(0)]]
                ends = (outer-body[:3]) @ axes[i].T
                if any((abs(ends[:,k])>body[3+k]).any() for k in range(3) if k!=axis):
                    continue
            p = (points[:,:3]-body[:3]) @ axes[i].T
            side = p[:,axis]>=0
            if side.all() or not side.any():
                continue
            half = body[3:6]
            if body[15]<0:
                if (p.min(0)>half).any() or (p.max(0)<-half).any():
                    continue
                mesh = bodies[i:i+1-int(body[15])]
                inside = _mesh_crossings(points[:,:3],mesh,axis,p[:,axis],side)
                # A centre line can cross the plate while the two
                # supports still meet beyond the end of the receiver.
                radius = h*.5*np.cbrt(.75*(points[:,3] if points.shape[1]>3 else 1.))
                for k in range(3):
                    if k!=axis:
                        inside &= abs(p[:,k])+radius<=half[k]
            elif body[15]:
                inside = np.hypot(p[:,0],p[:,1])<=half[0]
            else:
                inside = np.logical_and.reduce([abs(p[:,k])<=half[k] for k in range(3) if k!=axis])
            if not inside.all():
                # The broad phase can group a remote drop with two
                # layers. Separate only across a full empty voxel.
                if not inside.any() or side[inside].all() or not side[inside].any():
                    continue
                near = p[inside]
                far = p[~inside]
                if not ((far<near.min(0)-h)|(far>near.max(0)+h)).any(1).all():
                    continue
                pending.append((rows[~inside],planes,possible))
                rows,side = rows[inside],side[inside]
            others = possible[possible!=i]
            for keep,sign in ((~side,-1),(side,1)):
                pending.append((rows[keep],planes+((i,sign),),others))
            break
        else:
            yield rows,planes


def _sheet_bodies(bodies, planes, h):
    # Defer receiver copies until the sheet is fitted. Mesh partitions
    # retain the original receiver. Only primitive slabs need a dry side.
    if not planes:
        return bodies
    backing = bodies.copy()
    for i,sign in planes:
        if bodies[i,15]<0:
            continue
        axis = 2 if bodies[i,15]>0 else bodies[i,3:6].argmin()
        backing[i,:3] -= sign*h*bodies[i,6:15].reshape(3,3)[axis]
        backing[i,3+axis] += h
    return backing


def material_rows(xyz, ids, voxel):
    """Initial neighbours stay fixed as the fill stretches and rows are culled."""
    if xyz.shape!=(len(ids),3) or np.any(ids[1:]<=ids[:-1]):
        raise ValueError("Invalid initial liquid marker order.")
    links = np.empty((len(ids),3),"<i4")
    if not _kernels()["rows"](xyz,len(ids),voxel,links):
        raise ValueError("Cannot index liquid marker rows.")
    return (ids,links) if links.max(initial=-1)>=0 else None


def material_chords(rows, ids, primary, voxel, pools):
    initial,links = rows
    if len(ids)!=len(primary) or pools.shape!=(len(ids),):
        raise ValueError("Invalid liquid marker IDs.")
    xyz = np.ascontiguousarray(primary[:,:3],dtype="<f4")
    chord = np.empty((len(xyz),9),"<f4")
    if not _kernels()["chords"](links,initial,len(initial),ids,xyz,len(ids),voxel,pools,chord):
        raise ValueError("Cannot measure liquid marker spacing.")
    return chord if chord.any() else None


def surface_frame(points, voxel, smoothing, samples, bounds, solids, bodies, contacts=None,
                  material=None, ids=None, *, transfer=surface_velocity):
    """Fit the skin with marker motion and optionally transfer velocity to vertices."""
    bodies = np.asarray(bodies,dtype="<f8")
    if bodies.size == 0:
        bodies = np.empty((0,16))
    if (bodies.ndim!=2 or bodies.shape[1]!=16 or not np.isfinite(bodies).all()
            or (bodies[bodies[:,15]>=0,3:6]<=0).any()):
        raise ValueError("Invalid liquid collision frames.")
    physical = bodies
    # Bound the final float32 conversion in every normal direction,
    # as _mesh_planes does for axis-aligned surfaces.
    if len(bodies):
        bodies = bodies.copy()
        extent = np.einsum("ni,nij->nj",bodies[:,3:6],abs(bodies[:,6:15].reshape(-1,3,3)))
        ulp = np.spacing((abs(bodies[:,:3])+extent).astype("f")).astype(float)
        pad = .5*np.linalg.norm(ulp,axis=1)
        for i,body in _bodies(bodies):
            if body[15]<0:
                # Store a distance in the first triangle row. Resizing
                # a hollow mesh would enlarge its cavity as well.
                bodies[i+1,3] = pad[i]
            else:
                bodies[i,3:6] += pad[i]
    points = np.asarray(points)
    if points.ndim!=2 or points.shape[1]<3 or not len(points) or not (voxel>0 and samples>0 and smoothing>=0):
        raise ValueError("Invalid liquid surface dimensions.")
    xyz = np.ascontiguousarray(points[:,:3],dtype="<f8")
    weight = points[:,3] if points.shape[1]>3 else np.ones(len(points))
    if not np.isfinite(weight).all() or (weight<=0).any():
        raise ValueError("Expected positive finite water weights.")
    labels = np.empty(len(points),"<i4")
    fn = _kernels()["components"]
    pitch = float(np.float32(voxel))
    radii = .5*np.cbrt(.75*weight.astype(float))
    if not fn(xyz,len(points),pitch,radii,labels):
        raise ValueError("Cannot index liquid surface components.")
    del xyz, radii
    # Split indices, so each donor keeps its own material axes without
    # packing a second frame of positions, velocities and nine offsets.
    if labels.any():
        order = np.argsort(labels,kind="stable").astype("<i4")
        groups = np.split(order,np.flatnonzero(np.diff(labels[order]))+1)
    else:
        groups = [np.arange(len(points),dtype="<i4")]
    # A separating slab may be thinner than a raster cell. Split before
    # filtering, and fit each side against its own face of the slab.
    limits = _mesh_planes(bounds,True) if bounds is not None else np.array([[-np.inf]*3,[np.inf]*3])
    solids = [_mesh_planes(box,False) for box in solids]
    regions = [(g,limits) for g in groups]
    for lo,hi in solids:
        split = []
        for g,box in regions:
            xyz = points[:,:3] if len(g)==len(points) else points[g,:3]
            a,b = xyz.min(0),xyz.max(0)
            covered = (a>=lo)&(b<=hi)
            if covered.sum()==2:
                axis = int(np.argmin(covered))
                left,right = xyz[:,axis]<=lo[axis],xyz[:,axis]>=hi[axis]
                if left.any() and right.any() and (left|right).all():
                    low,high = box.copy(),box.copy()
                    low[1,axis], high[0,axis] = lo[axis],hi[axis]
                    split.extend(((g[left],low),(g[right],high)))
                    continue
            split.append((g,box))
        regions = split
    # A straight, evenly spaced stencil can still straddle separate
    # components or both faces of a plate. Label the actual fit regions
    # before allowing any transfer along a material axis.
    sheets = [(rows,box,planes) for group,box in regions
              for rows,planes in _sheet_regions(points,bodies,voxel,group)]
    chords = None
    if material is not None:
        for i,(rows,_,_) in enumerate(sheets):
            labels[rows] = i
        chords = material_chords(material,ids,points,voxel,labels)
    del labels
    coords,faces,speeds,owners = [],[],[],[]
    offset = 0
    # Disconnected pools often touch the same moving receiver. Carry
    # its shutter pair across pools, evicting older receivers on demand.
    with mesh_queries() as support:
        rates,finish = contacts(support) if contacts else (None,None)
        for rows,box,planes in sheets:
            if np.any(box[0]>=box[1]):
                raise ValueError('No representable liquid thickness between boundaries.')
            receivers = _sheet_bodies(bodies,planes,voxel)
            sheet = points if len(rows)==len(points) else points[rows]
            vertices,triangles,contact = _component(sheet,voxel,smoothing,samples,box,solids,receivers,
                                                     receivers is not bodies,rows,chords,rates)
            speed = None
            if transfer is not None and sheet.shape[1]>=7:
                speed = transfer(sheet,vertices,voxel,physical)
            if finish and (contact>=0).any():
                finish(vertices,triangles,speed,contact)
            support.end_pool()
            owners.append(contact)
            coords.append(vertices)
            faces.append(triangles+offset)
            if speed is not None:
                speeds.append(speed)
            offset += len(vertices)
    return np.vstack(coords),np.vstack(faces),np.vstack(speeds) if speeds else None,np.concatenate(owners)


def _regions(lo, shape, padding, halo):
    """Bound scratch on the lattice being filtered, even for a very sparse pool."""
    pending = [(np.arange(len(lo)),np.zeros(3,dtype=int),np.array(shape))]
    while pending:
        rows,low,high = pending.pop()
        if not len(rows):
            continue
        footprint = lo[rows]
        start = footprint.min(0) - padding
        size = footprint.max(0) - start + padding + 2
        low = np.maximum(low, start)
        high = np.minimum(high, start+size)
        if np.any(low >= high):
            continue
        if np.prod(size,dtype=float)<=_REGION_SAMPLES:
            del footprint
            yield rows,start,size,low,high
            continue
        axis = np.argmax(high-low)
        mid = (low[axis]+high[axis])//2
        if high[axis]-low[axis]<=1:
            raise ValueError("Liquid marker or filter exceeds surface raster capacity.")
        left,right = high.copy(),low.copy()
        left[axis] = right[axis] = mid
        pending.append((rows[footprint[:,axis]>=mid-halo],right,high))
        pending.append((rows[footprint[:,axis]<mid+halo],low,left))


def _backing(q, weight, micro, origin, samples):
    # Measure support on the pressure lattice before choosing fine mesh
    # tiles. Six pressure cells must never grow into six upres halos.
    sites = q + origin%samples
    sites /= samples
    shape = np.floor(sites.max(0)).astype("<i4")+2
    mass = np.ascontiguousarray(weight*(~micro)*.125,dtype="<f8")
    def measure(size, xyz, amounts):
        out = np.empty(len(xyz),"<f4")
        if not _kernels()["backing"](np.asarray(size,dtype="<i4"),xyz,amounts,len(out),out):
            raise ValueError("Cannot measure liquid backing.")
        return out
    if np.prod(shape,dtype=float)<=_REGION_SAMPLES:
        return measure(shape,sites,mass)
    lo = np.floor(sites).astype(int)
    backing = np.empty(len(q),"<f4")
    # Four-cell boxes, deposit and lookup each need their own reach.
    for rows,start,size,low,high in _regions(lo,shape,0,6):
        local = measure(size,sites[rows]-start,mass[rows])
        own = ((lo[rows]>=low)&(lo[rows]<high)).all(1)
        backing[rows[own]] = local[own]
    return backing


def _component(points, voxel, smoothing, samples, bounds, solids, bodies, split, donors, chords, wall_speed):
    # Use the same pitch as the native pressure grid and domain origin.
    voxel = float(np.float32(voxel))
    step = voxel / samples
    points = np.asarray(points)
    weight = points[:,3] if points.shape[1]>3 else np.ones(len(points))
    scale = voxel/(2*step)
    q = np.array(points[:,:3],dtype=np.float64,order="C",copy=True)
    q /= step
    if not np.isfinite(q).all() or np.abs(q).max()>2**50:
        raise ValueError("Liquid samples exceed the raster coordinate range.")
    max_radius = scale*np.cbrt(float(weight.max())*3/(4*np.pi))
    # Bound the tangential support of physika_liquid_rims too. A
    # parcel larger than a voxel can still occupy its full radius.
    extent = max(max_radius, min(2.25*max_radius, 2*scale))
    padding = max(4, smoothing+1, int(np.ceil(extent+.5))+1)
    origin = np.floor(q.min(0)).astype(int) - padding
    if split:
        # Two backed partitions can trap a sheet between sample
        # planes. Centre the local lattice on the sheet itself.
        mid = (q.min(0)+q.max(0))*.5
        origin = origin+(mid-np.floor(mid))
    q -= origin
    lo = np.floor(q).astype(int)
    shape = tuple(lo.max(0) + padding + 2)
    if max(shape) >= 2**30:
        raise ValueError("Liquid samples exceed the raster coordinate range.")
    # Reject whole receivers by their headers before building any
    # triangle index. Triangle rows are dimensionless except for pad.
    relevant,body_ids = [],[]
    for number,(_,body) in enumerate(_bodies(bodies),len(solids)):
        p = body[:3]/step-origin
        extent = body[3:6] @ abs(body[6:15].reshape(3,3))/step
        if body[15]<0 and ((p+extent<0).any() or (p-extent>shape).any()):
            continue
        relevant.append(body.reshape(-1,16))
        body_ids.append(number)
    bodies = np.vstack(relevant) if relevant else np.empty((0,16))
    receivers = list(_bodies(bodies))
    # A shared exterior half-space keeps neighbouring contact quads
    # from moving their common corner to opposite sides of a rim.
    outer = None
    for _,body in receivers:
        body[:3] = body[:3]/step-origin
        body[3:6] /= step
        if body[15]<0:
            body[19] /= step
            axes = body[6:15].reshape(3,3)
            if outer is None:
                outer = np.r_[q.argmin(0),q.argmax(0)]
            # If even the six extremal markers share no exterior
            # half-space, the rest of the pool cannot create one.
            ends = (q[outer]-body[:3]) @ axes.T
            span = scale*np.cbrt(.75*weight[outer,None])
            if (np.maximum((ends+span).min(0),(-ends+span).min(0))<body[3:6]).all():
                continue
            p = (q-body[:3]) @ axes.T
            gap = np.maximum(p.min(0),-p.max(0))-body[3:6]
            k = gap.argmax()
            thin = body[3:6].argmin()
            if gap[k]<0 and gap[thin]<=-2*body[3+thin]:
                # Only water spanning both faces can meet around a rim.
                # A layer inside a tank has no common exterior side.
                radius = scale*np.cbrt(.75*weight)
                gap = np.maximum((p+radius[:,None]).min(0),(-p+radius[:,None]).min(0))-body[3:6]
                gap[thin] = -np.inf
                k = gap.argmax()
            if gap[k]>=0:
                body[20] = np.sign(p[:,k].mean())*(k+1)
    cuts,fit_cuts,cut_ids = [],[],[]
    for number,solid in enumerate(solids):
        lower,upper = np.asarray(solid)/step-origin
        if (upper<=0).any() or (lower>=shape).any():
            continue
        # After a split the plate is already a domain boundary. Keep it
        # for contact, but cutting the density again would leave a ghost
        # lobe beyond the plate, flattened onto the wall by the fit.
        if (solid[0]>bounds[1]).any() or (solid[1]<bounds[0]).any():
            continue
        if (solid[0]<bounds[1]).all() and (solid[1]>bounds[0]).all():
            cuts.append((lower,upper))
        fit_cuts.append((lower,upper))
        cut_ids.append(number)

    # Resolve isolated sub-sample drops locally. A very short inlet tick
    # must not change the pitch of a whole existing pool.
    micro = scale*np.cbrt(weight*3/(4*np.pi)) < np.sqrt(.75)
    if micro.any():
        # Nearby samples in the inlet usually stay adjacent in storage.
        # A touching pair big enough to resolve already belongs to the
        # bulk, as does any connected component containing that pair.
        radii = scale*np.cbrt(.75*weight)
        threshold = np.sqrt(.75)**3*4*np.pi/(3*scale**3)
        # Only pairs which might hit a wall need the screened graph.
        # Keep the linear prepass even with a distant obstacle.
        blockers = list(cuts)
        for _,body in _bodies(bodies):
            reach = body[3:6] @ abs(body[6:15].reshape(3,3))
            if (body[:3]+reach>=0).all() and (body[:3]-reach<shape).all():
                blockers.append((body[:3]-reach,body[:3]+reach))
        for stride in (1,2,4,8):
            if stride>=len(q) or not micro.any():
                break
            delta = q[stride:]-q[:-stride]
            touch = np.einsum("ij,ij->i",delta,delta)<(radii[stride:]+radii[:-stride])**2
            bulk = touch & (weight[stride:]+weight[:-stride]>=threshold)
            # Only a pair containing a remaining drop can change the mask.
            bulk &= micro[stride:] | micro[:-stride]
            for lower,upper in blockers:
                indices = np.flatnonzero(bulk)
                if not len(indices):
                    break
                a,b = q[indices],q[indices+stride]
                bulk[indices] = ((np.minimum(a,b)>upper)|(np.maximum(a,b)<lower)).any(1)
            micro[stride:] &= ~bulk
            micro[:-stride] &= ~bulk
    roots = np.flatnonzero(micro).astype(np.int32)
    if len(roots):
        # A coalesced drop can reach a previously disjoint neighbor.
        # Keep original samples for groups that rejoin the raster. Only
        # merged drops need a member list. Classify singletons together.
        groups = {}
        drop_centers = q.copy()
        volumes = weight.astype(float)
        while len(roots):
            order, ends = _drop_components(drop_centers,radii,micro,roots,cuts,bodies)
            starts = np.flatnonzero(ends)
            joined = starts[np.abs(ends[starts])>starts+1]
            # Negative ends mark contact with the bulk. Check isolated
            # volumes in double precision too, since the initial marker
            # test can round below the cutoff in the input dtype.
            bulk = ends<0
            single = starts[ends[starts]==starts+1]
            bulk[single] = scale*np.cbrt(volumes[order[single]]*3/(4*np.pi))>=np.sqrt(.75)
            if not len(joined) and not bulk.any():
                break
            micro[order[bulk]] = False
            for start in np.flatnonzero(bulk):
                i = order[start]
                if i in groups:
                    micro[groups[i]] = False
            for start in joined:
                connected = order[start:abs(ends[start])]
                i = connected[0]
                group = [k for j in connected for k in groups.pop(j,(j,))]
                volume = weight[group].sum(dtype=float)
                if (ends[start]<0 or scale*np.cbrt(volume*3/(4*np.pi))>=np.sqrt(.75)
                        or np.ptp(q[group],axis=0).max()>1.):
                    micro[group] = False
                else:
                    groups[i] = group
                    drop_centers[i] = np.average(q[group],axis=0,weights=weight[group])
                    radii[i] = scale*np.cbrt(.75*volume)
                    volumes[i] = volume
            roots = order[starts]
            roots = roots[micro[roots]]
    local = None
    if bounds is not None:
        limits = np.asarray(bounds)/step-origin
        if (limits[0]>0).any() or (limits[1]<np.asarray(shape)-1).any():
            local = limits
    # Resolve a thin analytic cylinder only across opposing flows.
    widen = np.ones(len(bodies),bool)
    for i,body in _bodies(bodies):
        if body[15]>0:
            axes = body[6:15].reshape(3,3)
            if body[3]>=np.sqrt(.75) and body[5]>=abs(axes[2]).sum():
                continue   # Both directions already resolved.
            # Project actual supports, since a world-space bounding
            # box for a diagonal sheet can straddle both end caps.
            gap = np.empty(3)
            for k,axis in enumerate(axes):
                projected = q @ axis
                center = body[:3] @ axis
                gap[k] = max(projected.min()-center,center-projected.max(),0)
            widen[i] = gap[2]<=body[5] and np.hypot(*gap[:2])<=body[3]
    target = weight[~micro].sum(dtype=float)*scale**3
    minimum = samples**3 if target >= samples**3 and smoothing else 0
    if minimum and len(roots):
        at = np.floor(drop_centers[roots]).astype(int)
        touching = np.zeros(len(roots),dtype=bool)
    # The contour reads three samples beyond each end of an owned edge.
    # A footprint can reach a marker moment one more radius away.
    # The area opening follows global neighbours after rasterization.
    halo = max(padding, int(np.ceil(3*scale))) * 2 + 4
    if chords is not None:
        support_scale = _backing(q,weight,micro,origin,samples)
    tiles = []

    def rasterize(rows,start,size,low,high):
        owned = np.array([low,high],dtype="<i4")
        spans = None
        if chords is not None:
            spans = np.ascontiguousarray(chords[donors[rows]],dtype="<f4")
            spans *= support_scale[rows,None]
        field = _density(q[rows]-start, weight[rows], micro[rows],
                         scale, smoothing, size, cuts, start, meshes, owned, spans)
        for i,body in receivers:
            _cut_body(field,body,start,widen[i],owned,support)
        if minimum and len(roots):
            # Absorb traces touching the density before the opening.
            owned = np.flatnonzero(((at>=low)&(at<high)).all(1))
            for offset in np.ndindex(2,2,2):
                touching[owned] |= field[tuple((at[owned]-start+offset).T)]>0
        # Release the filter halo. Keep both sides of shared contour cells.
        begin, end = np.maximum(start,low-3), np.minimum(start+size,high+4)
        region = tuple(map(slice,begin-start,end-start))
        tiles.append((np.ascontiguousarray(field[region]), begin, low-begin, high-begin))

    with mesh_queries() as support:
        meshes = [support.index(body) for _,body in receivers if body[15]<0]
        for region in _regions(lo,shape,padding,halo):
            rasterize(*region)
        if minimum and len(roots):
            target += volumes[roots[touching]].sum(dtype=float)*scale**3
            roots = roots[~touching]
        grid = _Raster(shape, tiles)
        if minimum and not _kernels()["open"](grid.addresses, grid.layout, len(grid.blocks), minimum):
            raise ValueError("Cannot allocate liquid component filter")
        peak = max(g.max() for g in grid.blocks)
        grid.meshes = meshes
        ids = cut_ids+body_ids
        flow = None
        if ids:
            velocity = points[:,4:7] if points.shape[1]>=7 else np.zeros_like(q)
            flow = (np.ascontiguousarray(q),np.ascontiguousarray(velocity,dtype="<f8"),
                    origin,step,ids,wall_speed)
        vertices, tris, quads, contact = _polygons(grid,target,peak,local,fit_cuts,bodies,samples,flow)
        # Translate the local solids back to the unsplit physical poses.
        contact = np.asarray(ids+[-1],dtype="i")[contact]
    # Positive-inside density needs outward winding for playback.
    # Keep isolated drops separate from the bulk contour fit.
    if len(roots):
        ring = np.array([[1,0,0],[0,1,0],[-1,0,0],[0,-1,0],[0,0,1],[0,0,-1]])
        centers = (drop_centers[roots]+origin)*step
        volumes = volumes[roots]
        sizes = scale*np.cbrt(.75*volumes)
        extra = (centers/step-origin)[:,None,:]+sizes[:,None,None]*ring
        # Translate unresolved drops as units so clipping a wall does
        # not remove part of their volume.
        centres = extra.mean(1)
        _project(centres,local,cuts,sizes,bodies)
        extra = centres[:,None,:]+sizes[:,None,None]*ring
        faces = np.array([(j,(j+1)%4,4) for j in range(4)]+
                         [((j+1)%4,j,5) for j in range(4)])
        faces = faces+len(vertices)+6*np.arange(len(roots))[:,None,None]
        tris = np.vstack((tris,faces.reshape(-1,3)[:,::-1]))
        vertices = np.vstack((vertices,extra.reshape(-1,3)))
        contact = np.pad(contact,(0,6*len(roots)),constant_values=-1)
    coords = ((vertices+origin)*step).astype("f")
    # Use the same diagonal as the signed-volume fit, including on
    # non-planar quads. Both hosts receive this exact winding.
    faces = np.vstack((tris[:, ::-1], quads[:, [0, 2, 1]], quads[:, [0, 3, 2]])).astype("<i4", copy=False)
    return coords, faces, contact


def _cut_body(grid,body,origin,widen=True,owned=None,support=None):
    # Match the zero-density interior of a wall before contouring.
    # Intersect with this tile and scan by plane to bound working memory.
    p,half,axes = body[:3]-origin,body[3:6],body[6:15].reshape(3,3)
    if body[15]<0:
        extent = half @ abs(axes)+body[19]
        if (p+extent<-1).any() or (p-extent>grid.shape).any():
            return
        with mesh_queries() as local:
            handle = (support or local).index(body)
            if not _kernels()["cut_mesh"](grid,*grid.shape,np.ascontiguousarray(origin,dtype="<f8"),
                                           handle,owned.ctypes.data if owned is not None else None):
                raise ValueError("Cannot rasterize liquid collision mesh.")
        return
    if body[15] and widen:
        # A sample cube extends half its projected width along the
        # cylinder axis. Its radial reach is the furthest projected
        # corner, with opposite corners sharing a distance.
        corners = np.array([[1,1,1],[1,1,-1],[1,-1,1],[1,-1,-1]])
        radius = .5*np.linalg.norm(corners @ axes[:2].T,axis=1).max()
        # Clear an axial layer on each side. A lone zero plane near
        # one cap can leave both contour rims on that same side.
        half = np.maximum(half,[radius,radius,abs(axes[2]).sum()])
    elif not body[15]:
        half = np.maximum(half,.5*abs(axes).sum(axis=1))
    extent = half @ abs(axes)
    a,b = np.maximum(0,np.ceil(p-extent)),np.minimum(grid.shape,np.floor(p+extent)+1)
    if (a>=b).any():
        return
    x,y,z = [np.arange(lo,hi,dtype=int) for lo,hi in zip(a,b)]
    yz = ((y[:,None,None]-p[1])*axes[:,1]+(z[None,:,None]-p[2])*axes[:,2])
    for i in x:
        local = yz+(i-p[0])*axes[:,0]
        if body[15]:
            inside = ((local[:,:,0]**2+local[:,:,1]**2<=half[0]**2)&
                      (abs(local[:,:,2])<=half[2]))
        else:
            inside = (abs(local)<=half).all(axis=2)
        grid[i,y[0]:y[-1]+1,z[0]:z[-1]+1][inside] = 0


def _density(q, weight, micro, scale, smoothing, shape, cuts, origin, meshes=(), owned=None, chords=None):
    density = np.zeros(shape, dtype=np.float32)
    amount = np.ascontiguousarray(weight*(~micro)*scale**3,dtype="<f8")
    q = np.ascontiguousarray(q)
    deposit = _kernels()["density"]
    # The native kernel scales this private tile copy in place.
    shift = None
    samples = round(2*scale)
    if chords is not None:
        if chords.shape!=(len(q),9):
            raise ValueError("Invalid tile chords.")
        chords = np.require(chords,dtype="<f4",requirements=["C","W"])
        shift = chords.ctypes.data
    if not deposit(density,*shape,q,amount,len(q),shift,samples,smoothing):
        raise ValueError("Cannot rasterize liquid density.")
    # Smooth across a marker spacing before contouring the bulk.
    if smoothing:
        smooth = _kernels()["smooth"]
        if not smooth(density, *shape, smoothing):
            raise ValueError("Cannot allocate liquid density filter")
    # The tile owns contractions on its inner nodes, including the
    # wet ends of links which another tile will contour.
    if owned is None:
        owned = (origin, np.add(origin,shape))
    tile = np.concatenate((origin,np.ravel(owned))).astype("<i4")
    if not _kernels()["rims"](density,*shape,q,amount,len(q),scale,smoothing,
                             (ctypes.c_void_p*len(meshes))(*meshes),len(meshes),tile):
        raise ValueError("Cannot reconstruct liquid rims.")
    grid = np.ascontiguousarray(density, dtype="<f4")
    for solid in cuts:
        lower,upper = np.asarray(solid)-origin
        if (upper<=0).any() or (lower>=shape).any():
            continue
        begin = np.maximum(0,np.ceil(lower).astype(int))
        end = np.minimum(shape,np.floor(upper).astype(int)+1)
        # A sub-sample wall still needs a zero plane between its sides.
        thin = begin>=end
        # Round on the component lattice. At half samples, ties to even
        # must choose the same plane on both sides of a tile boundary.
        plane = np.rint((solid[0]+solid[1])*.5)-origin
        begin[thin] = plane[thin].clip(0,np.array(shape)[thin]-1)
        end[thin] = begin[thin]+1
        grid[tuple(map(slice,begin,end))] = 0
    return grid


def subtract(lo, hi, a, b):
    """Cut a bounding box out of another, yielding disjoint slabs."""
    if any(x>=v or y<=u for x,y,u,v in zip(lo,hi,a,b)):
        yield lo,hi
        return
    lo,hi = lo.copy(),hi.copy()
    for axis in range(3):
        if lo[axis]<a[axis]:
            end = hi.copy()
            end[axis] = a[axis]
            yield lo.copy(),end
            lo[axis] = a[axis]
        if hi[axis]>b[axis]:
            start = lo.copy()
            start[axis] = b[axis]
            yield start,hi.copy()
            hi[axis] = b[axis]


def _source_tree(columns):
    """Store each clipped column once, regardless of its direction or length."""
    lower = [min(a[i] for a,b,_ in columns) for i in range(3)]
    upper = [max(b[i] for a,b,_ in columns) for i in range(3)]
    if len(columns) <= 8:
        return lower, upper, columns, ()
    # Partition by centre spread so long, parallel columns stay together.
    def spread(i):
        centres = [a[i]+b[i] for a,b,_ in columns]
        return max(centres)-min(centres)
    axis = max(range(3), key=spread)
    columns.sort(key=lambda pair: pair[0][axis]+pair[1][axis])
    mid = len(columns)//2
    return lower, upper, (), (_source_tree(columns[:mid]), _source_tree(columns[mid:]))


def _source_hits(tree, a, b):
    lo, hi, columns, children = tree
    if any(x>=v or y<=u for x,y,u,v in zip(lo,hi,a,b)):
        return
    yield from columns
    for child in children:
        yield from _source_hits(child, a, b)


def source_union(flows, bounds):
    """Clip before sampling. Continuous emitters own shared space at startup."""
    lo,hi = bounds
    active = [f for f in flows if f["use_inflow"]]
    active.sort(key=lambda f:f["flow_behavior"]!="INFLOW")
    last = max((i for i,f in enumerate(active) if f["flow_behavior"]!="OUTFLOW"), default=-1)
    used = []
    for i,flow in enumerate(active):
        # Columns from one closed mesh are disjoint by construction.
        pending = []
        for box in flow["boxes"]:
            a = [max(l,c-w/2) for l,c,w in zip(lo,box["center"],box["size"])]
            b = [min(r,c+w/2) for r,c,w in zip(hi,box["center"],box["size"])]
            if any(l>=r for l,r in zip(a,b)):
                continue
            fragments = [(a,b)]
            if box["behavior"]!="OUTFLOW":
                if i<last:
                    pending.append((a,b,len(pending)))
                for tree in used:
                    for u,v,_ in sorted(_source_hits(tree,a,b), key=lambda hit: hit[2]):
                        fragments = [f for l,r in fragments for f in subtract(l,r,u,v)]
                        if not fragments:
                            break
                    if not fragments:
                        break
            for start,end in fragments:
                # The engine subtracts shared faces after clipping. A
                # fragment can own exposed area on more than one axis.
                yield dict(box,center=[(l+r)/2 for l,r in zip(start,end)],
                           size=[r-l for l,r in zip(start,end)])
        if pending:
            used.append(_source_tree(pending))
