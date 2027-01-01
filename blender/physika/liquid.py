# SPDX-License-Identifier: GPL-3.0-or-later
"""Surface extraction and native changing-topology playback for liquid studies."""
from collections import deque
from fractions import Fraction
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
import json
import bpy
import numpy as np
from .liquid_surface import (coverage as _coverage, mesh_queries, Receivers, wet_contacts,
                             _support_plane,
                             MIST_RADIUS, MIST_SLOT, mist_share, drop_batches, drop_ids, _offset)

from .dynamics import frame_position, go_to, sample_frame
from . import liquid_playback as playback_cache
from .schema import Error
from .worker import going_on


def liquid_progress(request, first=0, warnings=None):
    """Drain the worker and keep solver warnings and recovery notices for the bake report."""
    tail = ""
    failure = None
    for raw in request:
        line = raw.decode("utf8", errors="replace")
        if line.startswith("PROGRESS "):
            yield int(line.split()[1])-1
        elif line.startswith("WARNING ") and warnings is not None:
            message = line[8:].strip()
            if message not in warnings:
                warnings.append(message)
        elif line.startswith("RECOVERY ") and warnings is not None:
            warnings.append(going_on(line,first))
        elif line.startswith("ERROR {"):
            detail = json.loads(line[6:])
            failure = Error.from_engine(detail, f'{detail["code"]} — {detail["message"].rstrip(".")}. {detail["fix"]}')
        else:
            tail = (tail+line)[-1200:]
    if request.returncode:
        if failure:
            raise failure
        raise ValueError(tail.strip() or f"Liquid worker stopped (status {request.returncode})")


def _cloud_limits(xyz, bounds, solids, motion=None, bodies=(), velocity=None, body_motion=None, *, stencil=False):
    # Each box contributes its nearest separating plane. Keep both
    # limits so a volume can deposit on the wet side of a thin wall.
    low = np.full(xyz.shape,-np.inf)
    high = np.full(xyz.shape,np.inf)
    if bounds is not None:
        low[:],high[:] = bounds
    rows = np.arange(len(xyz))
    rates = motion is not None or (len(bodies) and velocity is not None)
    if rates:
        bottom,top = np.zeros_like(low),np.zeros_like(high)
    for i,(lo,hi) in enumerate(solids):
        lo,hi = np.asarray(lo),np.asarray(hi)
        separation = np.maximum(lo-xyz,xyz-hi)
        axis = np.argmax(separation,axis=1)
        index = rows,axis
        if motion is not None:
            above = (xyz[index]<=lo[axis]) & (lo[axis]<high[index])
            below = (xyz[index]>=hi[axis]) & (hi[axis]>low[index])
            top[index] = np.where(above,motion[i][0,axis],top[index])
            bottom[index] = np.where(below,motion[i][1,axis],bottom[index])
        high[index] = np.minimum(high[index],np.where(xyz[index]<=lo[axis],lo[axis],np.inf))
        low[index] = np.maximum(low[index],np.where(xyz[index]>=hi[axis],hi[axis],-np.inf))
        inside = separation[rows,axis]<0
        low[inside] = high[inside] = xyz[inside]
    if isinstance(bodies,np.ndarray):
        from .liquid_surface import _bodies
        bodies = [body for _,body in _bodies(bodies)]
    for i,body in enumerate(bodies):
        moving = rates and body_motion is not None and not np.array_equal(body,body_motion[0][i])
        old,dt = (body_motion[0][i],body_motion[1]) if moving else (None,None)
        n,gap,wall = _support_plane(xyz,body,old,dt)
        # Daughter offsets fill a unit ball, supported by one radius
        # along n. Only the volume stencil needs the cube's corners.
        width = gap/np.maximum(1.,np.sum(abs(n),axis=1)) if stencil else gap
        lower,upper = xyz-width[:,None],xyz+width[:,None]
        left = (n>0)&(lower>low)
        right = (n<0)&(upper<high)
        if rates:
            speed = np.zeros_like(xyz) if velocity is None else velocity
            rate = np.sum(n*speed,axis=1)
            if moving:
                rate -= wall
            bottom = np.where(left,speed-rate[:,None],bottom)
            top = np.where(right,speed+rate[:,None],top)
        low = np.where(left,lower,low)
        high = np.where(right,upper,high)
        low[gap<0] = high[gap<0] = xyz[gap<0]
    return (low,high,bottom,top) if rates else (low,high)


def _cloud_spread(xyz, radii, limits, travel=0., air_support=0., sizes=None):
    padding = radii if sizes is None else sizes
    # Capillary recoil disperses a spray parcel as it flies.
    spread = 1.75*radii + travel
    # Air occupies the interpolation footprint, independent of its
    # optical weight. Match the per-axis variance h²/6 of a linear
    # hat with that of the uniform playback ball (R²/5).
    spread = np.maximum(spread,air_support)
    # A wall limits the normal extent. Collapsing both tangential
    # directions as well would pack all daughters back into one bead.
    lo,hi = limits
    gap = np.minimum(xyz-lo,hi-xyz)-padding[:,None]
    return np.maximum(np.minimum(spread[:,None],gap),0)


def _cloud_velocity(xyz, velocity, spread, free, recoil, limits):
    # Differentiate the winning clearance in the wall frame.
    low,high,*rates = limits
    bottom,top = rates or (0.,0.)
    gap_rate = np.where(xyz-low < high-xyz,velocity-bottom,top-velocity)
    return np.where(spread>=free[:,None],recoil[:,None],np.where(spread>0,gap_rate,0.))


def _mist_pitch(voxel):
    # Keep isolated fine drops above half-precision underflow.
    return min(voxel,.025)


def _local_grids(xyz,index,pitch):
    # Leave half a node of precision for binary32 sampling, well
    # within the int32 index range. Subtract a representable object
    # translation in binary64 before computing any clipping planes.
    points = xyz[index].astype(float)
    bits = np.finfo("f").nmant-1
    if np.max(abs(points)) < (1<<bits)*pitch:
        yield index,np.zeros(3)
        return
    # Power-of-two blocks keep translations representable even when
    # this tick also contains a second wet slit far from the first one.
    width = np.ldexp(1.,int(np.floor(np.log2(pitch)))+bits)
    key = np.rint(points/width)*width
    origins,group = np.unique(key.astype("f"),axis=0,return_inverse=True)
    for i,origin in enumerate(origins):
        yield index[group.ravel()==i],origin.astype(float)


def _plume_grids(xyz,limits,pitch):
    # Cycles reconstructs a cubic density from nodes within two
    # spacings. Refine only the packets with no admissible node.
    pending = np.flatnonzero((limits[0]<limits[1]).all(axis=1))
    while len(pending):
        rest = []
        for index,origin in _local_grids(xyz,pending,pitch):
            points = xyz[index]-origin
            if not (abs(points)<2147483645.*pitch).all():
                raise ValueError("Plume exceeds local VDB coordinate precision.")
            low = (limits[0][index]-origin)+2*pitch
            high = (limits[1][index]-origin)-2*pitch
            # Eroding by cubic support can remove the entire quadratic
            # deposition stencil. Move only its centre to the nearest
            # admissible node, leaving the exported packet untouched.
            x = points/pitch
            node = np.clip(np.floor(x+.5),np.floor(low/pitch)+1,np.ceil(high/pitch)-1)
            centres = np.where(abs(node-x)<1.5,points,node*pitch)
            keep = _mist_samples(centres,(low,high),pitch)
            if keep.any():
                yield pitch,index[keep],centres[keep],(low[keep],high[keep]),origin
            if not keep.all():
                rest.append(index[~keep])
        if not rest:
            break
        pending = np.concatenate(rest)
        pitch *= .5
        if not pitch:
            raise ValueError("Plume has no representable wet stencil.")


def _mist_samples(xyz, limits, pitch):
    # Match the binary64 deposition rows, including at distant walls.
    low,high = limits
    x = xyz.astype(float)/pitch
    node = np.clip(np.floor(x+.5),np.floor(low/pitch)+1,np.ceil(high/pitch)-1)
    return ((abs(x)<2147483645.)&(node*pitch>low)&(node*pitch<high)&(abs(node-x)<1.5)).all(axis=1)


def _volume_limits(xyz,bounds,boxes,motion,frames,body_motion):
    # Deposition uses the intersection at the tick. For shutter
    # motion retain the geometry, including planes hidden by that
    # intersection, until the VDB pitch and active nodes are known.
    low,high = _cloud_limits(xyz,bounds,boxes,bodies=frames,stencil=True)
    fixed,moving = [],[]
    for i,body in enumerate(frames):
        if body_motion is None or np.array_equal(body,body_motion[0][i]):
            fixed.append(body)
        else:
            moving.append((body,body_motion[0][i],body_motion[1]))
    geometry = (bounds,boxes,motion,fixed,moving) if moving or motion is not None else None
    return low,high,geometry


def _plume_precision(geometry):
    # Axis intervals survive averaging and independent rounding. Two
    # packets clearing an oblique face can average to a half-float tie
    # on both axes. Keep the writer's native floats for such motions.
    if geometry is not None:
        for body,_,_ in geometry[-1]:
            if body[15] or np.count_nonzero(body[6:15])>3:
                return np.float32
    return np.float16


def _inward(v,sign,precision):
    with np.errstate(over="ignore"):
        stored = np.asarray(v,dtype=precision)
        return np.where(sign*stored<sign*v,np.nextafter(stored,precision(sign*np.inf)),stored)


def _plane_projection(initial,planes):
    """Closest velocity in the intersection of the shutter intervals."""
    def project(rows,x,basis,limit,dimension):
        current = x.copy()
        for i in range(limit):
            n,low,high = (q[rows] for q in planes[i])
            value = np.sum(current*n,axis=1)
            hit = (value<low)|(value>high)
            if not hit.any():
                continue
            # A violated bound is tight at the new nearest point.
            # Restrict the original objective to that plane, then
            # enforce the previous intervals again in one less dimension.
            normal = np.einsum("ijk,ik->ij",basis,n)
            length = np.linalg.norm(normal,axis=1)
            hit &= length>3*np.finfo(float).eps
            if not hit.any():
                continue
            u = normal[hit]/length[hit,None]
            offset = np.clip(value,low,high)[hit]-np.sum(n[hit]*x[hit],axis=1)
            point = x[hit]+(offset/length[hit])[:,None]*u
            if i and dimension>1:
                reduced = basis[hit]-u[:,:,None]*u[:,None,:]
                point = project(rows[hit],point,reduced,i,dimension-1)
            current[hit] = point
        return current
    basis = np.broadcast_to(np.eye(3),(len(initial),3,3))
    try:
        return project(np.arange(len(initial)),initial,basis,len(planes),3)
    finally:
        # Release this batch's planes before starting the next one.
        del project


def _plume_velocity(centres,velocity,pitch,bounds,render,xyz,origin,geometry=None,*,radius=None):
    # Limit only volume advection. The packet's velocity is unchanged.
    duration = render.motion_blur_shutter*render.fps_base/render.fps
    if not duration:
        return velocity
    position = render.motion_blur_position
    before = duration*(0 if position=="START" else 1 if position=="END" else .5)
    after = duration-before
    low,high = bounds
    if radius is not None:
        first,last = centres-radius,centres+radius
    else:
        node = np.floor(centres/pitch+.5)
        first = np.maximum(node-1,np.floor(low/pitch)+1)*pitch
        last = np.minimum(node+1,np.ceil(high/pitch)-1)*pitch
    left,right = np.maximum(0.,first-low),np.maximum(0.,high-last)
    bottom,top = 0.,0.
    moving = ()
    if geometry is not None:
        tank,boxes,motion,fixed,moving = geometry
        # A tank wall may clip just one axis of an oblique face.
        # Keep these intervals separate from the normal constraint.
        a,b,*rates = _cloud_limits(xyz,tank,boxes,motion,fixed,stencil=True)
        bottom,top = rates or (0.,0.)
        left = np.maximum(0.,first-(a-origin+2*pitch))
        right = np.maximum(0.,(b-origin-2*pitch)-last)
    lo,hi = -np.inf,np.inf
    if after:
        lo,hi = bottom-left/after,top+right/after
    if before:
        lo = np.maximum(lo,top-right/before)
        hi = np.minimum(hi,bottom+left/before)

    # Round finite bounds towards the interior in the grid format.
    precision = np.float32 if radius is not None else _plume_precision(geometry)
    lo,hi = _inward(lo,1,precision),_inward(hi,-1,precision)
    result = np.clip(velocity,lo,hi)
    if not moving:
        return result

    # Keep the active plane storage bounded by one packet batch
    # even when several bodies move at the same time.
    batch = max(1,_CAP_BATCH//len(moving))
    with mesh_queries() as support:
        for start in range(0,len(xyz),batch):
            part = slice(start,start+batch)
            result[part] = _moving_plume(xyz[part],velocity[part],result[part],lo[part],hi[part],
                                         first[part],last[part],pitch,origin,moving,before,after,precision,support)
    return result


def _moving_plume(xyz,velocity,result,lo,hi,first,last,pitch,origin,moving,before,after,precision,support):
    planes = []
    for body,old,dt in moving:
        n,gap,speed = _support_plane(xyz,body,old,dt,support)
        corner = np.where(n>0,first-2*pitch,last+2*pitch)
        distance = np.maximum(0.,gap+np.sum(n*(corner-(xyz-origin)),axis=1))
        planes.append((n,speed-distance/after if after else np.full_like(speed,-np.inf),
                         speed+distance/before if before else np.full_like(speed,np.inf)))

    def violation(v):
        error = np.zeros(len(v))
        for n,a,b in planes:
            s = np.sum(n*v,axis=1)
            error = np.maximum(error,np.maximum(a-s,s-b))
        return error

    stored = result.astype(precision).astype(float)
    hit = (violation(result)>0)|(violation(stored)>0)
    if hit.any():
        planes = [tuple(q[hit] for q in plane) for plane in planes]
        for axis,lower,upper in zip(np.eye(3),lo[hit].T,hi[hit].T,strict=True):
            planes.append((np.broadcast_to(axis,(len(lower),3)),lower,upper))
        v = _plane_projection(velocity[hit].astype(float),planes)
        # A closing gap can have no common velocity. Keep the fixed
        # walls and the storage range hard constraints in that case.
        limit = np.finfo(precision).max
        v = np.clip(np.clip(v,lo[hit],hi[hit]),-limit,limit)
        # Choose the nearest representable corner on the wet side.
        # If none fits, minimize the worst normal error.
        lower,upper = _inward(v,-1,precision),_inward(v,1,precision)
        best = np.full(len(v),np.inf)
        distance = best.copy()
        chosen = v.copy()
        for mask in range(8):
            candidate = np.where(mask & np.array([1,2,4]),upper,lower).astype(float)
            error = violation(candidate)
            delta = np.sum((candidate-v)**2,axis=1)
            take = (error<best)|((error==best)&(delta<distance))
            best[take],distance[take] = error[take],delta[take]
            chosen[take] = candidate[take]
        result[hit] = chosen
    return result


def add_particles(mesh, particles, radii, phases, spread=None, keys=None, counts=None, expansion=None, fine=None):
    """Keep original parcels at the end, with only visible daughters before them."""
    radii = radii.astype("f",copy=False)
    if counts is None:
        counts = np.ones(len(radii),"i")
    keys = np.arange(len(radii),dtype="u8") if keys is None else np.asarray(keys,dtype="u8")
    if fine is None:
        fine = np.zeros(len(radii),bool)
    if spread is None:
        spread = _cloud_spread(particles[:,:3],radii,(-np.inf,np.inf))
    if expansion is None:
        expansion = np.zeros_like(spread)
    water = phases==1
    # Do not materialise the millions of mist daughters as mesh vertices.
    area = np.where(water & (radii<=MIST_RADIUS),radii.astype(float)**2,0.)
    rows = np.flatnonzero((counts>1)&~water&~fine&((phases!=2) | ("liquid.foam" not in mesh.attributes)))
    n = counts[rows].astype(int)
    parent = np.repeat(rows,n)
    slot = np.arange(len(parent))-np.repeat(n.cumsum()-n,n)
    parts = [(parent,slot,radii[parent]/np.sqrt(counts[parent]))]
    wet = np.flatnonzero(water & (counts>1))
    for batch,draw in drop_batches(keys[wet],radii[wet],counts[wet]):
        rows = wet[batch]
        small = (draw<=MIST_RADIUS)&fine[rows,None]
        area[rows] = np.where(small,draw**2,0).sum(axis=1)
        i,j = np.nonzero(~small)
        parts.append((rows[i],j,draw[i,j].astype("f")))
    parent,slot,size = map(np.concatenate,zip(*parts))
    del parts
    offset = _offset(keys[parent],slot,counts[parent])
    pos = particles[:,:3]
    vel = particles[:,4:7]
    ids = np.concatenate((drop_ids(keys[parent],slot),keys))
    start = len(mesh.vertices)
    mesh.vertices.add(len(ids))
    xyz = np.empty((len(mesh.vertices),3),"f")
    mesh.vertices.foreach_get("co",xyz.ravel())
    xyz[start:start+len(parent)] = pos[parent]+offset*spread[parent]
    xyz[start+len(parent):] = pos
    mesh.vertices.foreach_set("co",xyz.ravel())

    def field(name, values, children=None, kind="FLOAT"):
        vector = values.ndim==2
        data = np.zeros((len(xyz),*values.shape[1:]),"i" if kind=="INT" else "f")
        prop = "vector" if vector else "value"
        attr = mesh.attributes.get(name)
        if attr is None:
            attr = mesh.attributes.new(name,"FLOAT_VECTOR" if vector else kind,"POINT")
        else:
            attr.data.foreach_get(prop,data.ravel())
        data[len(data)-len(values):] = values
        if children is not None:
            data[start:start+len(parent)] = children
        attr.data.foreach_set(prop,data.ravel())

    field("liquid.radius",radii)
    field("liquid.count",counts)
    field("liquid.spread",spread)
    field("liquid.size",np.where(counts==1,radii,0),size)
    if area.any():
        field("liquid.mist_area",2*np.pi*area)
    field("liquid.phase",phases,phases[parent])
    field("liquid.age",abs(particles[:,7]),abs(particles[parent,7]))
    field("velocity",vel,vel[parent]+offset*expansion[parent])
    if particles.shape[1]>8:
        field("liquid.gas_volume",particles[:,8],particles[parent,8]/counts[parent])
    field("id",(ids^(ids>>32)).astype("u4").view("i4"),kind="INT")
    for shift in (0,32):
        field(f"liquid.id{shift}",(keys>>shift).astype("u4").view("i4"),kind="INT")
    mesh.update()


def _water_material(points=False):
    """Keep the recipe editable in Blender and share it across frames."""
    key = "whitewater-films" if points else "clear-surface"
    for material in bpy.data.materials:
        if material.get("physika_water_shader")==key:
            return material
    material = bpy.data.materials.new("Aerated water" if points else "Liquid water")
    material["physika_water_shader"] = key
    material.use_nodes = True
    tree = material.node_tree
    bsdf = tree.nodes.get("Principled BSDF")
    node = tree.nodes.new
    link = tree.links.new
    output = tree.nodes.get("Material Output")

    def math(op, x, y, *args):
        calc = node("ShaderNodeMath")
        calc.operation = op
        calc.location = (x,y)
        for port,value in zip(calc.inputs,args):
            if isinstance(value,(int,float)):
                port.default_value = value
            else:
                link(value,port)
        return calc.outputs[0]

    def mix(x, y, factor, left, right):
        shader = node("ShaderNodeMixShader")
        shader.location = (x,y)
        if isinstance(factor,float):
            shader.inputs[0].default_value = factor
        else:
            link(factor,shader.inputs[0])
        link(left.outputs[0],shader.inputs[1])
        link(right.outputs[0],shader.inputs[2])
        return shader

    ior = 1.333
    if points:
        # One material on the cloud. Select by phase at each hit.
        bsdf.location = (-300,350)
        bsdf.inputs["IOR"].default_value = ior
        bsdf.inputs["Transmission Weight"].default_value = 1.
        bsdf.inputs["Base Color"].default_value = (1,1,1,1)
        bsdf.inputs["Roughness"].default_value = .02
        phase = node("ShaderNodeAttribute")
        phase.location = (-1470,1040)
        phase.attribute_name = "liquid.phase"
        air = math("GREATER_THAN",-300,1050,phase.outputs["Fac"],1.5)
        submerged = math("GREATER_THAN",-760,930,phase.outputs["Fac"],2.5)

        # A foam film has air on both sides. Two incoherent interfaces
        # reflect 2F/(1+F), including internal reflections. The rear wall
        # is another film, so undo Fresnel's IOR inversion on back faces.
        geo = node("ShaderNodeNewGeometry")
        geo.location = (-2380,600)
        index = math("MULTIPLY_ADD",-2180,470,geo.outputs["Backfacing"],1/ior-ior,ior)
        fresnel = node("ShaderNodeFresnel")
        fresnel.location = (-1960,470)
        link(index,fresnel.inputs["IOR"])
        f = fresnel.outputs[0]
        total = math("ADD",-1770,410,f,1)
        twice = math("MULTIPLY",-1770,650,f,2)
        reflected = math("DIVIDE",-1540,650,twice,total)
        through = node("ShaderNodeBsdfTransparent")
        through.location = (-1310,530)
        diffuse = node("ShaderNodeBsdfDiffuse")
        diffuse.location = (-1310,340)
        diffuse.inputs["Color"].default_value = (.91,.97,1,1)
        film = mix(-1070,650,reflected,through,diffuse)

        # Water to air at the first interface of a submerged bubble.
        bubble = node("ShaderNodeBsdfGlass")
        bubble.location = (-800,450)
        bubble.inputs["IOR"].default_value = 1/ior
        bubble.inputs["Roughness"].default_value = .025
        gas = mix(-530,730,submerged,film,bubble)
        material_mix = mix(50,800,air,bsdf,gas)
        # Cycles shades a joined point cloud with one material.
        # Select the cap branch at the hit, just as for the gas phase.
        radius = node("ShaderNodeAttribute")
        radius.attribute_name = "liquid.cap"
        radius.location = (40,1000)
        is_cap = math("GREATER_THAN",250,1000,radius.outputs["Fac"],0)
        white = node("ShaderNodeBsdfDiffuse")
        white.location = (20,40)
        white.inputs["Color"].default_value = (1,1,1,1)
        # The probability of no overlapping film is exp(-depth). The wet
        # side of a raft can also return light by total internal reflection.
        depth = node("ShaderNodeAttribute")
        depth.attribute_name = "liquid.foam"
        depth.location = (-770,-50)
        alone = math("POWER",-530,-50,1/np.e,depth.outputs["Fac"])
        wet = node("ShaderNodeFresnel")
        wet.inputs["IOR"].default_value = 1/ior
        wet.location = (-530,-270)
        # Soften a lone film towards its projected mean without changing
        # its total return. Integrate 2F/(1+F) against 2 cos(theta) d cos(theta).
        single = math("MULTIPLY_ADD",-810,150,reflected,.8,.2*.112209116)
        response = node("ShaderNodeMixRGB")
        response.location = (-300,-40)
        link(alone,response.inputs[0])
        link(wet.outputs[0],response.inputs[1])
        link(single,response.inputs[2])
        cap = mix(250,260,response.outputs[0],through,white)
        result = mix(480,800,is_cap,material_mix,cap)
        result.name = "Cap or spray"
        output.location = (720,800)
        link(result.outputs[0],output.inputs["Surface"])
        return material
    output.target = "CYCLES"
    bsdf.location = (-320,360)
    bsdf.inputs["Base Color"].default_value = (1,1,1,1)
    bsdf.inputs["IOR"].default_value = ior
    bsdf.inputs["Transmission Weight"].default_value = 1
    bsdf.inputs["Roughness"].default_value = .02
    link(bsdf.outputs[0],output.inputs["Surface"])
    # Pure water at 650/550/450 nm (Pope and Fry), per metre of travel.
    # The volume node multiplies density by one minus the input color.
    absorption = node("ShaderNodeVolumeAbsorption")
    absorption.location = (-320,-520)
    absorption.inputs["Color"].default_value = (1-.3512,1-.0550,1-.0083,1)
    absorption.inputs["Density"].default_value = 1
    link(absorption.outputs[0],output.inputs["Volume"])

    # EEVEE has no screen refraction at factory settings. Transmit the
    # background directly and let the water surface reflect at grazing angles.
    material.surface_render_method = "BLENDED"
    material.use_transparency_overlap = False
    material.use_transparent_shadow = True
    realtime = node("ShaderNodeOutputMaterial")
    realtime.target = "EEVEE"
    realtime.location = (400,-860)
    through = node("ShaderNodeBsdfTransparent")
    through.location = (-980,-1000)
    through.inputs["Color"].default_value = (0.55,0.83,.97,1)
    reflection = node("ShaderNodeBsdfAnisotropic")
    reflection.location = (-580,-1140)
    reflection.inputs["Color"].default_value = (1,1,1,1)
    reflection.inputs["Roughness"].default_value = .02
    fresnel = node("ShaderNodeFresnel")
    fresnel.location = (-580,-720)
    fresnel.inputs["IOR"].default_value = ior
    facing = node("ShaderNodeLayerWeight")
    facing.location = (-1240,-730)
    facing.inputs["Blend"].default_value = .5
    # Keep the background visible at normal incidence. Towards grazing
    # angles give more weight to the refracted lighting probe.
    amount = math("MULTIPLY_ADD",-980,-730,facing.outputs["Facing"],.75,.22)
    bend = node("ShaderNodeBsdfRefraction")
    bend.location = (-980,-1200)
    bend.inputs["Color"].default_value = through.inputs["Color"].default_value
    bend.inputs["Roughness"].default_value = .02
    bend.inputs["IOR"].default_value = ior
    transmitted = mix(-600,-910,amount,through,bend)
    surface = mix(-280,-860,fresnel.outputs[0],transmitted,reflection)
    # Principled transmission alone casts an opaque EEVEE shadow.
    path = node("ShaderNodeLightPath")
    path.location = (-280,-1100)
    light = node("ShaderNodeBsdfTransparent")
    light.location = (-280,-1520)
    shader = mix(60,-860,path.outputs["Is Shadow Ray"],surface,light)
    link(shader.outputs[0],realtime.inputs["Surface"])
    return material


def _surface_caps(node,link,source):
    """Caps carry no liquid mass and never become exported simulation points."""
    radius = node("GeometryNodeInputNamedAttribute")
    radius.data_type = "FLOAT"
    radius.inputs["Name"].default_value = "liquid.cap"
    split = node("GeometryNodeSeparateGeometry")
    link(source,split.inputs[0])
    link(radius.outputs["Attribute"],split.inputs["Selection"])
    points = node("GeometryNodeMeshToPoints")
    link(split.outputs["Selection"],points.inputs["Mesh"])
    link(radius.outputs["Attribute"],points.inputs["Radius"])
    shade = node("GeometryNodeSetMaterial")
    shade.name = "Film caps"
    shade.inputs["Material"].default_value = _water_material(points=True)
    link(points.outputs[0],shade.inputs[0])
    return split.outputs["Inverted"],shade.outputs[0]


def _whitewater(obj):
    group = next((g for g in bpy.data.node_groups if g.get("physika_whitewater")==14),None)
    if group is None:
        group = bpy.data.node_groups.new("Liquid whitewater","GeometryNodeTree")
        group["physika_whitewater"] = 14
        for direction in ("INPUT","OUTPUT"):
            group.interface.new_socket(name="Geometry",in_out=direction,socket_type="NodeSocketGeometry")
        node = group.nodes.new
        link = group.links.new
        src = node("NodeGroupInput")
        dst = node("NodeGroupOutput")

        def attribute(name, kind="FLOAT"):
            attr = node("GeometryNodeInputNamedAttribute")
            attr.data_type = kind
            attr.inputs["Name"].default_value = name
            return attr.outputs

        phase = attribute("liquid.phase")[0]
        split = node("GeometryNodeSeparateGeometry")
        remaining,caps = _surface_caps(node,link,src.outputs[0])
        link(remaining,split.inputs[0])
        link(phase,split.inputs["Selection"])
        points = node("GeometryNodeMeshToPoints")
        link(split.outputs["Selection"],points.inputs["Mesh"])
        size = attribute("liquid.size")[0]
        link(size,points.inputs["Radius"])
        # Exposed films have their own geometry on the fitted interface.
        gas = node("ShaderNodeMath")
        gas.operation = "COMPARE"
        gas.inputs[1].default_value = 2
        gas.inputs[2].default_value = .5
        link(phase,gas.inputs[0])
        hidden = node("FunctionNodeBooleanMath")
        hidden.operation = "AND"
        link(gas.outputs[0],hidden.inputs[0])
        link(attribute("liquid.foam")["Exists"],hidden.inputs[1])
        mist = node("FunctionNodeBooleanMath")
        mist.operation = "OR"
        link(hidden.outputs[0],mist.inputs[0])
        link(attribute("liquid.mist","BOOLEAN")[0],mist.inputs[1])
        discrete = node("GeometryNodeSwitch")
        discrete.input_type = "FLOAT"
        link(mist.outputs[0],discrete.inputs["Switch"])
        link(size,discrete.inputs["False"])
        link(discrete.outputs[0],points.inputs["Selection"])
        shade = node("GeometryNodeSetMaterial")
        shade.inputs["Material"].default_value = _water_material(points=True)
        link(points.outputs[0],shade.inputs[0])
        join = node("GeometryNodeJoinGeometry")
        link(split.outputs["Inverted"],join.inputs[0])
        link(shade.outputs[0],join.inputs[0])
        link(caps,join.inputs[0])
        link(join.outputs[0],dst.inputs[0])
    obj.modifiers.new("Whitewater","NODES").node_group = group


def surface(points, voxel, ids=None, *, smoothing=4, samples=3, bounds=None, solids=()):
    return _mesh(*_prepare(points,voxel,ids,smoothing,samples,bounds,solids),volumes=False)


# Limit temporary storage independently of both frame and packet area.
_CAP_BATCH = 65536


def _film_samples(area, keys):
    """Spend each packet's cross section once, including the last partial disk."""
    # Chanson & Manasseh, J. Fluids Eng., Fig. 10. Relative acoustic
    # counts at 3.05 m/s in half-mm diameter bins. Use this measured
    # birth spectrum as an estimate at the free interface.
    frequency = np.array([12,17,13,11,10,8,5.7,5,4.4,3.7,3.2,2.7,2.3,2,1.8,1.5,1.4,1.25,1.2,1.2])
    cdf = frequency.cumsum()/frequency.sum()
    # The bin radii are odd multiples of 0.125 mm. Accumulate
    # squared multiples exactly across batches, including the last cut.
    unit = _CAP_UNIT
    from .liquid_surface import _kernels
    ids = np.ascontiguousarray(keys,dtype="<u8")
    units = np.ascontiguousarray(area,dtype=float)/unit
    if len(ids)!=len(units):
        raise ValueError("One film ID is required per packet.")
    cursor = np.zeros(5,"<u8")
    while cursor[0]<len(units):
        rows = np.empty((_CAP_BATCH,5))
        n = _kernels()["draw"](ids,units,len(units),cdf,len(cdf),cursor,rows,len(rows))
        if n<0:
            raise ValueError("Invalid film area or sample range.")
        if n:
            rows[:n,4] *= unit
            yield rows[:n,0].astype(np.intp),rows[:n,1:4],rows[:n,4]


def _film_caps(coords, faces, film, keys, shift, h, bounds, solids, bodies, specific):
    """Sample stretched packets on the same exposed sheet as their centres."""
    from .liquid_surface import film_surface
    if not len(faces) or not len(film):
        return None
    with film_surface(coords,faces) as project:
        return _project_caps(project,film,keys,shift,h,bounds,solids,bodies,specific)


def _project_caps(project, film, keys, shift, h, bounds, solids, bodies, specific):
    from mathutils import Vector
    from .liquid_surface import free_film, _kernels, _optical_cuts, aligned_frames

    centre,normal,_ = project(film[:,:3],h)
    active = np.flatnonzero(normal[:,2]>0)
    if not len(active):
        return None
    normal = normal.astype(float)
    tangent = np.zeros_like(normal)
    tangent[active] = [Vector(n).orthogonal().normalized()[:] for n in normal[active].tolist()]
    axis = shift-normal*np.sum(normal*shift,axis=1,keepdims=True)
    across = np.cross(normal,tangent)
    from array import array
    accepted = array("d")
    cuts = _optical_cuts(aligned_frames(solids),bodies)
    for parents,uv,area in _film_samples(-film[active,3],keys[active]):
        index = active[parents]
        u,v,t = uv.T
        radius = np.sqrt(area/np.pi)
        # Match the per-axis variance R²/4 of the packet disk and
        # convolve with the measured extension segment in its tangent.
        d = .5*np.sqrt(-film[index,3]/np.pi)*np.sqrt(-2*np.log1p(-u))
        theta = 2*np.pi*v
        target = (centre[index]+tangent[index]*(d*np.cos(theta))[:,None]
                  +across[index]*(d*np.sin(theta))[:,None]+axis[index]*(2*t-1)[:,None])
        target,n,hits = project(target,h)
        target = target.astype(float)
        # Match Vector.dot at a right-angle fold. Each product rounds
        # to binary32 before the three terms accumulate in double.
        products = np.multiply(n,normal[index],dtype="f")
        hits[~(products.sum(axis=1,dtype=float)>0)] = -1
        # A projected point might jump to the far bank of a thin gate.
        # Test its whole chord with the same solid interval as extension.
        valid = (hits>=0) & free_film(target,radius[:,None],bounds,solids,bodies)
        if len(cuts):
            start = film[index,:3].astype(float)
            half = (target-start)*.5
            clipped = half.copy()
            if not _kernels()["clip"]((target+start)*.5,clipped,len(start),cuts,len(cuts)):
                raise ValueError("Cannot clip liquid film.")
            valid &= (clipped==half).all(axis=1)
        if valid.any():
            # These optical samples split a parcel. Their geometric
            # footprints do not set a new breakup radius.
            volume = area[valid]*specific[index[valid]]
            rows = np.column_stack((target[valid],radius[valid],hits[valid],volume))
            accepted.frombytes(rows.tobytes())
    if accepted:
        return np.frombuffer(accepted,dtype=float).reshape(-1,6)


def _prepare(points,voxel,ids,smoothing,samples,bounds,solids,drops=None,walls=None,bodies=(),motion=None,body_motion=None,cloud_cuts=None,gravity=9.81,rows=None):
    """Fit one frame using only immutable inputs and private array storage."""
    # Each frame has one independent air job alongside the bulk fit.
    # There is no worker thread for a dry frame.
    with ThreadPoolExecutor(1) as worker:
        return _fit(worker,points,voxel,ids,smoothing,samples,bounds,solids,drops,
                    walls,bodies,motion,body_motion,cloud_cuts,gravity,rows)


def _fit(worker,points,voxel,ids,smoothing,samples,bounds,solids,drops,walls,bodies,motion,body_motion,cloud_cuts,gravity,rows=None):
    from .liquid_surface import (surface_frame, particle_radii, spray_cloud,
                                 _mixture, _aperture, stretch_air, film_depth, film_shift)
    points = np.asarray(points)
    particles = keys = None
    secondary = np.zeros(len(points),bool)
    if points.shape[1]>=8:
        air = points[:,3]<0
        secondary = air | (points[:,7]!=0)
    primary = points[~secondary]
    boxes,frames = (solids,np.asarray(bodies,dtype="<f8")) if cloud_cuts is None else cloud_cuts
    def mixture():
        packing = _mixture(gas,primary,voxel,solids,bodies)
        # The planes depend on position and velocity, not venting.
        samples = points[secondary]
        planes = _cloud_limits(samples[:,:3],bounds,boxes,motion,frames,samples[:,4:7],body_motion)
        return packing,planes
    if points.shape[1]>=8:
        gas = points[air]
        if len(gas):
            pending = worker.submit(mixture)
    if len(primary):
        contacts = wet_contacts(boxes,frames,motion,body_motion,voxel,gravity)
        primary_ids = ids[~secondary] if rows is not None else None
        coords, faces, velocity, owner = surface_frame(primary,voxel,smoothing,samples,bounds,solids,
                                                      bodies,contacts,rows,primary_ids)
    else:
        coords, faces = np.empty((0,3)), np.empty((0,3),int)
    if points.shape[1]>=8:
        if len(gas):
            packing,planes = pending.result()
            foam, films, layer, eligible = _aperture(gas,voxel,coords,faces,bounds,solids,bodies,packing)
        else:
            foam, films, layer = gas,np.empty(0,"f"),gas
        visible = secondary.copy()
        visible[air] = foam[:,3]<0
        films = films[foam[:,3]<0]
        foam = foam[foam[:,3]<0]
        if visible.any():
            p = points[visible]
            p[p[:,3]<0,3] = foam[:,3]
            if p.shape[1]>8:
                p[p[:,3]<0,8] = foam[:,8]
            radii = particle_radii(p[:,3],voxel)
            water = p[:,3]>0
            counts = np.empty_like(radii)
            # Subdivide a packed gas disk at fixed cross section. Thin
            # films transmit and submerged bubbles scatter underneath.
            counts[~water] = np.minimum(512,films)
            if drops is None:
                drops = spray_cloud(points,voxel)
            counts[water] = drops.counts
            keys = ids[visible] if ids is not None else np.arange(len(p),dtype="u8")
            sizes = radii/np.sqrt(counts)
            small = np.zeros(len(p),bool)
            wet = np.flatnonzero(water)
            for batch,draw in drop_batches(keys[wet],radii[wet].astype("f"),counts[wet]):
                sizes[wet[batch]] = draw.max(axis=1)
                small[wet[batch]] = draw.min(axis=1)<=MIST_RADIUS
            travel = np.zeros_like(radii)
            travel[water] = drops.travel
            if not len(gas):
                planes = _cloud_limits(p[:,:3],bounds,boxes,motion,frames,p[:,4:7],body_motion)
            elif len(foam)!=len(gas):
                retain = visible[secondary]
                planes = tuple(side[retain] for side in planes)
            limits = planes[:2]
            spread = _cloud_spread(p[:,:3],radii,limits,
                                   travel,
                                   np.where(p[:,3]<0,voxel*np.sqrt(5/6),0.),sizes)
            expansion = np.zeros_like(spread)
            expansion[water] = _cloud_velocity(p[water,:3],p[water,4:7],spread[water],
                                               1.75*radii[water]+travel[water],drops.recoil,
                                               (side[water] for side in planes))
            submerged = (p[:,3]<0)&(p[:,7]<0)
            fine = small | submerged
            mist = _volume_limits(p[fine,:3],bounds,boxes,motion,frames,body_motion)
            # Keep the original bounds. Immersed gas always goes through
            # the clipped volume writer, including in thin wet slots.
            keep = submerged[fine]
            spray = ~keep
            if spray.any():
                keep[spray] = _mist_samples(p[fine,:3][spray],(side[spray] for side in mist[:2]),_mist_pitch(voxel))
            fine[fine] = keep
            particles = (p,radii,np.where(p[:,3]>0,1,np.where(p[:,7]>0,2,3)),spread,counts,
                         fine,(mist[0][keep],mist[1][keep],mist[2]),expansion)
    bulk = None
    if len(primary):
        # A packet can scatter under a crease even when none of its
        # films intersects a triangle. Resolve gaps between the patches.
        if walls is None:
            from .liquid_surface import aligned_frames
            walls = aligned_frames(solids)
        depth = caps = None
        if points.shape[1]>=8 and len(layer):
            # Submerged packets scatter along the actual refracted path.
            # The exposed layer drives both the exported depth and the caps.
            exposed = (gas[:,7]>0) & (layer[:,3]<0)
            if exposed.any():
                film = layer[exposed].astype(float)
                samples = gas[exposed]
                shift = film_shift(film,samples,voxel,walls,bodies)
                patches = stretch_air(film,samples,voxel,walls,bodies,shift=shift)
                depth = worker.submit(film_depth,patches,coords,faces,voxel,walls,bodies)
                seeds = ids[air][exposed] if ids is not None else np.flatnonzero(exposed)
                specific = (-samples[:,8]/samples[:,3] if samples.shape[1]>8
                            else (4/3)*particle_radii(samples[:,3],voxel))
                caps = _film_caps(coords,faces[eligible],film,seeds,shift,voxel,bounds,solids,bodies,specific)
                if caps is not None:
                    # The mesh and its barycentric velocities use the
                    # original face numbering, including wet contacts.
                    caps[:,4] = eligible[caps[:,4].astype(np.intp)]
        coverage = (depth.result() if depth is not None else np.zeros(len(coords),"f")) if points.shape[1]>=7 else None
        bulk = coords,faces,coverage,velocity,caps
    return bulk,particles,keys


def _mesh(bulk,particles,keys,*,volumes=True):
    mesh = _bulk(*bulk) if bulk is not None else bpy.data.meshes.new("Liquid spray")
    if particles is not None:
        add_particles(mesh,*particles[:4],keys=keys,counts=particles[4],expansion=particles[7],
                      fine=particles[5] if volumes else None)
    return mesh


def _cap_fields(coords,faces,velocity,foam,caps):
    from .liquid_surface import _kernels
    coords = np.ascontiguousarray(coords,dtype="<f4")
    faces = np.ascontiguousarray(faces,dtype="<i4")
    caps = np.ascontiguousarray(caps,dtype="<f8")
    if (coords.shape!=(len(coords),3) or faces.shape!=(len(faces),3)
            or caps.shape!=(len(caps),6) or len(foam)!=len(coords)):
        raise ValueError("Invalid liquid film attributes.")
    foam = np.pad(np.asarray(foam,dtype="<f4"),(0,len(caps)))
    result = np.empty((len(coords)+len(caps),3),"f")
    result[:len(coords)] = velocity
    if not _kernels()["cap_fields"](coords,len(coords),faces,len(faces),caps,len(caps),result,foam):
        raise ValueError("Cannot transfer attributes to liquid film.")
    return result,foam


def _bulk(coords,faces,foam,velocity,caps=None):
    mesh = bpy.data.meshes.new("Liquid surface")
    if caps is not None:
        xyz = caps[:,:3].astype("f")
        radii = np.concatenate((np.zeros(len(coords),"f"),caps[:,3].astype("f")))
        velocity,foam = _cap_fields(coords,faces,velocity,foam,caps)
        coords = np.vstack((coords,xyz))
    playback_cache.geometry(mesh,coords,faces)
    if caps is not None:
        mesh.attributes.new("liquid.cap","FLOAT","POINT").data.foreach_set("value",radii)
        volume = np.zeros(len(coords),"f")
        volume[-len(caps):] = caps[:,5]
        mesh.attributes.new("liquid.cap_volume","FLOAT","POINT").data.foreach_set("value",volume)
    if velocity is not None:
        mesh.attributes.new("velocity","FLOAT_VECTOR","POINT").data.foreach_set("vector",velocity.ravel())
    if foam is not None:
        mesh.attributes.new("liquid.foam","FLOAT","POINT").data.foreach_set("value",foam)
    return mesh


def _plume_pitch(radii,voxel):
    # A projected disk of radius r has per-axis variance r²/4.
    # The writer's quadratic spline has variance pitch²/4. Match
    # their total second moments, weighted by projected area.
    area = np.square(radii.astype(float))
    return min(voxel,float(np.sqrt((area @ area)/area.sum())))


class Mist:
    """Deposit drop and bubble cross sections once, in their respective media."""
    def __init__(self, destination=None):
        self.destination = destination
        self.origin = np.zeros(3)
        self.folder = None
        self.index = None
        self.materials = {}
        self.previous = {}
        self.slots = {}
        self.media = {}

    def reuse(self, objects):
        """Keep per-frame material overrides and shared edits across a rebake."""
        from pathlib import Path
        for obj in objects:
            path = bpy.path.basename(obj.data.filepath)
            gas = path.startswith("plume")
            # The first slot drives a volume, independent of the UI selection.
            slots = [(s.link,s.material,m) for s,m in zip(obj.material_slots,obj.data.materials)]
            mat = slots[0][1] if slots else None
            owner = obj.data.get("physika_volume_material")
            # An object override hides the generated data slot. Keep its
            # cleanup pointer even while the override supplies the shader.
            backing = owner if owner and any(owner in (used,base) for _,used,base in slots) else None
            self.slots[path] = slots,obj.active_material_index,backing
            prior = mat,bool(mat and owner==mat),obj.data.get("physika_air")
            self.previous[path] = prior
            if not mat or slots[0][0]=="OBJECT":
                continue
            if self.previous.setdefault(gas,prior)!=prior:
                self.previous[gas] = None

    def discard(self):
        if self.folder:
            import shutil
            from .physika_vsim import retry_sharing
            retry_sharing(shutil.rmtree, self.folder)

    def draw(self, obj, particles, voxel, tick, *, scene=None):
        if scene is None:
            scene = bpy.context.scene
        if particles is None:
            return []
        p, radii, phases, _, _, fine, limits, _ = particles
        if not fine.any():
            return []
        mesh = obj.data
        mask = np.zeros(len(mesh.vertices), bool)
        mask[-len(fine):] = fine
        keys = np.empty(len(mask),"i")
        mesh.attributes["id"].data.foreach_get("value",keys)
        keys = keys[-len(fine):]
        clouds = []
        try:
            for gas in (False,True):
                subset = (phases[fine]==3)==gas
                if not subset.any():
                    continue
                index = np.flatnonzero(fine)[subset]
                if gas:
                    # The area field already contains the full geometric
                    # cross section. Forward diffraction leaves the ray
                    # direction unchanged at this scale.
                    area = -p[index,3]
                    pitch = _plume_pitch(radii[phases==3],voxel)
                else:
                    # Extinction efficiency of two, including diffraction.
                    area = np.empty(len(mask),"f")
                    mesh.attributes["liquid.mist_area"].data.foreach_get("value",area)
                    area = area[mask][subset]
                    pitch = _mist_pitch(voxel)
                xyz = p[index,:3]
                clip = tuple(side[subset] for side in limits[:2])
                # Fine spray already has a nonempty clipped stencil. Keep
                # that grid: refining a sheet to 1/8 pitch costs 64x the tiles.
                grids = (_plume_grids(xyz,clip,pitch) if gas
                         else [(pitch,slice(None),xyz,clip,np.zeros(3))])
                for level,(h,sel,centres,bounds,origin) in enumerate(grids):
                    speed = packet_speed = p[index[sel],4:7]
                    if gas:
                        speed = _plume_velocity(centres,speed,h,bounds,scene.render,
                                                xyz[sel],origin,*limits[2:])
                    rows = np.ascontiguousarray(np.column_stack((
                        centres,area[sel],speed,*bounds)),dtype=float)
                    # The object's location is binary32. Keep the
                    # same residual as the mesh in both VDB transforms.
                    world = self.origin+origin
                    location = world.astype("f")
                    precision = _plume_precision(limits[2] if gas and len(limits)>2 else None)
                    width = np.dtype(precision).itemsize
                    cloud = self._volume(obj,tick,gas,h,rows,level,world-location,width,
                                         keys[index[sel]],xyz[sel]-origin,
                                         (scene.render,origin,limits[2] if len(limits)>2 else None,packet_speed))
                    clouds.append(cloud)
                    cloud.location = location
            mesh.attributes.new("liquid.mist","BOOLEAN","POINT").data.foreach_set("value",mask)
            return clouds
        except BaseException:
            for cloud in clouds:
                _remove_frame(cloud)
            raise

    def _volume(self, obj, tick, gas, pitch, rows, level, residual, width, keys=None, positions=None, motion=None):
        from pathlib import Path
        import ctypes
        from . import physika_vsim, volume
        if self.folder is None:
            self.folder = playback_cache.directory(self.destination)
        name = "Submerged air" if gas else "Water mist"
        kind = "plume" if gas else "mist"
        if level:
            kind += f"-{level}"
        path = self.folder/f"{kind}_{tick:07}.vdb"
        write = physika_vsim._native()["physika_liquid_mist_grid"]
        write.argtypes = (ctypes.c_char_p, ctypes.c_double, ctypes.c_void_p, ctypes.c_size_t,
                          ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_uint)
        write.restype = ctypes.c_void_p
        physika_vsim._text(write(str(path).encode(), pitch, rows.ctypes.data, len(rows), *residual, width))
        playback_cache.publish(path)
        checksum = playback_cache.digest(path)
        from . import liquid_air
        g = liquid_air.ANISOTROPY[gas]
        prior = self.previous.get(path.name,self.previous.get(gas))
        key = gas,prior
        if key not in self.media:
            self.media[key] = liquid_air.medium(name,gas,g,pitch,prior)
        material,graph,owned,point = self.media[key]
        self.materials[gas] = material
        data = bpy.data.volumes.new(name)
        data[playback_cache.DIGEST] = checksum
        if bpy.data.filepath:
            source = Path(bpy.data.filepath)
            base = source.parent if source.drive == path.drive else path.parent.parent
            data.filepath = bpy.path.relpath(str(path), start=str(base))
        else:
            data.filepath = str(path)
        volume.configure(data)
        slots,active,backing = self.slots.get(path.name,([("DATA",material,material)],0,None))
        if owned or backing:
            data["physika_volume_material"] = material if owned else backing
        if backing and slots[0][0]=="OBJECT" and slots[0][2]==backing:
            point = prior[2]
        if point:
            data["physika_air"] = point
        for _,_,base in slots:
            data.materials.append(base)
        cloud = install_frame(obj.users_collection[0], data, tick)
        try:
            for port,(link,slot,_) in zip(cloud.material_slots,slots):
                if link=="OBJECT":
                    port.link = link
                    port.material = slot
            cloud.active_material_index = active
            if graph:
                if keys is None:
                    keys = np.arange(len(rows),dtype="i")
                liquid_air.scatter(cloud,graph,pitch,rows,g,keys,residual,self.folder,
                                   self.index,rows[:,:3] if positions is None else positions,gas,motion)
            return cloud
        except BaseException:
            _remove_frame(cloud)
            raise


def _remove_frame(obj):
    mesh = obj.data
    action = obj.animation_data.action if obj.animation_data else None
    if obj.type=="VOLUME" or mesh.get("physika_air"):
        for modifier in list(obj.modifiers):
            graph = modifier.node_group if modifier.type=="NODES" else None
            if graph and graph.get("physika_air"):
                # 5.2 retains the Object input user when removing a live modifier.
                socket = graph.interface.items_tree.get("Parcels")
                if socket and hasattr(modifier,"properties"):
                    getattr(modifier.properties.inputs,socket.identifier).value = None
                obj.modifiers.remove(modifier)
                if not graph.users:
                    bpy.data.node_groups.remove(graph)
    if obj.type == "VOLUME":
        from . import dust
        point = mesh.get("physika_air")
        source = mesh.get("physika_parcels")
        dust.remove(obj)
        if source and not source.users:
            _remove_frame(source)
        if isinstance(point,bpy.types.Material) and point.get("physika_air") and not point.users:
            bpy.data.materials.remove(point)
    else:
        bpy.data.objects.remove(obj, do_unlink=True)
        if not mesh.users:
            text = mesh.get(playback_cache.INDEX)
            bpy.data.meshes.remove(mesh)
            if text and not text.users:
                bpy.data.texts.remove(text)
    if action and not action.users:
        bpy.data.actions.remove(action)


def install_frame(collection, mesh, frame):
    obj = bpy.data.objects.new(f"Liquid {frame:04}",mesh)
    try:
        collection.objects.link(obj)
        if obj.type == "MESH" and ("liquid.radius" in mesh.attributes or "liquid.cap" in mesh.attributes):
            _whitewater(obj)
        for key in ("hide_render","hide_viewport"):
            # Leave unevaluated objects hidden. An excluded collection
            # has no evaluated objects until it enters a view layer.
            for tick in (frame-1,frame,frame+1):
                setattr(obj,key,tick!=frame)
                obj.keyframe_insert(data_path=key,frame=tick)
    except BaseException:
        _remove_frame(obj)
        raise
    return obj


def _box(obj):
    transform = np.asarray(obj.matrix_world, dtype=np.float64)
    corners = np.asarray(obj.bound_box) @ transform[:3,:3].T
    from .liquid_surface import box_bounds
    center, half = box_bounds(corners)
    return center + transform[:3,3], half


def bake_liquid(name, *, colliders, executable=None, velocity=(0,0,0), inflow=False):
    """Bake one box volume and translating box colliders into the active scene."""
    from pathlib import Path
    import tempfile
    from . import liquid_recovery as recovery, executable as installed_binary
    from .manta_import import export_colliders
    from .records import intent, validate_targets, OWNERS

    scene = bpy.context.scene
    rows = [r for r in intent() if r["kind"]=="liquid" and r["name"]==name]
    if len(rows)!=1 or len(rows[0]["targets"])!=1 or not colliders:
        raise Error("liquid","bad_target","Expected one source and at least one collider.",
                    "Use a named liquid box and a list of collider boxes.")
    validate_targets(scene, {}, rows, set())
    first,last = scene.frame_start,scene.frame_end
    binary = Path(executable) if executable else None
    if binary and binary.stem == "liquid_study":
        binary = binary.with_name("physika_engine"+binary.suffix)
    engine = installed_binary(binary)
    collection = bpy.data.collections.new(name+" liquid")
    previous = frame_position(scene)
    try:
        sample_frame(scene, first, None)
        vx,vy,vz = map(float,velocity)
        row = dict(rows[0],vx=vx,vy=vy,vz=vz,inflow=int(inflow))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
            src = Path(work)/"input.vsim"
            solids = []
            def sample(frame, graph):
                boxes = [_box(ob.evaluated_get(graph)) for ob in colliders]
                solids.append([(c-h,c+h) for c,h in boxes])
            export_colliders(bpy.context,colliders,[row],first,last,src,sample=sample)
            row["solids"] = solids
            source = scene[OWNERS][row["targets"][0]]
            with recovery.session(scene, source, engine, src, first, None, study=name) as saved:
                for _ in saved.solve(engine, first, last-first+1, []):
                    pass
                protect = recovery.protected(scene, None, study=row)
                scene.collection.children.link(collection)
                with install([row], saved.reader, scene, first, first+saved.kept-1,
                             collection=collection, saved=saved) as frames:
                    if saved.error and protect:
                        message = recovery.describe(saved.error, source, first+saved.kept, saved)
                        raise ValueError(recovery.preserved(message, saved.done))
                    for frame in frames:
                        frame["physika_take_owner"] = row["targets"][0]
                        if saved.error:
                            frame["physika_incomplete"] = first+saved.kept
                saved.complete = saved.error is None
                if saved.error:
                    raise recovery.stopped(saved.error, recovery.describe(saved.error, source, first+saved.kept, saved))
        result = dict(ok=True,collection=collection.name,frames=last-first+1)
        if saved.resume >= 0:
            result["resume_tick"] = saved.resume
        return result
    except Exception as exc:
        if getattr(exc, "kept", False):
            raise
        bpy.data.collections.remove(collection)
        if isinstance(exc, Error):
            raise
        raise Error("liquid","study",str(exc),"Check geometry, marker budget and engine path.") from exc
    finally:
        go_to(scene, previous[0],subframe=previous[1])


def float_box(obj, *, density):
    """Set the mass of an active rigid box from its density in kg/m³."""
    rb = obj.rigid_body
    if (not rb or rb.type != "ACTIVE" or rb.kinematic or rb.collision_shape != "BOX"
            or not np.isfinite(density) or density <= 0):
        raise Error("liquid", "bad_target", "Expected a dynamic rigid box and positive density.",
                    "Use an active, unanimated BOX collider and specify density in kg/m³.")
    bpy.context.view_layer.update()
    mass = float(np.prod(obj.dimensions)) * density
    limits = rb.bl_rna.properties["mass"]
    if not limits.hard_min <= mass <= limits.hard_max:
        raise ValueError("Box mass is outside Blender's rigid body range.")
    rb.mass = mass


def is_generated(obj):
    return ((obj.type == "MESH" and obj.get("physika_liquid")) or
            (obj.type == "VOLUME" and obj.get("physika_mist")))


def generated(scene):
    return filter(is_generated, scene.objects)


def retire(links):
    for obj in {obj for obj,_ in links}:
        if not obj.users:
            _remove_frame(obj)
    if links:
        playback_cache.refresh()


# Limit the number of simultaneous density grids. Keep the cache reader,
# Blender data creation and publication in frame order on the main thread.
_WORKERS = 4
# One retained 100 m² cap test (9,709,049 rows of six doubles).
# A single larger frame still runs, with no other frames in flight.
_QUEUE_BYTES = 9709049*6*8
_CAP_UNIT = np.pi*(.0005/4)**2


def _frame_bytes(markers,ids):
    # Clipping and packing only remove area. Each ID consumes a
    # prefix of its seeded stream, including at most one partial disk.
    # Count that stream in bounded batches before venting. Once the
    # frame must run alone, a more precise count cannot change admission.
    size = markers.nbytes+ids.nbytes
    surface = (markers[:,3]<0)&(markers[:,7]>0)
    if surface.any():
        for index,_,_ in _film_samples(-markers[surface,3],ids[surface]):
            size += len(index)*6*8
            if size>_QUEUE_BYTES:
                break
    return size


def _durations(reader):
    return (float(Fraction(span["dt"])) for span in reader.manifest["clock"]["spans"]
            for _ in range(span["ticks"]))


def _frames(pool,reader,i,row,count):
    from .liquid_surface import spray_cloud, material_rows
    rows = None
    previous = None
    receivers = None
    pending = deque()
    reserved = 0
    for k in range(count):
        table = f"liquid.{i}"
        xyz = np.frombuffer(reader.column(k,table,"P"),"<f4").reshape(-1,3)
        if k==1:
            # The first published tick guarantees the manifest is ready,
            # including variable time scales on animated worlds.
            steps = _durations(reader)
        dt = next(steps) if k else None
        cuts = Receivers(reader,k,row)
        motion,body_motion = cuts.motion(receivers,dt)
        # Tick zero seeds the history. A pause must not advance it.
        if dt!=0:
            receivers = cuts.history()
        if not len(xyz):
            previous = None
            continue
        w = np.frombuffer(reader.column(k,table,"liquid.weight"),"<f4")
        velocity = np.frombuffer(reader.column(k,table,"v"),"<f4").reshape(-1,3)
        area,age,phase = (np.frombuffer(reader.column(k,table,"liquid."+key),"<u4" if key=="phase" else "<f4")
                          for key in ("area","age","phase"))
        ids = np.frombuffer(reader.column(k,table,"liquid.id"),"<u8")
        schema = reader.manifest.get("schemas",{}).get(table,())
        if any(c["name"]=="liquid.gas_volume" for c in schema):
            gas = np.frombuffer(reader.column(k,table,"liquid.gas_volume"),"<f4")
        elif area.any() or ((phase==2)|(phase==3)).any():
            raise ValueError("This older take has air without gas volume. Please bake again.")
        else:
            gas = np.zeros_like(area)
        markers = np.column_stack((xyz,w-area,velocity,np.where((phase==3)|(phase==4),-age,age),gas))
        gravity = np.linalg.norm(reader.manifest.get("gravity", (0, 0, -9.81)))
        density = row.get("profile", {}).get("density", 1000)
        if k==0 and count>1:
            rows = material_rows(xyz,ids,row["voxel"])
        cost = _frame_bytes(markers,ids)
        if rows is not None and k:
            # One initial-ID lookup and three material axes per live donor.
            cost += 4*len(rows[0])+36*len(ids)
        while pending and (len(pending)>=_WORKERS or reserved+cost>_QUEUE_BYTES):
            frame,size,result = pending.popleft()
            yield frame,result.result()
            del result
            reserved -= size
        drops = spray_cloud(markers,row["voxel"],ids,previous,dt,density*gravity)
        previous = drops
        pending.append((k,cost,pool.submit(_prepare,markers,row["voxel"],ids,row.get("smoothing",4),
                                         row.get("samples",3),row.get("bounds"),cuts.solids,drops,cuts.walls,
                                         cuts.bodies,motion,body_motion,(cuts.boxes,cuts.frames),
                                         gravity,rows if k else None)))
        reserved += cost
    while pending:
        frame,_,result = pending.popleft()
        yield frame,result.result()
        del result


class _Playback(list):
    """A saved copy owns the water folders even if the live scene rolls back."""
    def __init__(self):
        super().__init__()
        self.clouds = []

    def commit(self):
        self.clouds.clear()


def prepare(saved, row, job, scratch):
    """Yield only while the surface is plain arrays. No Blender IDs to save."""
    # Stream each numeric array through a private, automatically unlinked
    # file. Keep only its shape in memory until the synchronous import.
    def store(value):
        if isinstance(value, (tuple, list)):
            parts = [store(v) for v in value]
            return lambda: tuple(read() for read in parts)
        if not isinstance(value, np.ndarray):
            return lambda: value
        shape, dtype, n = value.shape, value.dtype, value.size
        value.tofile(scratch)
        return lambda: np.fromfile(scratch, dtype, n).reshape(shape)

    surfaces = []
    with ThreadPoolExecutor(_WORKERS) as pool:
        try:
            for tick, arrays in _frames(pool, saved.reader, 0, row, saved.done):
                surfaces.append((tick, store(arrays)))
                del arrays
                yield True
                if job.cancelled and not saved.error:
                    raise InterruptedError("Bake cancelled")
        except (MemoryError, InterruptedError) as exc:
            saved.error = exc
            saved.kept = surfaces[-1][0]+1 if surfaces else 0
    scratch.seek(0)
    return ((tick, read()) for tick, read in surfaces)


@contextmanager
def install(rows,reader,scene,first,last,existing=None,*,collection=None,destination=None,
            saved=None,prepared=None):
    from . import dust
    from .records import OWNERS
    imported = rows[0]["targets"][0] if rows and "bounds" in rows[0] else None
    if existing is None:
        existing = generated(scene)
    names = {row["name"] for row in rows}
    previous = [] if imported else dust.cached(scene,lambda _: (
        o for o in existing if "physika_domain" not in o
        and (collection is None or (o.get("physika_liquid") or o.get("physika_mist")) in names)))
    created = _Playback()
    locked = scene.render.use_lock_interface
    hidden = {obj:(obj.hide_render,obj.hide_viewport) for frame,_ in previous
              if (obj:=frame.get("physika_water_source")) is not None}

    try:
        with dust.detached(previous), ThreadPoolExecutor(_WORKERS) as pool, ExitStack() as publish:
            from .manta_import import restore
            restore(scene, previous)
            for i,row in enumerate(rows):
                obj = scene[OWNERS][row["targets"][0]]
                hidden.setdefault(obj,(obj.hide_render,obj.hide_viewport))
                original = obj.hide_render,obj.hide_viewport
                mist = Mist(destination)
                if imported:
                    mist.reuse(o for o in generated(scene) if o.type=="VOLUME" and o.get("physika_domain")==obj)
                    mist.origin = np.asarray(row["origin"],dtype=float)
                else:
                    mist.reuse(o for o,_ in previous if o.get("physika_mist")==row["name"])
                created.clouds.append(mist)
                first_mesh = True
                complete = 0
                try:
                    data = prepared if prepared is not None else _frames(pool,reader,i,row,last-first+1)
                    for k,arrays in data:
                        mesh = _mesh(*arrays)
                        mesh.materials.append(obj.active_material or _water_material())
                        frame = install_frame(collection if collection is not None else scene.collection,mesh,k+first)
                        created.append(frame)
                        if first_mesh:
                            head = frame
                            mist.folder = playback_cache.directory(destination)
                            mist.index = playback_cache.index(mist.folder)
                        mesh[playback_cache.INDEX] = mist.index
                        if imported:
                            # Object transforms are binary32. Keep the sub-ULP
                            # part of a distant lattice origin in mesh space.
                            from mathutils import Matrix
                            frame.location = row["origin"]
                            offset = [o-x for o,x in zip(row["origin"],frame.location)]
                            if any(offset):
                                mesh.transform(Matrix.Translation(offset))
                        clouds = mist.draw(frame, arrays[1], row["voxel"], k+first, scene=scene)
                        del arrays
                        created.extend(clouds)
                        for cloud in clouds:
                            cloud["physika_mist"] = row["name"]
                            cloud.data[playback_cache.TICK] = k+first
                        playback_cache.store(mesh,mist.folder,k+first)
                        frame["physika_liquid"] = row["name"]
                        frame["physika_first"] = first_mesh
                        if not imported and first_mesh and not any(f.get("physika_water_source")==obj for f in created):
                            obj.hide_render = obj.hide_viewport = True
                            frame["physika_water_source"] = obj
                            frame["physika_hidden"],frame["physika_view_hidden"] = original
                        first_mesh = False
                        complete, through = len(created), k+1
                except (MemoryError, InterruptedError) as exc:
                    # The solver can be ahead of surface construction. Retain
                    # every raw tick, but publish only complete display frames.
                    if not saved or not complete:
                        raise
                    saved.error, saved.kept = exc, through
                    while len(created) > complete:
                        _remove_frame(created.pop())
                if not first_mesh and reader is not None:
                    # Keep the take's time base even across empty surface ticks.
                    steps = list(_durations(reader)) if last > first else []
                    if saved:
                        steps = steps[:max(0, saved.kept-1)]
                    head["physika_liquid_clock"] = dict(first=first, steps=steps)
            if imported and not created and not (saved and saved.error):
                raise ValueError("No liquid remained in the domain on any frame.")
            if created:
                # Evaluate the new visibility keys before selecting the initial window.
                go_to(scene, *frame_position(scene))
                playback_cache.register()
                # Initial I/O errors still abort the entire installation.
                # An inactive scene's original objects can still have their
                # initial visibility even after its graph evaluated the keys.
                graph = scene.view_layers[0].depsgraph
                for data in playback_cache.window(created,scene.frame_current_final,graph):
                    if isinstance(data,bpy.types.Mesh):
                        playback_cache.ensure(data)
            if imported and created:
                from .manta_import import replacing_playback, playback
                publish.enter_context(replacing_playback(scene,obj,created[0],playback,dust.retire,frames=created))
            yield created
    except BaseException:
        scene.render.use_lock_interface = locked
        for obj,value in hidden.items():
            obj.hide_render,obj.hide_viewport = value
        for frame in created:
            _remove_frame(frame)
        for mist in created.clouds:
            mist.discard()
        if created:
            playback_cache.refresh()
        raise
    dust.cleanup(retire,previous)


def export_liquid(obj, path):
    """Write a baked frame's triangle mesh and whitewater points to one NPZ."""
    with playback_cache.export_frame(obj.data) as mesh:
        _export(mesh,path)


def _ids(mesh,mask):
    def word(shift):
        values = np.empty(len(mesh.vertices),"i")
        mesh.attributes[f"liquid.id{shift}"].data.foreach_get("value",values)
        return values.view("u4")[mask].astype("u8")
    return word(0) | (word(32)<<32)


def _export_spray(phase, radius, count, ids, mist):
    """Match the baked daughter positions and velocities in add_particles order."""
    children = np.flatnonzero((phase==1)&(radius==0))
    parents = np.flatnonzero((phase==1)&(count>1))
    single = (phase==1)&(count==1)
    mist[single] = radius[single]<=MIST_RADIUS
    ids[single] = drop_ids(ids[single],np.where(mist[single],MIST_SLOT,0))
    start = 0
    for batch,draw in drop_batches(ids[parents],radius[parents],count[parents]):
        rows = parents[batch]
        small,volume,n = mist_share(draw)
        # Where the volume grid didn't fit, the mesh also has individual
        # fine drops. Skip them on export, just as in the point formats.
        i,slot = np.nonzero(~small | ~mist[rows,None])
        points = children[start:start+len(i)]
        start += len(i)
        coarse = ~small[i,slot]
        points = points[coarse]
        radius[points] = draw[i[coarse],slot[coarse]]
        count[points] = 1
        ids[points] = drop_ids(ids[rows[i[coarse]]],slot[coarse])
        radius[rows] = volume
        count[rows] = n
        ids[rows] = drop_ids(ids[rows],np.uint64(MIST_SLOT))
        mist[rows] = n>0


def _export(mesh,path):
    mesh.calc_loop_triangles()
    xyz = np.empty((len(mesh.vertices),3),"f")
    faces = np.empty((len(mesh.loop_triangles),3),"i")
    mesh.vertices.foreach_get("co",xyz.ravel())
    mesh.loop_triangles.foreach_get("vertices",faces.ravel())

    def column(key, dtype="f"):
        values = np.zeros(len(xyz),dtype)
        if key in mesh.attributes:
            mesh.attributes[key].data.foreach_get("value",values)
        return values

    phase = column("liquid.phase").astype("u4")
    radius = column("liquid.radius")
    count = column("liquid.count")
    ids = _ids(mesh,slice(None)) if "liquid.id0" in mesh.attributes else None
    samples = ids is not None and "liquid.size" in mesh.attributes and "liquid.count" in mesh.attributes
    if samples:
        mist = column("liquid.mist","?")
        _export_spray(phase,radius,count,ids,mist)
    secondary = (phase!=0)&(radius>0)
    bulk = (phase==0) & (column("liquid.cap")==0)
    velocity = np.zeros_like(xyz)
    if "velocity" in mesh.attributes:
        mesh.attributes["velocity"].data.foreach_get("vector",velocity.ravel())
    result = dict(vertices=xyz[bulk], vertex_velocity=velocity[bulk], triangles=(np.cumsum(bulk,dtype="i")-1)[faces],
                  foam=column("liquid.foam")[bulk], P=xyz[secondary], v=velocity[secondary],
                  phase=phase[secondary], radius=radius[secondary],
                  age=column("liquid.age")[secondary])
    if "liquid.gas_volume" in mesh.attributes:
        result["gas_volume"] = column("liquid.gas_volume")[secondary]
    # Earlier bakes contain only parcel radii. Preserve their original
    # schema instead of exporting zero multiplicities for live points.
    if not secondary.any() or "liquid.count" in mesh.attributes:
        result["count"] = count[secondary]
    if ids is not None:
        result["id"] = ids[secondary]
    if samples:
        result["mist"] = mist[secondary]
    with open(path,"xb") as f:
        np.savez(f,**result)
