# SPDX-License-Identifier: GPL-3.0-or-later
"""Lower a Mantaflow liquid domain to a single interacting marker table."""
from math import ceil
from pathlib import Path
from .schema import Error, MODULES
import tempfile

from .liquid_surface import source_union
from .manta_import import export_colliders, inspect_domain, playback_collections, same_members, write_report

SIDES = ("left", "right", "front", "back", "bottom", "top")
SECONDARY = ("use_spray_particles", "use_foam_particles", "use_bubble_particles")


def secondary_types(d):
    return sum(1 << i for i, key in enumerate(SECONDARY) if d[key])


def whitewater(d):
    types = secondary_types(d)
    if not types:
        return dict(types=0,trappedair=[0,0],wavecrest=[0,0],energy=[0,0],
                    sampling=[0,0],lifetime=[0,0],buoyancy=0,drag=0)

    def limits(field):
        return [d[f"sndparticle_potential_{end}_{field}"] for end in ("min","max")]

    # Blender advances Mantaflow by 0.1 × 25 / fps per unscaled frame.
    return dict(types=types,
                trappedair=limits("trappedair"), wavecrest=limits("wavecrest"),
                energy=limits("energy"),
                sampling=[d["sndparticle_sampling_trappedair"],d["sndparticle_sampling_wavecrest"]],
                lifetime=[d["sndparticle_life_"+end]/2.5 for end in ("min","max")],
                buoyancy=d["sndparticle_bubble_buoyancy"], drag=d["sndparticle_bubble_drag"])


def step_notice(adaptive, cfl, low, high):
    """Describe the request before velocities and rigid contacts are known."""
    if not adaptive:
        return ["Saved time settings now apply.", "Off requests 1 step per frame.",
                "Safety or motion can add steps."]
    if cfl <= 0 or low > high:
        return ["Check CFL and the step range."]
    lines = ["Saved time settings now apply."]
    if (low, high, cfl) == (1, 4, 2):
        return []
    count = str(high) if low == high else f"{low}–{high}"
    lines.append(f"Requests {count} step{'s' if high != 1 else ''} per frame.")
    # For the same travel, a frame taking N automatic steps covers
    # at most 2N cells. Max Steps alone is not a cost multiplier.
    factor = min(high, max(low, ceil(2 / cfl)))
    if factor > 1:
        lines.extend([f"Can take up to {factor} times", "as long as the default", "at the same speed."])
    elif cfl >= 2:
        lines.append("Uses the same target as default.")
    return lines + ["Max limits extra CFL steps.", "The automatic steps still apply.",
                    "Inlets or contact can add steps."]


def domain_settings(report, obj, d, overrides=None):
    values = report.read(obj, d, "domain_type resolution_max cache_frame_start cache_frame_end "
                         "cache_frame_offset time_scale fluid_group effector_group force_collection "
                         "use_guide simulation_method flip_ratio use_fractions use_mesh mesh_scale "
                         "mesh_generator mesh_particle_radius mesh_smoothen_pos mesh_smoothen_neg "
                         "mesh_concave_lower mesh_concave_upper particle_number particle_min particle_max "
                         "particle_radius particle_randomness particle_band_width use_flip_particles "
                         "use_diffusion viscosity_base viscosity_exponent surface_tension use_viscosity "
                         "viscosity_value use_spray_particles use_foam_particles use_bubble_particles "
                         "use_tracer_particles use_adaptive_timesteps timesteps_min timesteps_max cfl_condition",
                         overrides=overrides)
    if any(values[key] for key in SECONDARY):
        values.update(report.read(obj, d, "sndparticle_potential_min_trappedair sndparticle_potential_max_trappedair "
                                  "sndparticle_potential_min_wavecrest sndparticle_potential_max_wavecrest "
                                  "sndparticle_potential_min_energy sndparticle_potential_max_energy "
                                  "sndparticle_sampling_trappedair sndparticle_sampling_wavecrest "
                                  "sndparticle_life_min sndparticle_life_max "
                                  "sndparticle_bubble_buoyancy sndparticle_bubble_drag"))
        settings = whitewater(values)
        for field in ("trappedair","wavecrest","energy","lifetime"):
            lo,hi = settings[field]
            if lo>hi:
                key = "sndparticle_life_min" if field=="lifetime" else "sndparticle_potential_min_"+field
                report.block(obj,key,"Choose a minimum no greater than the maximum.")
    if d.use_tracer_particles:
        report.block(obj, "use_tracer_particles", "No tracer system is published. Disable tracers or bake with Mantaflow.")
    if d.use_fractions:
        report.read(obj, d, "fractions_threshold fractions_distance")
    report.read(obj, d, "use_speed_vectors sys_particle_maximum")
    if d.use_diffusion and d.surface_tension:
        report.block(obj, "surface_tension", "Set surface tension to zero or use Mantaflow.")
    if d.cache_frame_end <= d.cache_frame_start:
        report.block(obj, "cache_frame_end", "Bake at least two frames.")
    if values["use_adaptive_timesteps"]:
        if values["cfl_condition"] <= 0:
            report.block(obj, "cfl_condition", "Use a positive CFL number.")
        if values["timesteps_min"] > values["timesteps_max"]:
            report.block(obj, "timesteps_min", "Set Minimum at or below Timesteps Maximum.")
    if d.time_scale <= 0:
        report.block(obj, "time_scale", "Choose a positive time scale.")
    return values


def volumes(obj, velocity, behavior, voxel):
    """Use nonzero winding. Matching shells add and reversed interiors carve cavities."""
    import bmesh
    from math import ceil, floor, fsum
    from collections import defaultdict
    mesh = bmesh.new()
    try:
        mesh.from_mesh(obj.data)
        mesh.transform(obj.matrix_world)
        if not mesh.faces:
            raise ValueError("This flow has no faces. Use a closed mesh such as a cube.")
        if not all(e.is_manifold for e in mesh.edges):
            problem = ("This mesh has open edges, so it cannot hold water." if any(e.is_boundary for e in mesh.edges)
                       else "Each edge of a flow must belong to exactly two faces.")
            raise ValueError(f"{problem} In Edit Mode, switch to vertex selection and use "
                             "Select > Select All by Trait > Non Manifold. Close any holes or use a closed mesh.")
        if not all(e.is_contiguous for e in mesh.edges):
            raise ValueError("Orient the faces consistently within each closed shell.")
        axes = [sorted(set(v.co[i] for v in mesh.verts)) for i in range(3)]
        # A closed shell on the six bounding planes has one inlet
        # footprint regardless of its tessellation. The signed covering
        # of the top plane counts complete shells, including cancellations.
        bounds = [(a[0],a[-1]) for a in axes]
        if all(any(all(v.co[i]==side for v in face.verts)
                   for i,pair in enumerate(bounds) for side in pair) for face in mesh.faces):
            (x0,x1),(y0,y1),(z0,z1) = bounds
            twice_area = 2*(x1-x0)*(y1-y0)
            if twice_area<=0 or z1<=z0:
                raise ValueError("Use a source with positive volume.")
            def terms():
                for face in mesh.faces:
                    if all(v.co.z==z1 for v in face.verts):
                        for loop in face.loops:
                            a,b = loop.vert.co,loop.link_loop_next.vert.co
                            yield (a.x-x0)*(b.y-y0)-(a.y-y0)*(b.x-x0)
            if not round(fsum(terms())/twice_area):
                raise ValueError("No interior samples. Check the winding of coincident shells.")
            return [dict(center=[(a+b)/2 for a,b in bounds], size=[b-a for a,b in bounds],
                         behavior=behavior, velocity=velocity)]
        if behavior == "OUTFLOW":
            raise ValueError("Use an axis-aligned box for drains.")
        triangles = [[tuple(loop.vert.co) for loop in tri] for tri in mesh.calc_loop_triangles()]
    finally:
        mesh.free()
    # Winding depends only on geometry. A velocity edit must not
    # change the discretisation of the volume or its boundary.
    order = (0, 1, 2)
    axes = [axes[a] for a in order]
    lo = [a[0] for a in axes]
    hi = [a[-1] for a in axes]
    nx,ny = [max(1,ceil((hi[i]-lo[i])*2/voxel)) for i in range(2)]
    if nx*ny>1000000:
        raise ValueError("Source exceeds the marker budget. Reduce resolution.")
    dx,dy = (hi[0]-lo[0])/nx,(hi[1]-lo[1])/ny
    # Rasterize projected triangles once. A half-open edge rule assigns
    # shared edges to one triangle even at large world offsets. Repeated
    # nearest-hit ray casts can step over thin folds or hit a face twice.
    columns = defaultdict(list)
    for tri in triangles:
        tri = [tuple(v[a] for a in order) for v in tri]
        a,b,c = tri
        area = (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
        if not area:
            continue
        if area < 0:
            b,c = c,b
        edges = [(b,c),(c,a),(a,b)]
        def span(axis, pitch, n):
            lower,upper = min(v[axis] for v in tri),max(v[axis] for v in tri)
            return range(max(0,floor((lower-lo[axis])/pitch)), min(n,1+floor((upper-lo[axis])/pitch)))
        for i in span(0,dx,nx):
            x = lo[0]+(i+.5)*dx
            for j in span(1,dy,ny):
                y = lo[1]+(j+.5)*dy
                weights = []
                for u,v in edges:
                    w = (u[0]-x)*(v[1]-y)-(u[1]-y)*(v[0]-x)
                    if w < 0 or (w == 0 and u[:2] > v[:2]):
                        break
                    weights.append(w)
                else:
                    z = sum(w*p[2] for w,p in zip(weights,(a,b,c)))/abs(area)
                    columns[i,j].append((z,1 if area<0 else -1))
    # Non-zero winding keeps overlap filled and respects oriented
    # cavities. Group coincident hits before deciding on a transition.
    from itertools import groupby
    result = []
    for (i,j),hits in sorted(columns.items()):
        winding = 0
        for height,events in groupby(sorted(hits),lambda event:event[0]):
            previous = winding
            winding += sum(delta for _,delta in events)
            if not previous and winding:
                start = height
            elif previous and not winding:
                center = [lo[0]+(i+.5)*dx,lo[1]+(j+.5)*dy,(start+height)/2]
                size = [dx,dy,height-start]
                result.append(dict(center=[center[order.index(a)] for a in range(3)],
                                   size=[size[order.index(a)] for a in range(3)],
                                   behavior=behavior,velocity=velocity))
        if winding:
            raise ValueError("Ambiguous mesh intersections. Apply transforms and repair the source.")
    if not result:
        raise ValueError("No interior samples. Increase resolution.")
    return result


def flow_box(f):
    velocity = list(f.velocity_coord) if f.use_initial_velocity else [0., 0., 0.]
    behavior = f.flow_behavior
    if behavior == "INFLOW":
        behavior = "FLUX" if f.use_initial_velocity else "RESERVOIR"
    return velocity, behavior


def flow_settings(report, obj, f, voxel):
    values = report.read(obj, f, "flow_type flow_behavior flow_source use_inflow use_plane_init "
                         "surface_distance subframes use_initial_velocity velocity_coord velocity_factor "
                         "velocity_normal velocity_random")
    if f.flow_type != "LIQUID" or f.flow_source != "MESH":
        report.block(obj, "flow_type", "Use a liquid mesh flow.")
    if f.use_plane_init or f.subframes:
        report.block(obj, "use_plane_init" if f.use_plane_init else "subframes",
                     "Use a closed stationary volume without sampling substeps.")
    velocity, behavior = flow_box(f)
    if f.use_initial_velocity and (f.velocity_normal or f.velocity_random):
        report.block(obj, "velocity_normal" if f.velocity_normal else "velocity_random",
                     "Use only coordinate velocity.")
    if f.surface_distance:
        report.block(obj, "surface_distance", "Set liquid surface emission to zero.")
    if obj.type == "MESH" and voxel>0:
        try:
            values["boxes"] = volumes(obj,velocity,behavior,voxel)
        except ValueError as exc:
            report.block(obj, "data", str(exc))
    else:
        report.block(obj, "data", "Use a mesh flow and positive voxel width.")
    return values


def validate(report, obj, d, flows, effectors):
    if "bounds" in d:
        lo,hi = d["bounds"]
        corners = {tuple(obj.matrix_world @ v.co) for v in obj.original.data.vertices}
        if len(corners)!=8 or any(any(p[i] not in (lo[i],hi[i]) for i in range(3)) for p in corners):
            report.block(obj, "data", "Use an unrotated cube for the domain. Scale it to fit the scene.")
    if d.get("voxel",0)>0:
        lower,upper = lattice(d)[1]
        if any(a>=b for a,b in zip(lower,upper)):
            report.block(obj,"resolution_max","Increase resolution to leave space inside the closed borders.")
    voxel = MODULES["liquid"]["parameters"]["voxel"]
    if not voxel["min"] <= d.get("voxel",0) <= voxel["max"]:
        report.block(obj, "resolution_max",
                     f"Choose a voxel width from {voxel['min']} to {voxel['max']} metre.")
    sources = [f for f in flows if f["flow_behavior"] != "OUTFLOW"]
    if not sources:
        report.block(obj, "fluid_group", "Add a liquid flow and set Flow Behavior to Geometry or Inflow. Check Collections > Flow on the domain.")
    elif not any(f["use_inflow"] for f in sources):
        source = sources[0]
        remedy = "Turn on Use Flow to enable this liquid source."
        if source["flow_behavior"] == "GEOMETRY":
            remedy = "Use Flow is off. Switch Flow Behavior to Inflow, enable Use Flow, then switch back to Geometry."
        report.block(source.owner, "use_inflow", remedy)
    for e in effectors:
        if e["use_effector"] and e["effector_type"] == "COLLISION":
            for key, default in (("surface_distance",0), ("velocity_factor",1),
                                 ("subframes",0), ("use_plane_init",False)):
                if e[key]!=default:
                    report.block(e.owner, key, f"Set {key} to {default}.")
    targets = dict(use_adaptive_timesteps="off requests one step subject to stability and rigid motion",
                   cfl_condition="target travel in cells per liquid step when adaptive",
                   timesteps_min="minimum liquid steps per frame when adaptive",
                   timesteps_max="limits extra CFL steps above automatic motion",
                   simulation_method="staggered affine transfer for APIC or blended FLIP",
                   use_fractions="cut-cell collider coverage is always active",
                   fractions_threshold="ignored, solver computes fractional face coverage",
                   fractions_distance="ignored, solver samples the collision surface directly",
                   viscosity_value="scaled by squared domain length and added to implicit diffusion",
                   use_speed_vectors="ignored, playback meshes carry no motion vectors",
                   sys_particle_maximum="replaced by the solver marker budget",
                   velocity_coord="world m/s", use_inflow="enabled for entire bake",
                   surface_distance="exact box or collider surface, no emission band",
                   flow_source="closed mesh at half-cell pitch or exact box", flow_behavior="initial fill, inward boundary flux with initial velocity enabled, reservoir otherwise, or swept drain",
                   use_mesh="always output a native mesh sequence", mesh_scale="surface samples per cell, minimum 3",
                   mesh_particle_radius="density filter width", mesh_smoothen_pos="density smoothing",
                   mesh_smoothen_neg="density smoothing", viscosity_base="base × 10⁻ᵉˣᵖ m²/s when diffusion enabled",
                   viscosity_exponent="negative power of ten", flip_ratio="solver controlled FLIP blend")
    for prop in report.properties:
        key = prop["property"]
        if key.startswith("use_collision_border_"):
            prop["target"] = "one-cell solid border" if prop["value"] else "open boundary"
        elif key in SECONDARY:
            prop["target"] = "whitewater point phase" if prop["value"] else "disabled"
        elif key.startswith("sndparticle_"):
            prop["target"] = ("lifetime in simulation seconds = Mantaflow value ÷ 2.5" if "_life_" in key
                              else "whitewater "+key.removeprefix("sndparticle_").replace("_"," "))
        elif key in targets:
            prop["target"] = targets[key]
        elif key.startswith(("mesh_", "particle_", "use_flip")):
            prop["target"] = "replaced by volume-weighted markers and fitted density contour"


def lattice(d):
    # Pressure samples live at integer coordinates. Anchor the first cell
    # centre to the cage and put solid boundaries on MAC faces. A wall
    # through a cell centre pins even tangential motion in that layer.
    lo,hi = d["bounds"]
    h = d["voxel"]
    if "closed" in d["walls"].values():
        origin = [v+.5*h for v in lo]
    else:
        # Preserve cell grouping and red/black parity through all 12
        # pressure levels. The solver reads voxel widths as float32.
        from ctypes import c_float
        pitch = (1 << 12)*c_float(h).value
        origin = [round((l+r)/(2*pitch))*pitch for l,r in zip(lo,hi)]
    bounds = [[x-o for x,o in zip(side,origin)] for side in (lo,hi)]
    for i,side in enumerate(SIDES):
        if d["walls"][side]=="closed":
            axis = i//2
            cells = round((hi[axis]-lo[axis])/h)
            # Reserve the exterior cell for the closed border.
            bounds[i%2][axis] = (cells-1.5 if i%2 else .5)*h
    return origin,bounds


def walls(writer, row):
    lo, hi = row["bounds"]
    leaves = []
    for i,side in enumerate(SIDES):
        if row["walls"][side] != "closed":
            continue
        axis = i//2
        width = row["voxel"]
        center = [(a+b)/2 for a,b in zip(lo,hi)]
        radius = [(b-a)/2+width for a,b in zip(lo,hi)]
        radius[axis] = width
        center[axis] = hi[axis]+width if i%2 else lo[axis]-width
        leaves.append(dict(shape=writer.shape("BOX",dict(data=tuple(radius))), P=center,
                           orient=[0,0,0,1], scale=[1,1,1], margin=0.))
    return writer.shape("COMPOUND",{},leaves) if leaves else writer.shape("EMPTY",{})


def receiver(obj):
    rb = obj.rigid_body
    return rb and rb.type == "ACTIVE" and rb.enabled and not rb.kinematic


def clipped(d, flows):
    origin,bounds = lattice(d)
    domain_bounds = [[x+o for x,o in zip(side,origin)] for side in bounds]
    boxes = list(source_union(flows,domain_bounds))
    for box in boxes:
        box["center"] = [x-o for x,o in zip(box["center"],origin)]
    return origin, bounds, boxes


def bake(context, domain, engine, report, path, *, liquid_fields=None, job=None, recover=False, restored=None):
    from . import liquid_recovery as recovery
    from .records import Sources
    from .liquid import install, prepare
    scene = context.scene
    d = report["domain"]
    first, last = d["cache_frame_start"], d["cache_frame_end"]
    if not playback_collections(scene,domain):
        report["blockers"].append(dict(object=domain.name, property="users_collection",
                                       remedy="Move the liquid domain into an editable local collection."))
    write_report(report,path)
    if report["blockers"]:
        b = report["blockers"][0]
        raise ValueError(f"{b['object']} — {b['remedy']} See {path}")
    origin, bounds, boxes = clipped(d, report["flows"])
    report["grid_origin"] = origin
    if not any(b["behavior"]!="OUTFLOW" for b in boxes):
        source = next(f["object"] for f in report["flows"] if f["use_inflow"] and f["flow_behavior"] != "OUTFLOW")
        remedy = f"Move ‘{source}’ or another enabled liquid source inside ‘{domain.name}’, clear of closed walls."
        report["blockers"].append(dict(object=domain.name,property="fluid_group",remedy=remedy))
        write_report(report,path)
        raise ValueError(f"{remedy} See {path}")
    from . import liquid_quality
    if not recover:
        started = liquid_quality.before_bake(context, domain, engine, report, path, boxes)
    row = dict(kind="liquid", name=domain.name, targets=[Sources(scene,1)(domain)], material="water",
               profile=dict(density=1000, viscosity=d["viscosity"]), voxel=d["voxel"],
               closed=sum(1 << i for i, side in enumerate(SIDES) if d["walls"][side]=="closed"),
               bounds=bounds, boxes=boxes, whitewater=whitewater(d), transfer=d["simulation_method"])
    # Omit the factory settings to preserve the original uncapped CFL clock
    # and the identity of existing inputs. Blender hides the range when off.
    if not d["use_adaptive_timesteps"]:
        row["timesteps"] = dict(adaptive=False)
    elif (d["cfl_condition"], d["timesteps_min"], d["timesteps_max"]) != (2, 1, 4):
        row["timesteps"] = dict(cfl=d["cfl_condition"], min=d["timesteps_min"], max=d["timesteps_max"])
    obstacles = [e.owner for e in report["effectors"] if e["use_effector"] and e["effector_type"] == "COLLISION"]
    report["intent"] = row
    # A positive/negative pair is one smoothing cycle. The density
    # stencil already filters on both sides of the interface.
    report["mesher"] = dict(samples=max(3,d["mesh_scale"]), smoothing=min(12,round(
        d["mesh_particle_radius"]**2*(d["mesh_smoothen_pos"]+d["mesh_smoothen_neg"])/4)))
    write_report(report,path)

    solids, solid_ids = [], []
    def sample(frame, graph):
        import numpy as np
        from .liquid_surface import box_bounds
        from .manta_import import _liquid_box
        boxes, indices = [], []
        for index,ob in enumerate(obstacles):
            if receiver(ob):
                # Bullet's evaluated track is not the liquid receiver trajectory.
                continue
            item = ob.evaluated_get(graph)
            if len(item.data.vertices)!=8 or len(item.data.polygons)!=6:
                continue
            # Centered cuboids use the exported piece pose, including
            # passive animation. Keep sampled bounds only for offset
            # meshes which have no analytic box in the piece table.
            if _liquid_box(item.data) is not None:
                continue
            corners = np.array([tuple(item.matrix_world @ v.co) for v in item.data.vertices])-origin
            try:
                centre,half = box_bounds(corners)
            except ValueError:
                continue
            boxes.append((centre-half,centre+half))
            indices.append(index)
        solids.append(boxes)
        solid_ids.append(indices)
        if frame != first:
            current = inspect_domain(context, domain, liquid_fields=liquid_fields)
            for key in ("domain","flows","effectors","blockers"):
                if current[key]!=report[key] or (key in ("flows", "effectors") and
                                                 not same_members(current[key], report[key])):
                    raise ValueError(f"Animated {key} at frame {frame}. Use static settings and box sources.")
    kept = False
    try:
        from contextlib import ExitStack
        with ExitStack() as session, tempfile.TemporaryDirectory(dir=path.parent, ignore_cleanup_errors=True) as work:
            src = Path(work)/"input.vsim"
            from . import cache, take
            if scene.rigidbody_world and any(obj != domain and receiver(obj) for obj in obstacles):
                cache.check_settings(scene.rigidbody_world.point_cache, first, last, domain)
            receivers, animated = export_colliders(context, [domain,*obstacles], [row], first,last,src,
                             time_scale=d["time_scale"], domain=domain, tank=(domain,dict(d,bounds=bounds,origin=origin)),
                             sample=sample)
            if restored:
                restored()
            if receivers and d["cache_frame_offset"]:
                raise ValueError("Use zero cache offset for coupled rigid playback")
            from .physika_vsim import Reader
            total = last-first+1
            start = first+d["cache_frame_offset"]
            saved = session.enter_context(recovery.session(
                scene, domain, engine, src, start, origin, report.get("device_identity", ""), liquid_fields))
            warnings = list(report.get("warnings", ()))
            if saved.resume >= 0 and not recover:
                report["resume_tick"] = saved.resume
            surface = dict(row,origin=origin,solids=solids,solid_ids=solid_ids,**report["mesher"])
            surface["receiver_assets"] = Reader(src)
            try:
                yield from saved.solve(engine, start, total, warnings, job, recover)
            except (Error, InterruptedError) as exc:
                message = recovery.describe(exc, domain, start)
                if isinstance(exc, Error):
                    raise Error.from_engine(exc.report, message) from exc
                raise ValueError(message) from exc
            protect = recovery.protected(scene, domain, show=recover)
            if receivers:
                slots = cache.roots(scene)
                poses = take.motion(saved.reader, scene, slots, receivers, saved.done)
                poses[:, :, :3] += origin
            prepared = None
            if job and not (saved.error and protect):
                scratch = session.enter_context(tempfile.TemporaryFile(dir=saved.root))
                prepared = yield from prepare(saved, surface, job, scratch)
            if saved.error and (protect or not saved.kept):
                message = recovery.describe(saved.error, domain, start+saved.kept, saved)
                raise ValueError(recovery.preserved(message, saved.done) if protect else message)
            with install([surface], saved.reader, scene, start, start+saved.kept-1,
                         saved=saved, prepared=prepared) as frames:
                failure = saved.error
                end = start + saved.kept - 1
                if failure:
                    message = recovery.describe(failure, domain, end+1, saved)
                    if protect or not frames:
                        raise ValueError(recovery.preserved(message, saved.done) if protect else message)
                    for frame in frames:
                        frame["physika_incomplete"] = end+1
                    report.update(stopped_frame=end+1, completed_frames=saved.kept)
                    warnings.append(f"Incomplete bake. Kept frames {start}–{end}. {message}")
                if warnings:
                    report["warnings"] = warnings
                write_report(report,path)
                if receivers:
                    session.enter_context(cache.install(scene, receivers, poses[:saved.kept], animated, first,
                                                         ordered=slots, domain=domain, end=end if failure else None))
                elif scene.get(cache.COUPLED) == domain:
                    cache.release(scene)
                result = frames[0],path
            saved.complete = failure is None
        if not recover:
            kept = failure is not None
            if failure:
                if isinstance(failure, Error):
                    raise Error.from_engine(failure.report, warnings[-1])
                raise ValueError(warnings[-1])
            if saved.output and saved.resume < 0:
                liquid_quality.finished(started)
        return result
    except (OSError,RuntimeError,ValueError,MemoryError) as exc:
        if isinstance(exc, MemoryError):
            exc = ValueError(f"{domain.name}: Blender ran out of memory while building the water surface. "
                             "Close other applications and recover finished frames, or lower the mesh resolution.")
        message = str(exc)
        if isinstance(exc, OSError) and (amount := recovery.pending(scene, domain)):
            message += f" Kept {liquid_quality.kept_size(amount)} on disk. Bake again to continue."
        report["blockers"].append(dict(object=domain.name,property="bake",remedy=message))
        if isinstance(exc, Error):
            report["engine_error"] = exc.report
        try:
            write_report(report,path)
            message += f" See {path}"
        except OSError:
            pass  # The same full drive can prevent writing the report.
        error = Error.from_engine(exc.report, message) if isinstance(exc, Error) else ValueError(message)
        error.kept = kept
        raise error from exc
