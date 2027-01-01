"""Exercise regular bake, replacement, inlet and clear in a disposable scene."""
import bpy, sys, tempfile
import numpy as np
from pathlib import Path
if "--" in sys.argv:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
import physika as v
if "--" in sys.argv:
    v.ENGINE=Path(sys.argv[-1]).resolve()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    v.register()


import importlib
addon = v if "--" in sys.argv else v._addon
liquid = importlib.import_module(addon.__name__+".liquid")

# Factory settings disable the installed extension. Preserve its registration
# across both scenes while keeping source builds isolated from user settings.
def empty_scene():
    bpy.ops.wm.read_homefile(use_empty=True)
    return bpy.context.scene


def check_material_rows():
    """A sheared flat dam has no waves, even after the seed rows separate."""
    from concurrent.futures import ThreadPoolExecutor

    def fit(start, end):
        start, end = (np.asarray(p, "<f4").reshape(-1,3) for p in (start,end))
        n = len(start)
        class Take:
            manifest = {"clock":{"spans":[{"ticks":1, "dt":"1/24"}]}}

            def column(self, tick, table, key):
                if key == "P":
                    return (start,end)[tick]
                if key == "v":
                    return np.zeros(3*n,"<f4")
                if key == "liquid.id":
                    return np.arange(1,n+1,dtype="<u8")
                return np.full(n,float(key == "liquid.weight"),"<f4")

        row = dict(voxel=1., solids=[[],[]], smoothing=4, samples=3)
        with ThreadPoolExecutor(1) as pool:
            _,(bulk,_,_) = list(liquid._frames(pool,Take(),0,row,2))[-1]
        return bulk[:2]

    def unchanged(i,j,k,x,y,z):
        p = np.stack((x,y,z),-1)
        measured = fit(.5*np.stack((i,j,k),-1),p)
        for a,b in zip(measured,fit(p,p)):
            np.testing.assert_array_equal(a,b)

    # A receding bank can leave the original row in perfect alignment
    # across a dry gap. Neither bank may stretch into the empty cells.
    i,j,k = np.mgrid[:30,:16,:20]
    unchanged(i,j,k,.5*i+1.5*(i>=15),.5*j,.5*k)

    # Infinitesimal changes in relative x/y stretch cannot flip the
    # corrugation direction across a deep square pool.
    i,j,k = np.mgrid[:22,:22,:96]
    start = .5*np.stack((i,j,k),-1)
    def spread(t):
        dx,dy = 1.32+1.5*t,1.32+.5*t
        end = np.stack(((i-10.5)*dx+.104*(k-76)+24,
                        (j-10.5)*dy+.087*(k-76)+24,1+k*.125/(dx*dy)),-1)
        vertices,_ = fit(start,end)
        x,y,z = vertices.T
        return z[(abs(x-24)<8)&(abs(y-24)<8)&(z>6)].std()
    left,right = spread(-5.e-7),spread(5.e-7)
    assert abs(left-right)<.0001,(left,right)

    # Thin sheets can have many layers of compressed markers. Two-point
    # deposition without a bulk check changes both drops and the pouring lip.
    for layers in (1,2,4,7,10):
        i,j,k = np.mgrid[:16,:12,:layers]
        unchanged(i,j,k,1.38*i,.5*j,k*.25/1.38)
    i,j,k = np.mgrid[-5:6,-5:6,-5:6]
    for radius in (1,1.5,2):
        inside = i*i+j*j+k*k <= (2*radius)**2
        x,y,z = i[inside],j[inside],k[inside]
        unchanged(x,y,z,.9*x,.5*y,z*.25/.9)
    i,j,k = np.mgrid[-18:19,-18:19,:10]
    for thickness in (1,1.5):
        inside = abs(np.hypot(i,j)*.5-(9-thickness/2)) <= thickness/2
        x,y,z = i[inside],j[inside],k[inside]
        unchanged(x,y,z,x*.5,y*.5,z*1.12)

    i,j,k = np.mgrid[:38,:16,:44]
    start = np.stack((i,j,k),-1)*.5
    x = 1.6*i+.68*k
    def dam(amplitude,period,ordered):
        z = 10-k*.25/1.6+amplitude*np.sin(2*np.pi*x/period)
        end = np.stack((x,j*.5,z),-1)
        xyz,_ = fit(start if ordered else end,end)
        u,v,w = xyz.T
        interior = (u>19)&(u<53)&(v>2)&(v<5.5)&(w>9)
        return u[interior],w[interior]

    _,flat = dam(0.,4,True)
    assert flat.size>500 and flat.std()<.004, flat.std()
    for period in (4,8,16):
        amplitudes = []
        for ordered in (False,True):
            u,w = dam(.12,period,ordered)
            phase = 2*np.pi*u/period
            basis = np.column_stack((np.ones_like(u),np.sin(phase),np.cos(phase)))
            sine,cosine = np.linalg.lstsq(basis,w,rcond=None)[0][1:]
            amplitudes.append(np.hypot(sine,cosine))
        stock,measured = amplitudes
        assert stock>.075 and .9*stock<=measured<=1.1*stock, (period,amplitudes)

    # The minimum z crosses a raster sample. The support grid must stay
    # put even as the bounds of this shallow pool move by one sample.
    i,j,k = np.mgrid[:28,:16,:19]
    start = np.stack((i,j,k),-1)*.5
    def shifted(dz):
        end = np.stack((1.6*i+.68*k,.5*j,1.+dz+k*.25/1.6),-1)
        return fit(start,end)
    lower,upper = shifted(-1.e-6),shifted(1.e-6)
    np.testing.assert_array_equal(lower[1],upper[1])
    np.testing.assert_allclose(lower[0],upper[0],rtol=0,atol=1.e-4)

    # Splitting against a plate also centres the raster on a fractional
    # midpoint. Crossing an integer must not change the backing phase.
    surface = importlib.import_module(addon.__name__+".liquid_surface")
    seeds = start.reshape(-1,3).astype("<f4")
    ids = np.arange(1,len(seeds)+1,dtype="<u8")
    rows = surface.material_rows(seeds,ids,1.)
    def partition(dz):
        points = np.zeros((len(seeds),7),"<f4")
        points[:,0] = 3.2*seeds[:,0]+1.36*seeds[:,2]
        points[:,1] = seeds[:,1]
        points[:,2] = seeds[:,2]/3.2
        points[:,2] -= np.ptp(points[:,2])*.5-dz
        points[:,3] = 1
        chord = surface.material_chords(rows,ids,points,1.,np.zeros(len(ids),"i"))
        return surface._component(points,1.,4,3,None,[],np.empty((0,16)),True,np.arange(len(points)),chord,None)
    lower,upper = partition(-1.e-5),partition(1.e-5)
    np.testing.assert_array_equal(lower[1],upper[1])
    np.testing.assert_allclose(lower[0],upper[0],rtol=0,atol=1.e-4)

    # Do not join across a missing parcel or give its span to a new ID.
    seed = np.zeros((5,3),"<f4")
    seed[:,0] = np.arange(5)*.5
    keys = np.arange(1,6,dtype="<u8")
    links = surface.material_rows(seed,keys,1.)
    order = [3,1,4,0,2]
    live = seed[order]*3
    chord = surface.material_chords(links,keys[order],live,1.,np.zeros(5,"i"))
    # A complete end stencil also supplies both one-sided spans.
    np.testing.assert_array_equal(chord[:,0],np.full(5,1.5))
    keys = keys[order]
    keys[0] = 55
    assert surface.material_chords(links,keys,live,1.,np.zeros(5,"i")) is None


check_material_rows()


def check_thin_vessel(bowl):
    import math
    # A falling slug hits a 14 mm Solidify shell on a 33 mm pressure grid.
    # Leave both modifiers live, as in an ordinary glass or bowl model.
    scene = empty_scene()
    n = 16
    rings = [(.08, -.32), (.14, -.32), (.2, -.26), (.33, -.07)] if bowl else [
        (.10, -.32), (.17, -.32), (.2, -.29), (.2, .12)]
    vertices = [(r*math.cos(a*math.tau/n), r*math.sin(a*math.tau/n), z)
                for r, z in rings for a in range(n)]
    faces = [tuple(reversed(range(n)))]
    for i in range((len(rings)-1)*n):
        j = i+1 if (i+1)%n else i+1-n
        faces.append((i, j, j+n, i+n))
    mesh = bpy.data.meshes.new("Vessel")
    mesh.from_pydata(vertices, [], faces)
    cup = bpy.data.objects.new("Vessel", mesh)
    scene.collection.objects.link(cup)
    cup.modifiers.new("Subdivision", "SUBSURF").levels = 1
    cup.modifiers.new("Solidify", "SOLIDIFY").thickness = .014
    cup.modifiers.new("Obstacle", "FLUID").fluid_type = "EFFECTOR"
    bpy.ops.mesh.primitive_cube_add(size=.20, location=(0, 0, -.04))
    flow = bpy.context.object.modifiers.new("Drop", "FLUID")
    flow.fluid_type = "FLOW"
    f = flow.flow_settings
    f.flow_type = "LIQUID"
    f.flow_behavior = "GEOMETRY"
    f.use_initial_velocity = True
    f.velocity_coord = (0, 0, -3)
    bpy.ops.mesh.primitive_cube_add(size=.80)
    domain = bpy.context.object
    bpy.ops.physika.liquid_domain()
    bpy.ops.physika.liquid_quality(quality='Fast')
    d = next(m.domain_settings for m in domain.modifiers if m.type == 'FLUID')
    d.resolution_max = 24
    d.cache_frame_end = 3
    with tempfile.TemporaryDirectory() as folder:
        bpy.ops.wm.save_as_mainfile(filepath=str(Path(folder)/"vessel.blend"))
        assert bpy.ops.physika.bake_gas() == {'FINISHED'}
        for frame in range(1, 4):
            scene.frame_set(frame)
            water = next(o for o in scene.objects if o.type == 'MESH' and o.get("physika_liquid") and not o.hide_render)
            water = water.evaluated_get(bpy.context.evaluated_depsgraph_get())
            lowest = min((water.matrix_world @ v.co).z for v in water.data.vertices)
            assert lowest >= -.32001, (bowl, frame, lowest)


check_thin_vessel(False)
check_thin_vessel(True)


def check_default_water():
    empty_scene()
    old = bpy.data.materials.new("Previous water")
    old["physika_water_shader"] = "clear-surface"
    old.use_nodes = True
    prior = old.node_tree.nodes["Principled BSDF"].inputs["Base Color"]
    assert liquid._water_material()==old
    prior.default_value = (.25,.5,.75,1)
    assert liquid._water_material()==old
    assert tuple(prior.default_value)==(.25,.5,.75,1)
    assert len(bpy.data.materials)==1
    empty_scene()
    water = liquid._water_material()
    assert liquid._water_material()==water
    graph = water.node_tree.get_output_node("CYCLES")
    realtime = water.node_tree.get_output_node("EEVEE")
    assert graph.target=="CYCLES" and realtime.target=="EEVEE"
    assert not realtime.inputs["Volume"].is_linked
    assert water.surface_render_method=="BLENDED" and water.use_transparent_shadow
    assert not water.use_transparency_overlap
    lighting = realtime.inputs["Surface"].links[0].from_node
    assert lighting.inputs[0].links[0].from_socket.name=="Is Shadow Ray"
    assert lighting.inputs[2].links[0].from_node.type=="BSDF_TRANSPARENT"
    surface = lighting.inputs[1].links[0].from_node
    assert surface.inputs[0].links[0].from_node.type=="FRESNEL"
    transmission = surface.inputs[1].links[0].from_node
    facing = transmission.inputs[0].links[0].from_node
    assert facing.operation=="MULTIPLY_ADD" and facing.inputs[0].links[0].from_node.type=="LAYER_WEIGHT"
    assert 0<facing.inputs[2].default_value<1 and 0<facing.inputs[1].default_value<1-facing.inputs[2].default_value
    through = transmission.inputs[1].links[0].from_node
    bend = transmission.inputs[2].links[0].from_node
    assert through.type=="BSDF_TRANSPARENT" and bend.type=="BSDF_REFRACTION"
    assert np.isclose(bend.inputs["IOR"].default_value,1.333)
    color = through.inputs["Color"].default_value
    assert 0<color[0]<color[1]<color[2]<=1
    assert np.isclose(surface.inputs[2].links[0].from_node.inputs["Roughness"].default_value,.02)
    bsdf = graph.inputs["Surface"].links[0].from_node
    assert tuple(bsdf.inputs["Base Color"].default_value)==(1,1,1,1)
    assert bsdf.inputs["Transmission Weight"].default_value==1
    assert np.isclose(bsdf.inputs["IOR"].default_value,1.333)
    assert np.isclose(bsdf.inputs["Roughness"].default_value,.02)
    absorption = graph.inputs["Volume"].links[0].from_node
    assert absorption.type=="VOLUME_ABSORPTION"
    coeff = absorption.inputs["Density"].default_value*(1-np.array(absorption.inputs["Color"].default_value[:3]))
    np.testing.assert_allclose(coeff,[.3512,.055,.0083],atol=1.e-7)
    # Preserve edits when another frame is built in the same project.
    bsdf.inputs["Roughness"].default_value = .125
    assert liquid._water_material()==water and bsdf.inputs["Roughness"].default_value==.125


check_default_water()


def check_paused_floor():
    sc = empty_scene()
    sc.render.fps = 24
    bpy.ops.mesh.primitive_cube_add(location=(0,0,-1))
    floor = bpy.context.object
    bpy.ops.rigidbody.object_add()
    rb = floor.rigid_body
    rb.type, rb.collision_shape, rb.kinematic = "PASSIVE","BOX",True
    rb.use_margin, rb.collision_margin = True,0
    bpy.ops.mesh.primitive_cube_add(size=.2,location=(1.5,0,.8))
    bpy.ops.rigidbody.object_add()
    bpy.context.object.rigid_body.collision_shape = "BOX"
    world = sc.rigidbody_world
    world.point_cache.frame_end, world.substeps_per_frame = 4,2
    for frame,height in enumerate((0.,-.01,-.02,.01),1):
        floor.location.z = height-1
        floor.keyframe_insert(data_path="location",frame=frame)
        world.time_scale = 0 if frame in (2,3) else 1
        sc.keyframe_insert(data_path="rigidbody_world.time_scale",frame=frame)
    sc.frame_set(1)
    bpy.ops.mesh.primitive_cube_add(size=.5,location=(0,0,.25))
    with tempfile.TemporaryDirectory() as tmp:
        bpy.ops.wm.save_as_mainfile(filepath=str(Path(tmp)/"pause.blend"))
        v.liquid(bpy.context.object,voxel=.125)
        v.bake()
        for frame in (2,3,4):
            sc.frame_set(frame)
            obj, = [o for o in sc.objects if o.get("physika_liquid") and not o.hide_render]
            mesh = obj.data
            velocity = np.empty((len(mesh.vertices),3),"f")
            mesh.attributes["velocity"].data.foreach_get("vector",velocity.ravel())
            assert np.isfinite(velocity).all()
            # The floor is stationary in simulation time during the pause.
            # It has risen 1 cm since the last running tick when time resumes.
            z = np.array([p.co.z for p in mesh.vertices])
            wet = z < floor.matrix_world.translation.z+1
            assert wet.any()
            np.testing.assert_allclose(velocity[wet,2],.24 if frame==4 else 0.,atol=2.e-6)
        v.clear()


check_paused_floor()


# The 0.1 mm opt-in must not force a fine grid on small automatic inlets.
empty_scene()
bpy.ops.mesh.primitive_cube_add(size=.024)
nozzle = bpy.context.object
assert v.liquid(nozzle, inflow=1, vz=-2)["voxel"] == .01
assert v.liquid(nozzle, voxel=.0001)["voxel"] == .0001

sc=empty_scene()
bpy.ops.mesh.primitive_cube_add(location=(0,0,-1))
floor=bpy.context.object
bpy.ops.rigidbody.object_add()
floor.rigid_body.type="PASSIVE"
floor.rigid_body.collision_shape="BOX"
bpy.ops.mesh.primitive_cube_add(size=.2,location=(.7,0,1))
bpy.ops.rigidbody.object_add()
bpy.context.object.rigid_body.collision_shape="BOX"
bpy.ops.mesh.primitive_cube_add(size=.45,location=(0,0,.6))
source=bpy.context.object
sc.rigidbody_world.point_cache.frame_end=4
with tempfile.TemporaryDirectory() as tmp:
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(tmp)/"water.blend"))
    for inflow in (0,1):
        if inflow:
            artist = bpy.data.materials.new("Artist water")
            source.data.materials.append(artist)
        v.liquid(source,voxel=.08,vz=-2,inflow=inflow)
        # A script can resize the source immediately before export.
        width = .48 if not inflow else .45
        source.dimensions = (width,)*3
        result=v.bake()
        assert result["modules"]["liquid"]["records"]==1,result
        for tick in range(1,5):
            sc.frame_set(tick)
            visible=[o for o in sc.objects if o.get("physika_liquid") and not o.hide_render]
            assert len(visible)==int(tick>1 or not inflow),(tick,len(visible))
            for obj in visible:
                if inflow:
                    assert obj.active_material==artist
                else:
                    assert obj.active_material.get("physika_water_shader")=="clear-surface"
                assert obj.data.attributes["liquid.foam"].domain=="POINT"
                import bmesh
                mesh = bmesh.new()
                mesh.from_mesh(obj.data)
                expected = width**2*(2*(tick-1)/24 if inflow else width)
                actual = mesh.calc_volume(signed=True)
                mesh.free()
                assert abs(actual-expected)<.02*expected,(tick,actual,expected)
        sc.frame_set(1)
        assert source.hide_render and source.hide_viewport
        # A later installation error must restore the old generation and
        # release every new frame, including its visibility action.
        class OneFrame:
            manifest = {"gravity": [0., 0., -9.81]}

            def collider_instances(self, tick):
                return []

            def column(self, tick, table, key):
                if key == "liquid.id":
                    return np.array([1], "<u8")
                if key == "liquid.phase":
                    return np.zeros(1, "<u4")
                if key in ("P", "v"):
                    return np.zeros(3, "<f4")
                return np.array([float(key == "liquid.weight")], "<f4")

        class Legacy(OneFrame):
            manifest = {"schemas":{"liquid.0":[{"name":"liquid.area"}]}}
            def column(self,tick,table,key):
                if key=="liquid.gas_volume":
                    raise KeyError(key)
                if key=="liquid.area":
                    return np.array([self.area],"<f4")
                return super().column(tick,table,key)

        from concurrent.futures import ThreadPoolExecutor
        old = Legacy()
        with ThreadPoolExecutor(1) as pool:
            old.area = 0.
            legacy_row = dict(voxel=.05,solids=[[]])
            next(liquid._frames(pool,old,0,legacy_row,1))
            old.area = .001
            try:
                next(liquid._frames(pool,old,0,legacy_row,1))
            except ValueError as exc:
                assert "bake again" in str(exc)
            else:
                raise AssertionError("Missing volume silently accepted")

        class MistFrame(OneFrame):
            def column(self, tick, table, key):
                if key == "liquid.phase":
                    return np.ones(1, "<u4")
                if key == "liquid.weight":
                    return np.array([1.e-6], "<f4")
                if key == "liquid.age":
                    return np.array([.01], "<f4")
                return super().column(tick, table, key)

        def playback_ids():
            return [set(blocks.keys()) for blocks in (bpy.data.objects, bpy.data.meshes, bpy.data.actions,
                                                       bpy.data.volumes, bpy.data.texts)]

        install = (v if "--" in sys.argv else v._addon).install_liquid
        for reader in (OneFrame(), MistFrame()):
            before = playback_ids()
            folders = set(Path(tmp).glob("physika_water_*"))
            try:
                with install(v.intent(), reader, sc, 1, 1):
                    raise RuntimeError("abort liquid install")
            except RuntimeError as error:
                assert str(error) == "abort liquid install", error
            assert playback_ids() == before
            assert set(Path(tmp).glob("physika_water_*")) == folders
        assert source.hide_render and source.hide_viewport
        target = Path(tmp)/"out"/"copy.blend"
        target.parent.mkdir(exist_ok=True)
        try:
            with install(v.intent(), MistFrame(), sc, 1, 1, destination=target) as playback:
                published = Path(bpy.path.abspath(playback[1].data.filepath)).resolve()
                assert published.parent.parent == target.parent.resolve()
                playback.commit()
                raise RuntimeError("interrupt after publish")
        except RuntimeError as error:
            assert str(error) == "interrupt after publish", error
        assert playback_ids() == before and published.is_file()
        assert (published.parent/"1.npz").is_file()
        with install(v.intent(), MistFrame(), sc, 1, 1) as created:
            frame, cloud = created
            assert cloud["physika_mist"] == frame["physika_liquid"]
        path = cloud.data.filepath
        cloud.data.filepath = "//lost.vdb"
        sc.frame_set(1)
        assert "lost.vdb" in addon.liquid_playback.warning(sc)
        cloud.data.filepath = path
        sc.frame_set(1)
        assert not addon.liquid_playback.warning(sc)
        v.clear(of=cloud)
        assert not any(o.get("physika_liquid") or o.get("physika_mist") for o in sc.objects)
        v.clear()
        assert not source.hide_render and not source.hide_viewport
        assert not any(o.get("physika_liquid") or o.get("physika_mist") for o in sc.objects)
surface = liquid.surface
# A layer of overlapping bubbles can have optical depth greater than one.
depth = liquid._coverage(np.array([[0,0,0,-.02]]),np.zeros((1,3)),.1)
assert np.isclose(depth[0],2),depth
# Two small clouds in opposite corners must not allocate a dense
# raster across the empty interior of a large domain.
clouds = np.array([[-8,-8,-8,-.005],[8,8,8,-.0025]])
depth = liquid._coverage(clouds,np.array([[-8,-8,-8],[0,0,0],[8,8,8]]),.05)
np.testing.assert_allclose(depth,[2,0,1])
# A hat straddling the tile boundary at zero deposits half its
# area on each node. Check interpolation from the empty side too.
depth = liquid._coverage(np.array([[-.05,0,0,-.02]]),
                         np.array([[-.1,0,0],[-.05,0,0],[.05,0,0],[.1,0,0]]),.1)
np.testing.assert_allclose(depth,[1,1,.5,0])
# Whitewater is persistent particle state. A velocity discontinuity
# alone must not shade the mesh or add water to it.
markers = np.array([[0,0,0,1,2+sign,0,0,0] for sign in (-1,1)],dtype="f")
for air in ([],[[0,0,.025,-.002,1,0,0,.2],[0,0,-.01,-.001,0,0,.24,-.1]]):
    mesh = surface(np.vstack((markers,air)) if air else markers,.1)
    assert not mesh.validate()
    foam = np.empty(len(mesh.vertices),"f")
    mesh.attributes["liquid.foam"].data.foreach_get("value",foam)
    assert (foam.max()>0)==bool(air)
    velocity = np.empty((len(mesh.vertices),3),'f')
    mesh.attributes["velocity"].data.foreach_get("vector",velocity.ravel())
    assert np.allclose(velocity[:len(velocity)-len(air)],[2,0,0])
    if air:
        np.testing.assert_allclose(velocity[-2:],np.asarray(air)[:,4:7])
        assert [v.value for v in mesh.attributes["liquid.phase"].data][-2:]==[2,3]
    bm = bmesh.new()
    bm.from_mesh(mesh)
    assert abs(bm.calc_volume(signed=True)/(.05**3*2)-1)<.003
    bm.free()

with tempfile.TemporaryDirectory() as tmp:
    sample = np.vstack((markers,air,[[.1,0,.1,.015625,1,2,3,.5]]))
    ids = np.arange(5,dtype="u8")+0x1234ffffffff
    frame = bpy.data.objects.new("Export",surface(sample,.1,ids))
    path = Path(tmp)/"frame.npz"
    addon.export_liquid(frame,path)
    with np.load(path) as data:
        assert np.allclose(data["vertex_velocity"],[2,0,0])
        air_rows = data["phase"]!=1
        assert np.array_equal(data["id"][air_rows],ids[2:4])
        assert np.array_equal(data["phase"][air_rows],[2,3])
        # Retain the full carrier volume and the drawn positions.
        n = int(np.ceil(.015625*.05**3/(4*np.pi/3*(.072/9810)**1.5)))
        assert (~air_rows).sum()==n and (data["count"][~air_rows]==1).all()
        assert np.allclose(data["P"][air_rows],sample[2:4,:3])
        assert np.allclose(data["v"][air_rows],sample[2:4,4:7])
        assert data["triangles"].max()<len(data["vertices"])
        # This small film fits the interface. Both it and the submerged
        # packet must retain the original cross section on export.
        areas = data["radius"][air_rows]**2*np.pi
        np.testing.assert_allclose(areas,[.002,.001],rtol=1.e-6)
        assert np.isclose(np.sum(data["radius"][~air_rows]**3)*4*np.pi/3,.015625*.05**3,atol=0,rtol=1.e-6)

    bulk = bpy.data.objects.new("Bulk",surface(markers,.1))
    path = Path(tmp)/"bulk.npz"
    addon.export_liquid(bulk,path)
    with np.load(path) as data:
        assert data["count"].shape==(0,)
        assert np.allclose(data["vertex_velocity"],[2,0,0])
    frame.data.attributes.remove(frame.data.attributes["liquid.count"])
    path = Path(tmp)/"legacy.npz"
    addon.export_liquid(frame,path)
    with np.load(path) as data:
        assert "count" not in data and len(data["radius"])==3

# Bubble volume uses the same wet stencil at the edge as in the
# interior. Excess overlapping gas vents without consuming water.
surface_module = importlib.import_module(addon.__name__+".liquid_surface")
# Parallel advected streaks bracket a gap. It should stay dark
# across the middle. Air a half-cell below still scatters on the surface.
pitch = .01/3
coords = np.array([[i,j,0] for i in range(-9,10) for j in range(-3,4)])*pitch
quads = np.array([[j,j+7,j+8,j+1] for j in range(len(coords)-7) if j%7!=6])
faces = quads[:,[0,1,2,0,2,3]].reshape(-1,3)
ribs = np.array([[i,j,-1.5,-1.] for i in (-3,3) for j in range(-6,7)])*[pitch,pitch,pitch,pitch**2]
lines = surface_module.film_depth(ribs,coords,faces,.01)
middle = len(coords)//2
assert lines[middle]==0 and min(lines[middle-21],lines[middle+21])>0
np.testing.assert_allclose(surface_module.film_depth(ribs,coords,faces[:,::-1],.01),lines,atol=1.e-6)
# Translation of an entire configuration by integral lattice steps.
shift = np.array([.01,-.02,.03])
ribs[:,:3] += shift
np.testing.assert_allclose(surface_module.film_depth(ribs,coords+shift,faces,.01),lines,atol=1.e-6)

# A uniform area density must retain optical depth at finer pitch.
cloud = (np.indices((9,9,13)).reshape(3,-1).T-[4,4,6])*pitch
air = np.column_stack((cloud,np.full(len(cloud),-pitch**2)))
np.testing.assert_allclose(surface_module.film_depth(air,coords,faces,.01)[middle],3.,rtol=1.e-6)
# A submerged bubble only scatters onto a surface it can reach.
# The wall is thinner than one optical sample. Rotating it away or
# moving the bubble to the visible side restores the original signal.
disk = np.array([[0.,0.,-.005,-pitch**2]])
def signal(walls):
    return surface_module.film_depth(disk,coords,faces,.01,walls)[middle]
assert signal(())>0
sliver = np.array([[0,0,-.002],[.01,.02,.0001],*np.eye(3)])
assert signal([sliver])==0
angle = .15
sliver[2:] = [[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]]
assert signal([sliver])==0
sliver[0,0] = .02
assert signal([sliver])==signal(())
sliver[0,0] = 0
disk[0,2] = .005
assert signal([sliver])==signal(())>0
packed_air = surface_module.packed_air
gas = np.array([[0,0,0,-.003,0,0,0,.1]]*12+[[1,0,0,-.001,0,0,0,.1]])
area = -gas[:,3]
sample = np.sqrt(area/(np.pi*np.ceil(area/(np.pi*.0025**2))))
gas = np.column_stack((gas,(4/3)*area*sample))
wet = np.array([[0,0,0,12,0,0,0,0]],float)
triangle = np.array([[-.05,-.05,0],[.05,-.05,0],[0,.1,0]])
indices = np.array([[0,1,2]])
packed, films, layer = packed_air(gas,wet,.05,triangle,indices)
np.testing.assert_array_equal(layer,packed[:,:4])
np.testing.assert_allclose(-layer[:,3]*gas[:,8]/(-gas[:,3]),packed[:,8])
np.testing.assert_allclose(-packed[:,3].sum(),.0075*np.pi/np.sqrt(12),rtol=1.e-6)
# Water-solid contact contributes no free area. Coplanar water
# outside the obstacle footprint is still exposed.
floor = ([-1,-1,0],[1,1,1])
slab = ([-1,-1,-1],[1,1,0])
beside = ([1,1,-1],[2,2,0])
assert not packed_air(gas,wet,.05,triangle,indices,bounds=floor)[1].any()
assert not packed_air(gas,wet,.05,triangle,indices,solids=[slab])[1].any()
np.testing.assert_array_equal(packed_air(gas,wet,.05,triangle,indices,solids=[beside])[0],packed)
offset = ([-1,-1,1.e-10],[1,1,1])
shifted = triangle+[0,0,np.nextafter(np.float32(1.e-10),np.float32(1))]
assert not packed_air(gas,wet,.05,shifted,indices,bounds=offset)[1].any()
corner = ([0,-1,-1],[1,1,0])
bridge = np.array([[0,-.02,-.01],[0,.02,-.01],[.02,0,0]])
assert not packed_air(gas,wet,.05,bridge,indices,solids=[corner])[1].any()
# A smaller patch spends proportionally less area. Submerged air
# does not compete with exposed films for a place on the interface.
mixed = gas[:2].copy()
mixed[1,7] *= -1
limited, _, _ = packed_air(mixed,wet,.05,triangle/2,indices)
expected = (.0075/4)*np.pi/np.sqrt(12)
np.testing.assert_allclose(-limited[:,3],[expected,.003],rtol=1.e-6)
assert packed[-1,3]==0 and (gas[:,3]<0).all()
assert np.all((gas[:-1,3]<packed[:-1,3])&(packed[:-1,3]<0))
single, _, _ = packed_air(gas[:1],wet,.05,triangle,indices)
np.testing.assert_allclose(-single[0,3],.003,rtol=1.e-6)

# A lone 1 mm-radius bubble already on an open interface fits at
# every resolution. Its area and volume used to fall by 1 - 2r/h.
def check_single_bubble():
    r = .001
    area = np.pi*r*r
    packet = np.array([[0.,0.,0.,-area,0.,0.,0.,.1,4*r*area/3]])
    grid = np.mgrid[-9:10,-9:10].reshape(2,-1).T
    a = np.arange(len(grid)).reshape(19,19)[:-1,:-1].ravel()
    faces = np.vstack([np.column_stack((a,a+19,a+1)),np.column_stack((a+1,a+19,a+20))])
    for h in (.08,.04,.028,.02,.01):
        xyz = np.column_stack((grid*h/3,np.zeros(len(grid))))
        packed,_,_ = packed_air(packet,wet,h,xyz,faces)
        np.testing.assert_allclose(packed,packet,rtol=1.e-6)
        off,_,_ = packed_air(packet,wet,h,xyz+[0,0,2*h],faces)
        assert off[0,3]==off[0,8]==0
        # The packet and triangle hats share a node at h. Their
        # centres are 1.25 h apart, beyond the projection radius.
        raised = packet.copy()
        raised[0,2] = h/4
        for plane,tri in ((xyz+[0,0,1.5*h],faces),(xyz,faces[:,::-1])):
            unreachable,_,_ = packed_air(raised,wet,h,plane,tri)
            np.testing.assert_array_equal(unreachable[0,[3,8]],0.)

check_single_bubble()

# Venting one percent of a packet just above the two-film threshold
# must not combine the survivors into one larger sphere.
area = 1.01*np.pi*.0025**2
gas[0,3] = -area
gas[0,8] = (4/3)*area*np.sqrt(area/(2*np.pi))
gas[0,7] = -.1
wet[0,3] = .99*(4/3)*area*np.sqrt(area/(2*np.pi))/(.64*.025**3)
limited, films, _ = packed_air(gas[:1],wet,.05,triangle,indices)
assert films[0]==2 and np.isclose(-limited[0,3]/area,.99)
np.testing.assert_allclose(limited[0,8],.99*gas[0,8],rtol=1.e-6)
# The same cross section with a smaller breakup radius fits without
# venting. The old area-only estimate incorrectly vented both packets.
gas[0,8] *= .5
limited, films, _ = packed_air(gas[:1],wet,.05,triangle,indices)
np.testing.assert_array_equal(limited,gas[:1])

# A separating pair leaves an elongated patch without gaining air.
# Translation and rigid rotation must leave the footprint alone.
patch = np.array([[x,0,0,-1.e-5,10+100*x,0,0,.1] for x in (-.001,.001)])
stretched = surface_module.stretch_air(patch[:,:4],patch,.01)
np.testing.assert_array_equal(surface_module.film_shift(patch[:,:4],patch,.01),
    surface_module.film_shift(np.asfortranarray(patch[:,:4]),np.asfortranarray(patch),.01))
assert np.ptp(stretched[:,0])>np.ptp(patch[:,0])
np.testing.assert_allclose(stretched[:,3].sum(),patch[:,3].sum())
np.testing.assert_allclose(stretched[:,:3].T @ stretched[:,3],0,atol=1.e-12)
# The leading sample would cross a foil before the visibility query.
foil = np.array([[.0014,0,0],[.00001,.02,.02],*np.eye(3)])
assert stretched[:,0].max()>.00141
limited = surface_module.stretch_air(patch[:,:4],patch,.01,[foil])
assert .001<limited[:,0].max()<.00139
np.testing.assert_allclose(limited[:,:3].T @ limited[:,3],0,atol=1.e-12)
foil[0,1] = .03
np.testing.assert_allclose(surface_module.stretch_air(patch[:,:4],patch,.01,[foil]),stretched)
patch[:,5] = patch[:,4]
patch[:,4] = 10
rigid = surface_module.stretch_air(patch[:,:4],patch,.01)
np.testing.assert_allclose(np.ptp(rigid[:,0]),np.ptp(patch[:,0]),atol=1.e-7)

# Follow a gate rotating about the origin and the side of a shaft.
# The optical link, the drawn footprint and its area budget must
# stay on the wet side. A link in the shaft's bounding corner is free.
def receiver_probe(angle, shaft):
    c, s = np.cos(angle), np.sin(angle)
    axes = np.array([[c,s,0],[-s,c,0],[0,0,1.]])
    center = .002*axes[0]
    shape = np.vstack((center,[.001,.001 if shaft else .010,.010],axes))
    boxes = [] if shaft else [shape]
    cuts = surface_module.body_cuts(boxes,[shape] if shaft else [])
    slabs = surface_module.aligned_cuts(boxes)
    patch = np.array([[x,0.,0.,-1.e-5,100*x,0.,0.,.1] for x in (-.001,0.)])
    for j in (0,4):
        patch[:,j:j+3] = patch[:,j:j+3] @ axes
    face = np.array([[.004,0,-.0005],[.004,0,.0005],[.004,.0005,0.]]) @ axes
    index = np.array([[0,1,2]])
    wet = np.array([[0.,0,0,1.]])
    extended = surface_module.stretch_air(patch[:,:4],patch,.01,boxes,cuts)
    link = surface_module.film_depth(patch[:,:4],face,index,.01,boxes,cuts)
    def cost(x):
        # Upward patch with its quadrature point still at (x,0,0).
        at = np.array([[x-.0001,-.0001,0],[x+.0001,-.0001,0],[x,.0002,0]])
        return -surface_module.packed_air(patch,wet,.01,at @ axes,index,None,slabs,cuts)[0][:,3].sum()
    reach = (extended[:,:3] @ axes[0]).max()
    assert 0 < reach < .001 and not link.any()
    assert cost(.001)==cost(.004)==0 and cost(.0005)>0
    # A separated donor cannot supply water volume or extension
    # through the receiver either, even when both hats overlap.
    far = wet.copy()
    far[0,:3] = .004*axes[0]
    dry = surface_module.packed_air(patch,far,.01,face,index,None,slabs,cuts)
    assert not dry[2][:,3].any()
    pair = patch.copy()
    pair[0,:3] = .004*axes[0]
    pair[0,4:7] = axes[0]
    still = surface_module.stretch_air(pair[:,:4],pair,.01,boxes,cuts)
    np.testing.assert_allclose(np.ptp(still[:,:3] @ axes[0]),.004,atol=1.e-8)
    if shaft:
        # A chord outside the circle but inside both local slabs.
        start = np.array([[.0027,.0009,0.,-1.e-5]])
        start[:,:3] = start[:,:3] @ axes
        near = np.array([[.0029,.0007,0],[.0029,.0007,.0005],[.003,.0008,0.]]) @ axes
        assert surface_module.film_depth(start,near,index,.01,boxes,cuts).min()>0
        # Axial crossing through both flat caps.
        cap = shape.copy()
        cap[1,2] = .0005
        axial = surface_module.body_cuts([], [cap])
        start[0,:3] = center - .001*axes[2]
        top = center + np.array([[0.,0,.001],[0,.0001,.001],[.0001,0,.001]])
        assert not surface_module.film_depth(start,top,index,.01,[],axial).any()

for shaft in (False,True):
    for angle in (0.,.37,1.1):
        receiver_probe(angle,shaft)

spray_cloud, particle_radii = surface_module.spray_cloud, surface_module.particle_radii
# One 1 cm-grid detached marker carries two sub-capillary daughters.
# Its flight retains both when air speed drops. A true landing ends it.
fragment = np.array([[0,0,0,1,3,0,0,-.02]],float)
key = np.array([17],dtype='u8')
flight = spray_cloud(fragment,.01,key)
assert flight.counts[0] == 2
tip = fragment.copy()
tip[0,7] *= -1
assert spray_cloud(tip,.01,key).counts[0] == flight.counts[0]
assert spray_cloud(fragment,.01,key,specific_weight=0).counts[0] == 1
fragment[0,4], fragment[0,7] = 0, -.06
assert spray_cloud(fragment,.01,key,flight,.04).counts[0] == 2
fragment[0,7] = 0
assert not len(spray_cloud(fragment,.01,key,flight,.04).counts)
# Sample the same wet sheet and flight at 24 and 12 fps. Even a fast
# departure must not spend one frame of free flight as breakup work.
def weightless(*args):
    return spray_cloud(*args, specific_weight=0.)

ids = np.array([17, 2**48+17], "u8")
wet = np.array([[0,0,0,1,0,0,0,0],[.001,0,0,1,0,0,0,0]],float)
def release(stride):
    last = weightless(wet,.01,ids)
    for i in range(stride,3,stride):
        frame = wet.copy()
        frame[0,[0,4,7]] = [.06*i, .1 if i==1 else 2., i/24]
        last = weightless(frame[::-1],.01,ids[::-1],last,stride/24)
    return last.counts
np.testing.assert_array_equal(release(1),release(2))
np.testing.assert_array_equal(release(2),[1])

# Crossing the aerodynamic threshold after a long, slow flight cannot
# cause an instant split or apply daughter dispersion retroactively.
wind = np.array([[0,0,0,1,3,0,0,.2]],float)
slow = weightless(wind,.05,ids[:1])
wind[0,4] = 10
wind[0,7] += .1
fast = weightless(wind,.05,ids[:1],slow,.1)
assert fast.counts[0]==1 and fast.exposure[0]==0
wind[0,7] += .1
daughters = weightless(wind,.05,ids[:1],fast,.1)
assert daughters.counts[0]>1 and daughters.travel[0]<=fast.travel[0]+.1*fast.recoil[0]
wind[0,4] = 3
wind[0,7] += .1
np.testing.assert_array_equal(weightless(wind,.05,ids[:1],daughters,.1).counts,daughters.counts)
mist = np.zeros((3,8))
mist[:,3] = .002
mist[:,7] = [.1,.1,1.]
mist[1,4] = 9
flight = spray_cloud(mist,.05)
travel = flight.travel
assert 0 < travel[1] < travel[0] < travel[2] and travel[2] > .05
# Zero carrier speed gives the Stokes limit. No arrest at one cell.
r = particle_radii(mist[:,3],.05)[2]/np.cbrt(flight.counts[2])
tau = 2*1000*r**2/(9*1.81e-5)
np.testing.assert_allclose(travel[2],tau*np.sqrt(.072/1000/r)*(-np.expm1(-1/tau)))

# Subdividing a constant carrier flight gives identical dispersion,
# including the limit with no carrier motion.
mist = mist[:2].copy()
mist[:,7] = .04
first = spray_cloud(mist,.05,ids[:2])
mist[:,7] = .08
second = spray_cloud(mist,.05,ids[:2],first,.04)
whole = spray_cloud(mist,.05,ids[:2])
np.testing.assert_allclose(second.travel,whole.travel)
np.testing.assert_allclose(second.recoil,whole.recoil)

# Gamma draws use every ID bit and only their own parcel volume.
seeds = np.array([0,2**32,2**64-1,17],"u8")
r = np.array([.003,.003,.002,.004])
n = np.array([512,512,1,64])
sizes = surface_module.drop_radii(seeds,r,n)
assert sizes[1024] == r[2] and .43 < sizes[:512].std()/sizes[:512].mean() < .57
assert not np.array_equal(sizes[:512],sizes[512:1024])
np.testing.assert_allclose(np.add.reduceat(sizes**3,n.cumsum()-n),r**3,rtol=3.e-15)
reordered = surface_module.drop_radii(seeds[::-1],r[::-1],n[::-1])
np.testing.assert_array_equal(np.concatenate(np.split(reordered,n[::-1].cumsum()[:-1])[::-1]),sizes)

# Evaluate the actual point graph. A 10 mm equivalent parcel represents
# 64 spray drops or 16 bubbles. A resolved point stays at its own centre.
parcel = bpy.data.meshes.new("Whitewater test")
markers = np.zeros((3,8),"f")
markers[:,0] = [1,2,3]
liquid.add_particles(parcel,np.column_stack((markers,[0.,1.e-6,0.])),np.array([.01,.01,.002]),np.array([1,2,3]),
                     keys=np.arange(3,dtype="u8"), counts=np.array([64,16,1]),
                     expansion=np.array([[.35,.35,.35],[0,0,0],[0,0,0]]))
limits = liquid._cloud_limits(markers[:,:3],([.99,-1,-1],[4,1,1]),[([2.004,-1,-1],[2.2,1,1])])
width = liquid._cloud_spread(markers[:,:3],np.array([.032,.01,.01]),limits,
                             sizes=np.array([.004,.0025,.0025]))
np.testing.assert_allclose(width[:,0],[.006,.0015,.0175],atol=1e-6)
np.testing.assert_allclose(width[:,1],1.75*np.array([.032,.01,.01]))
# The width contracts beside a static wall even if the carrier
# continues moving. Check both signs and a completely collapsed axis.
derivative = liquid._cloud_velocity(np.zeros((1,3)),np.array([[1.,2.,3.]]),
                                    np.array([[.01,.01,0.]]),np.array([.03]),
                                    np.array([.11]),(np.array([-.02,-1,-.01]),np.array([1,.02,1])))
np.testing.assert_equal(derivative,[[1,-2,0]])
# Both faces of a translating wall have constant clearance in
# the carrier frame. Reverse the wall order between samples.
planes=np.array([[[-.05,-1,-1],[0,1,1]],[[.10,-1,-1],[.15,1,1]]])
droplets=np.array([[.0035,0,0,1.,1.,0,0,.02],[.0965,0,0,1.,1.,0,0,.02]])
stale=planes-[.01,0,0]
rates=surface_module._slab_motion([7,3],planes,{3:stale[1],7:stale[0]},.01)
_,pack,_=liquid._prepare(droplets,.01,None,4,3,None,planes,motion=rates)
np.testing.assert_allclose(pack[-1][:,0],0.,atol=1.e-6)
# Each offset is in a unit ball. Even a corner of the mist stencil
# must stay on the wet side of the nearest supporting plane.
from types import SimpleNamespace
diag = np.sqrt(.5)
tilt = np.array([[diag,diag,0.],[-diag,diag,0.],[0.,0.,1.]])
packet = SimpleNamespace(counts=np.array([64.]),travel=np.array([.01]),recoil=np.array([.13]))
for flag,axis,half in [(0,0,[.0005,.1,.1]),(1,2,[.1,.1,.0005]),(1,0,[.01,.01,.1])]:
    frame = np.array([np.r_[np.zeros(3),half,tilt.ravel(),flag]])
    normal = tilt[axis]
    for sign in (-1.,1.):
        n = sign*normal
        x = (half[axis]+.004)*n
        sample = np.array([[*x,1.,*n,.02]])
        def near(**kwargs):
            return liquid._prepare(sample,.01,None,4,3,None,[],drops=packet,bodies=frame,**kwargs)[1]
        cloud = near()
        width = cloud[3][0]
        assert np.linalg.norm(n*width)+cloud[1][0]/4 <= .00400001, (flag,axis,width)
        np.testing.assert_allclose(cloud[7][0,abs(n)>0],1.,atol=1.e-6)
        mist_lo,mist_hi = liquid._cloud_limits(sample[:,:3],None,[],bodies=frame,stencil=True)
        reach = np.where(n==0.,0.,np.minimum(x-mist_lo,mist_hi-x)[0])
        np.testing.assert_allclose(abs(n) @ reach,.004,atol=1.e-8)
        # Move the receiver with the incident cloud.
        old = frame.copy()
        old[0,:3] -= n*.01
        moving = near(body_motion=(old,.01))
        np.testing.assert_allclose(moving[7][0,abs(n)>0],0.,atol=1.e-6)
# Keep one analytic pose history as a screen tips out of alignment.
class PlatePose(tuple):
    key=70
class PlateTrack:
    def collider_instances(self,k):
        return [PlatePose(([.01*k,0,0],[0,0,np.sin(.1*k),np.cos(.1*k)],
                           [1,1,1],[.001,.1,.1],None))]
for k in (0,1):
    record=[]
    _,slabs,tilts=surface_module.frame_cuts(PlateTrack(),k,{},[],record)
    assert len(slabs)==1-k and len(tilts)==k and len(record)==1
    assert record[0][0]==70 and record[0][1][0]==k*.01
# Axial spin does not move the cylindrical wall.
old = np.array([np.r_[np.zeros(3),[.01,.01,.1],np.eye(3).ravel(),1.]])
rotor = old.copy()
rotor[0,6:15] = [0.,1.,0.,-1.,0.,0.,0.,0.,1.]
sample = np.array([[.014,0.,0.,1.,0.,0.,0.,.02]])
cloud = liquid._prepare(sample,.01,None,4,3,None,[],drops=packet,bodies=rotor,
                        body_motion=(old,.01))[1]
np.testing.assert_allclose(cloud[-1][0,0],0.,atol=1.e-6)
# A 5 mm cloud plus 1 mm daughters fits 7 mm from an inclined face.
plane_axes = np.array([[1,1,1],[-1,1,0],[-1,-1,2]]) / np.sqrt([[3],[2],[6]])
incline = np.array([np.r_[np.zeros(3),[.0005,.1,.1],plane_axes.ravel(),0.]])
center = .0075*plane_axes[:1]
margin = liquid._cloud_limits(center,None,[],bodies=incline)
extent = liquid._cloud_spread(center,np.array([.005/1.75]),margin,sizes=np.array([.001]))
np.testing.assert_allclose(extent,.005,atol=1.e-9)
# Spin about a shaft and tangential travel leave the normal speed zero.
shaft = np.array([np.r_[np.zeros(3),[.008,.008,.1],np.eye(3).ravel(),1.]])
turned = shaft.copy()
turned[0,6:15] = [0.,1.,0.,-1.,0.,0.,0.,0.,1.]
slide = np.array([[.012,0.,0.,1.,0.,1.6,0.,.02]])
sliding = liquid._prepare(slide,.01,None,4,3,None,[],drops=packet,bodies=turned,
                          body_motion=(shaft,.01))[1]
np.testing.assert_allclose(sliding[-1][0,0],0.,atol=1.e-7)
# The shaft travels with the spray. Their relative position is fixed.
translation = turned.copy()
translation[0,1] -= .016
together = liquid._prepare(slide,.01,None,4,3,None,[],drops=packet,bodies=turned,
                           body_motion=(translation,.01))[1]
np.testing.assert_allclose(together[-1][0,0],0.,atol=1.e-7)
# A signed permutation can arrive with quaternion roundoff. Tangential
# axes must remain free at a cardinal pose.
class RightAngle:
    def collider_instances(self,k):
        return [PlatePose(([0.,0.,0.],[0.,0.,np.sqrt(.5),np.sqrt(.5)],[1,1,1],[.001,.1,.1],None))]
record=[]
surface_module.frame_cuts(RightAngle(),0,{},[],record)
point=np.array([[0.,.005,0.]])
lo,hi=liquid._cloud_limits(point,None,[],bodies=[record[0][1]])
assert np.isinf(lo[0,0]) and np.isinf(hi[0,0])
# A cap switch must not drive radial motion during axial translation.
shaft_pose=np.array([np.r_[np.zeros(3),[.01,.01,.1],np.eye(3).ravel(),1.]])
prior=shaft_pose.copy()
prior[0,2]=-.01
p=np.array([[.014,0.,.099,1.,0.,0.,0.,.02]])
cloud=liquid._prepare(p,.01,None,4,3,None,[],drops=packet,bodies=shaft_pose,
                      body_motion=(prior,.01))[1]
np.testing.assert_allclose(cloud[-1][0,0],0.,atol=1.e-6)
# Adjacent float32 positions can contain a divider, even if their
# midpoint cannot be expressed in float32.
eps=2.**-23
nearby=np.array([[1.,0.,0.],[1.+eps,0.,0.]],dtype='f')
short=surface_module.body_cuts([np.vstack(([1.+eps,-eps/4,0],[eps/16,.1,.1],tilt))],[])
assert len(list(surface_module._sheet_regions(nearby,short,.01)))==2
# Each half of a bent face is already on its own cylinder tangent.
corner_face=np.array([[1.,1.,-.1],[1.,-10.,0.],[1.,1.,.1],[-10.,1.,0.]])
original=corner_face.copy()
tank=np.array([[-20.]*3,[20.]*3])
fixture=np.array([[0.,0.,0.,1.,1.,1.,*np.eye(3).ravel(),1.]])
surface_module._fit_region(corner_face,np.array([[0,1,2,3]],"<i4"),1.,tank,np.empty(0),
                           tank,fixture,0,0.,3.,np.empty(4,"i"))
np.testing.assert_array_equal(corner_face,original)
# The first effector ceases to be an aligned box. The second
# remains stationary and keeps its original index in the scene.
fixed=([.2,0,0],[.4,.1,.1])
track=dict(solids=[[([0.,0.,0.],[.1,.1,.1]),fixed],[fixed]],solid_ids=[[0,1],[1]])
previous_boxes={}
for tick in (0,1):
    names=[]
    _,obstacles,_=surface_module.frame_cuts(None,tick,track,names)
    assert surface_module._slab_motion(names,obstacles,previous_boxes,.01) is None
    previous_boxes=dict(zip(names,obstacles))
# Only the slit centred on a voxel can carry volume density. A parcel
# between centres must remain in the point cloud, even at mist size.
for x,expected in ((.005,False),(.01,True)):
    walls = [([-1,-1,-1],[x-.003,1,1]),([x+.003,-1,-1],[1,1,1])]
    water = np.array([[x,0,0,1.e-6,1,0,0,.02]],"f")
    _, packet, _ = liquid._prepare(water,.01,None,4,3,None,walls)
    assert packet[5].tolist()==[expected]
obj = liquid.install_frame(bpy.context.scene.collection,parcel,1)
graph = obj.modifiers[-1].node_group.copy()
obj.modifiers[-1].node_group = graph
material = graph.nodes.get("Set Material").inputs["Material"].default_value
output = material.node_tree.nodes["Material Output"].inputs["Surface"]
assert graph.nodes["Film caps"].inputs["Material"].default_value == material
dispatch = output.links[0].from_node
assert dispatch.inputs[0].links[0].from_node.inputs[0].links[0].from_node.attribute_name=="liquid.cap"
mix = dispatch.inputs[1].links[0].from_node
assert mix.type=="MIX_SHADER"
gas = mix.inputs[2].links[0].from_node
assert gas.type=="MIX_SHADER" and gas.inputs[0].links[0].from_node.inputs[1].default_value==2.5
film,bubble = [port.links[0].from_node for port in list(gas.inputs)[1:3]]
assert bubble.type=="BSDF_GLASS" and np.isclose(bubble.inputs["IOR"].default_value,1/1.333)
assert film.inputs[1].links[0].from_node.type=="BSDF_TRANSPARENT"
assert film.inputs[2].links[0].from_node.type=="BSDF_DIFFUSE"
assert film.inputs[0].links[0].from_node.operation=="DIVIDE"
drop = mix.inputs[1].links[0].from_node
assert drop.inputs["Transmission Weight"].default_value==1
assert tuple(drop.inputs["Base Color"].default_value)==(1,1,1,1)
assert drop.inputs["Roughness"].default_value<=.02
assert np.isclose(drop.inputs["IOR"].default_value,1.333)
assert mix.inputs[0].links[0].from_node.inputs[0].links[0].from_node.attribute_name=="liquid.phase"
# Read evaluated points through Blender's mesh API.
vertices = graph.nodes.new("GeometryNodePointsToVertices")
capture = graph.nodes.new("GeometryNodeStoreNamedAttribute")
capture.domain,capture.data_type = "POINT","FLOAT"
capture.inputs["Name"].default_value = "render.radius"
graph.links.new(graph.nodes["Set Material"].outputs[0],capture.inputs["Geometry"])
graph.links.new(graph.nodes.new("GeometryNodeInputRadius").outputs[0],capture.inputs["Value"])
graph.links.new(capture.outputs[0],vertices.inputs[0])
graph.links.new(vertices.outputs[0],graph.nodes["Group Output"].inputs[0])
bpy.context.scene.frame_set(1)
evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
xyz = np.array([v.co[:] for v in evaluated.vertices])
assert np.array_equal(np.bincount(np.rint(xyz[:,0]).astype(int)),[0,64,16,1])
assert len(np.unique(xyz,axis=0))==81 and np.any((xyz==[3,0,0]).all(axis=1))
np.testing.assert_allclose(sum(d.value for d in evaluated.attributes["liquid.gas_volume"].data),1.e-6,rtol=1.e-6)
fan = xyz[:,0]<1.5
velocity = np.array([v.vector[:] for v in evaluated.attributes["velocity"].data])
np.testing.assert_allclose(velocity[fan].mean(axis=0),0,atol=1.e-6)
np.testing.assert_allclose(velocity[fan],(xyz[fan]-[1,0,0])*(.35/.0175),atol=3.e-6)
assert np.max(np.linalg.norm(velocity[fan],axis=1))>.25 and not velocity[~fan].any()
# Both renderers and the shutter consume the same physical radii.
sc = bpy.context.scene
engine = sc.render.engine
for sc.render.engine in ("CYCLES","BLENDER_EEVEE_NEXT" if bpy.app.version<(5,0,0) else "BLENDER_EEVEE"):
    for sub in (0.,.1):
        sc.frame_set(1,subframe=sub)
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        actual = np.array([d.value for d in evaluated.attributes["render.radius"].data])
        expected = surface_module.drop_radii(np.array([0],"u8"),np.array([.01],"f"),np.array([64]))
        np.testing.assert_array_equal(np.sort(actual[fan]),np.sort(expected.astype("f")))
sc.render.engine = engine
sc.frame_set(1)
# The caps carry the exposed film. Cull the redundant parcel and
# retain the same sized spray and the original cache.
parcel.attributes.new("liquid.foam","FLOAT","POINT")
parcel.update()
evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
xyz = np.array([v.co[:] for v in evaluated.vertices])
assert np.array_equal(np.bincount(np.rint(xyz[:,0]).astype(int)),[0,64,0,1])
assert len(parcel.vertices)==3+64+16 and parcel.attributes["liquid.count"].data[-2].value==16
liquid._remove_frame(obj)
bpy.data.node_groups.remove(graph)

# Keep per-packet draws stable even at a batch boundary, with
# the full unsigned range of persistent IDs.
stream_ids = np.array([0,1,2**32-1,2**32,2**64-1],"u8")
budgets = np.linspace(.0002,.0006,len(stream_ids))
batch = liquid._CAP_BATCH
try:
    liquid._CAP_BATCH = 7
    drawn = list(liquid._film_samples(budgets,stream_ids))
finally:
    liquid._CAP_BATCH = batch
parents,uvw,area = (np.concatenate(column) for column in zip(*drawn))
for i,key in enumerate(stream_ids):
    selected = parents==i
    reference = np.random.Generator(np.random.PCG64(int(key)))
    np.testing.assert_array_equal(uvw[selected],reference.random((selected.sum(),4))[:,1:])
    np.testing.assert_allclose(area[selected].sum(),budgets[i],rtol=1.e-12)

# Compare face ownership as well as the point. A tie at a shared edge
# changes the triangle used to interpolate velocity and foam depth.
def check_film_projection():
    from mathutils.bvhtree import BVHTree
    rng = np.random.default_rng(310)
    cells = np.indices((11,9)).reshape(2,-1).T
    points = np.column_stack((cells,rng.normal(size=len(cells))*.15)).astype("f")
    starts = np.arange(len(points)).reshape(11,9)[:-1,:-1].ravel()
    faces = np.vstack([starts[:,None]+delta for delta in ([0,9,1],[9,10,1])]).astype("i")
    # Duplicate faces force an exact tie, including in the short final branch.
    faces = np.vstack((faces,faces[-5:]))
    sample = rng.uniform([-1,-1,-1],[11,9,1],(6500,3))
    sample = np.vstack((sample,points,points[faces[:,:2]].mean(axis=1)))
    for n in (1,3,4,5,17,len(faces)):
        tree = BVHTree.FromPolygons(points.tolist(),faces[:n].tolist(),all_triangles=True)
        with surface_module.film_surface(points,faces[:n]) as project:
            xyz,normal,ids = project(sample,1.)
            for i,q in enumerate(sample.tolist()):
                hit,axis,face,_ = tree.find_nearest(q,1.)
                assert ids[i]==(-1 if face is None else face),(n,i,ids[i],face)
                if face is not None:
                    assert tuple(xyz[i])==hit[:],(n,i,xyz[i],hit)
                    assert tuple(normal[i])==axis[:],(n,i,normal[i],axis)
    with np.testing.assert_raises(ValueError):
        project(sample,1.)
check_film_projection()

# At a right-angle fold the rounded products in Vector.dot decide
# which side owns the sample. Both normals point upward.
def check_film_fold():
    from mathutils import Vector
    anchor = Vector((1,1,1)).normalized()
    for axis in ((1,-3,2),(-2,-3,5)):
        sample = Vector(axis).normalized()
        def project(xyz,h):
            normal = anchor if np.shares_memory(xyz,packet) else sample
            return xyz,np.tile(np.array(normal,"f"),(len(xyz),1)),np.zeros(len(xyz),"i")
        packet = np.array([[0.,0.,0.,-.0004]])
        keys = np.array([234],"u8")
        caps = liquid._project_caps(project,packet,keys,np.zeros((1,3)),.04,None,[],[],np.ones(1))
        assert (caps is not None)==(sample.dot(anchor)>0)
check_film_fold()

# The cap sampler spends a packet's measured area, independent of
# neighbours. Re-projecting onto a sheet cannot jump a thin receiver.
film = np.array([[0.,0.,.002,-.0004],[.03,0.,.002,-.0002]])
seed = np.array([234,987],"u8")
face = np.array([[-1.,-1.,0.],[1.,-1.,0.],[0.,1.,0.]],"f")
tri = np.array([[0,1,2]],"i")
def cap_test(p,ids,body=(),solids=()):
    return liquid._film_caps(face,tri,p,ids,np.zeros_like(p[:,:3]),.04,None,solids,body,np.full(len(p),.0012))
caps = cap_test(film,seed)
np.testing.assert_allclose(caps[:,5].sum(),-.0012*film[:,3].sum(),rtol=1.e-6)
np.testing.assert_allclose(np.pi*caps[:,3] @ caps[:,3],-film[:,3].sum(),rtol=1.e-6)
# A constant-area draw stays put through changes in gas volume and
# triangle indexing. The first draw of ID 0 covers this whole packet.
radius = .0005
packet = np.array([[0.,0.,0.,-np.pi*radius**2]])
key = np.array([0],"u8")
def one_draw(sheet,indices,count):
    specific = 4*radius/(3*np.sqrt(count))
    return liquid._film_caps(sheet,indices,packet,key,np.zeros((1,3)),.04,None,[],[],np.array([specific]))

def check_film_motion():
    first = one_draw(face,tri,2)
    for indices,count in ((tri,3),(np.roll(tri,1,axis=1),2)):
        other = one_draw(face,indices,count)
        np.testing.assert_allclose(other[:,:4],first[:,:4],atol=2.e-7)

def check_film_edge():
    # The measured disk fits just inside the lower edge of the sheet.
    sheet = face.copy()
    sheet[:2,1] = one_draw(face,tri,1)[0,1]-radius-1.e-6
    disks = one_draw(sheet,tri,3)
    assert (disks[:,1]-disks[:,3]>=sheet[0,1]).all(),disks

def check_film_storage():
    markers = np.zeros((len(seed),9))
    markers[:,:4] = film
    markers[:,7] = .1
    markers[:,8] = -.0004*film[:,3]
    rows = sum(len(index) for index,_,_ in liquid._film_samples(-film[:,3],seed))
    assert liquid._frame_bytes(markers,seed)==markers.nbytes+seed.nbytes+rows*6*8
    fine = liquid._film_caps(face,tri,film,seed,np.zeros((2,3)),.04,None,[],[],np.full(2,.0004))
    assert len(fine)==len(caps)==rows
    np.testing.assert_allclose(fine[:,5].sum(),-.0004*film[:,3].sum(),rtol=1.e-6)
    np.testing.assert_allclose(np.pi*fine[:,3] @ fine[:,3],-film[:,3].sum(),rtol=1.e-6)

check_film_motion()
check_film_edge()
check_film_storage()
last = cap_test(film[1:],seed[1:])
np.testing.assert_array_equal(last,caps[-len(last):])
assert np.ptp(caps[:,3])>0 and not caps[:,2].any()
gate = np.array([[0,0,.001],[.3,.3,.0001],*np.eye(3)])
assert cap_test(film,seed,solids=surface_module.aligned_cuts([gate])) is None
gate[2:]=np.array([[.8,.6,0],[-.6,.8,0],[0,0,1.]])
for cuts in (surface_module.body_cuts([gate],[]),surface_module.body_cuts([],[gate])):
    assert cap_test(film,seed,cuts) is None

# A collapsed face must transfer its first corner. Never index the last
# face of the pool when a cap has no owner.
def check_cap_fields():
    points = np.eye(3,dtype="f")
    faces = np.array([[2,1,2],[1,2,0]],"i")
    depth = np.array([1,2,4],"f")
    samples = np.tile([.25,.5,.25,.001,1.,1.e-9],(4097,1))
    samples[-1,4] = 0
    velocity,foam = liquid._cap_fields(points,faces,points,depth,samples)
    np.testing.assert_array_equal(velocity[-2:],[[.25,.5,.25],[0,0,1]])
    np.testing.assert_array_equal(foam[-2:],[2.25,4])
    samples[-1,4] = -1
    with np.testing.assert_raises(ValueError):
        liquid._cap_fields(points,faces,points,depth,samples)
check_cap_fields()

def check_thin_cap():
    from unittest.mock import Mock,patch
    # At the second corner of a nearly collinear triangle, the third
    # corner's weight is exactly zero only with separate products.
    vertices = np.array([[.007047969,.008019581,.0031091024],
                         [.41765872,.82777965,.19953445],
                         [.21234816,.41788912,.10131926]],"f")
    cap = np.array([[*vertices[1],.001,0.,1.e-9]])
    kernels = surface_module._kernels()
    with patch.dict(kernels,cap_fields=Mock(wraps=kernels["cap_fields"])):
        _,foam = liquid._cap_fields(vertices,[[0,1,2]],vertices,[0,0,1],cap)
        assert foam[-1]==0,foam[-1]
        # Widen only referenced corners, even when a few caps share
        # a surface containing millions of unreferenced vertices.
        assert kernels["cap_fields"].call_args.args[0] is vertices
check_thin_cap()

# Film depth stays continuous when the supporting triangle changes.
def check_cap_depth():
    sheet = np.array([[0,0,0],[1,0,0],[0,-1,0],[0,1,0]],"f")
    faces = np.array([[1,0,2],[0,1,3]],"i")
    disks = np.array([[.5,-1.e-6,0,.001,0,0],[.5,1.e-6,0,.001,1,0]])
    _,depth = liquid._cap_fields(sheet,faces,np.zeros_like(sheet),np.array([0,0,0,6],"f"),disks)
    np.testing.assert_allclose(depth[-2:],[0,6.e-6],atol=1.e-10)


check_cap_depth()

# Motion blur follows the linear velocity field on a turning face.
speed = np.array([[0.,0.,0.],[0.,1.,0.],[-1.,0.,0.]],"f")
unit = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],"f")
turn = liquid._bulk(unit,tri,np.ones(3,"f"),speed,np.array([[.1,.8,0,.001,0.,4.e-9]]))
np.testing.assert_allclose(turn.attributes["velocity"].data[-1].vector[:],[-.8,.1,0],atol=1.e-6)
bpy.data.meshes.remove(turn)

# Only the caps become visible points. Keep all simulation vertices
# and their original IDs for export. The cap points travel with water.
vel = np.tile([2.,0.,0.],(3,1)).astype("f")
try:
    liquid._CAP_BATCH = 7
    mesh = liquid._bulk(face,tri,np.array([0,2,4],"f"),vel,caps)
finally:
    liquid._CAP_BATCH = batch
obj = liquid.install_frame(bpy.context.scene.collection,mesh,1)
graph = obj.modifiers[-1].node_group.copy()
obj.modifiers[-1].node_group = graph
vertices = graph.nodes.new("GeometryNodePointsToVertices")
graph.links.new(graph.nodes["Film caps"].outputs[0],vertices.inputs[0])
graph.links.new(vertices.outputs[0],graph.nodes["Group Output"].inputs[0])
bpy.context.scene.frame_set(1)
evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
assert len(evaluated.vertices)==len(caps)
np.testing.assert_allclose([v.value for v in evaluated.attributes["liquid.foam"].data],
                           caps[:,0]+1.5*caps[:,1]+2.5,rtol=1.e-6)
np.testing.assert_allclose([v.co[:] for v in evaluated.vertices],caps[:,:3],atol=1.e-7)
np.testing.assert_allclose([v.vector[:] for v in evaluated.attributes["velocity"].data],
                           np.tile([2.,0.,0.],(len(caps),1)))
liquid._remove_frame(obj)
bpy.data.node_groups.remove(graph)

# The mist writer preserves extinction and the area-weighted velocity
# across a negative tile seam. Only the coarse drop reaches Cycles
# as a point, but exporting the frame still sees all three parcels.
import openvdb
with tempfile.TemporaryDirectory() as tmp:
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(tmp)/"mist.blend"))
    packet = np.zeros((3,8),"f")
    packet[:,0] = [-.08,-.08,.1]
    packet[:,4] = [1,3,0]
    radius = np.array([.00008,.00008,.002],"f")
    phases = np.ones(3,"f")
    fine = radius<=.0001
    # The thin wall lies entirely between sample centres. No density
    # should appear across that wall or outside the domain at y < -.005.
    limits = liquid._cloud_limits(packet[fine,:3],([-1,-.005,-1],[1,1,1]),
                                  [([-.075,-1,-1],[-.074,1,1])])
    particles = packet,radius,phases,np.zeros((3,3),"f"),np.ones(3,"f"),fine,limits,None
    mesh = bpy.data.meshes.new("Mist test")
    liquid.add_particles(mesh,packet,radius,phases)
    assert "liquid.gas_volume" not in mesh.attributes
    obj = liquid.install_frame(bpy.context.scene.collection,mesh,1)
    mist = liquid.Mist()
    cloud, = mist.draw(obj,particles,.01,1)
    assert cloud is not None
    graph = obj.modifiers[-1].node_group.copy()
    obj.modifiers[-1].node_group = graph
    vertices = graph.nodes.new("GeometryNodePointsToVertices")
    graph.links.new(graph.nodes["Set Material"].outputs[0],vertices.inputs[0])
    graph.links.new(vertices.outputs[0],graph.nodes["Group Output"].inputs[0])
    bpy.context.scene.frame_set(1)
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    assert len(evaluated.vertices)==1 and np.isclose(evaluated.vertices[0].co.x,.1)
    assert cloud.data.filepath.startswith("//")
    grids = {g.name:g for g in openvdb.readAll(bpy.path.abspath(cloud.data.filepath))[0]}
    total = sum(v.value for v in grids["density"].citerOnValues())
    np.testing.assert_allclose(total*.01**3,4*np.pi*.00008**2,rtol=.001)
    assert all(v.min[0]<=-8 and v.min[1]>=0 for v in grids["density"].citerOnValues())
    np.testing.assert_allclose(grids["velocity"].getConstAccessor().getValue((-8,0,0)),[2,0,0])
    del grids
    # Point jitter and live radius scaling have their own wall clearance.
    points = cloud.data["physika_parcels"].data
    for vertex,gap in zip(points.vertices,points.attributes["liquid.clearance"].data):
        assert vertex.co.x+gap.value<=-.075 and vertex.co.y-gap.value>=-.005
    addon.export_liquid(obj,Path(tmp)/"mist.npz")
    with np.load(Path(tmp)/"mist.npz") as exported:
        np.testing.assert_allclose(exported["radius"],radius)
        np.testing.assert_array_equal(exported["mist"],fine)
        np.testing.assert_array_equal(exported["count"],[1,1,1])
    liquid._remove_frame(cloud)
    liquid._remove_frame(obj)
    bpy.data.node_groups.remove(graph)
    mist.discard()


# One parcel can straddle the mist threshold. Check the actual VDB
# integral and the point/volume partition against the exported spectrum.
with tempfile.TemporaryDirectory() as tmp:
    key = np.array([2**62+1],"u8")
    p = np.array([[0,0,0,.001,0,0,0,.01,0]],"f")
    arrays = liquid._prepare(p,.01,key,4,3,None,[])
    frame = liquid.install_frame(bpy.context.scene.collection,liquid._mesh(*arrays),1)
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(tmp)/"mixed.blend"))
    mist = liquid.Mist(Path(tmp)/"mixed.blend")
    cloud, = mist.draw(frame,arrays[1],.01,1)
    addon.export_liquid(frame,Path(tmp)/"split.npz")
    # When the grid cannot fit, all fine daughters have mesh positions.
    # The export must still group them and keep the right coarse slots.
    discrete = liquid._mesh(*arrays,volumes=False)
    liquid._export(discrete,Path(tmp)/"points.npz")
    bpy.data.meshes.remove(discrete)
    with np.load(Path(tmp)/"split.npz") as data, np.load(Path(tmp)/"points.npz") as other:
        for name in data.files:
            np.testing.assert_array_equal(data[name],other[name])
        radius = np.array([frame.data.attributes["liquid.radius"].data[-1].value],"f")
        size = surface_module.drop_radii(key,radius,arrays[1][4])
        fine = size<=.0001
        assert fine.sum()>1 and not fine.all()
        assert "drop_radius" not in data
        np.testing.assert_array_equal(data["mist"],[False]*(~fine).sum()+[True])
        np.testing.assert_array_equal(data["count"],[1]*(~fine).sum()+[fine.sum()])
        slots = np.append(np.flatnonzero(~fine),surface_module.MIST_SLOT)
        np.testing.assert_array_equal(data["id"],surface_module.drop_ids(key,slots))
        np.testing.assert_array_equal(data["P"],[v.co[:] for v in frame.data.vertices])
        np.testing.assert_array_equal(data["v"],[v.vector[:] for v in frame.data.attributes["velocity"].data])
        sizes = [v.value for v in frame.data.attributes["liquid.size"].data]
        np.testing.assert_array_equal(data["radius"][:-1],sizes[:-1])
        np.testing.assert_array_equal(data["radius"][:-1],size[~fine].astype("f"))
        np.testing.assert_allclose(data["radius"][-1],np.cbrt(np.sum(size[fine]**3)),rtol=1.e-6)
        np.testing.assert_allclose(np.sum(data["radius"].astype(float)**3),float(radius[0])**3,rtol=1.e-6)
        grid = openvdb.read(bpy.path.abspath(cloud.data.filepath),"density")
        area = sum(v.value for v in grid.citerOnValues())*.01**3
        np.testing.assert_allclose(area,2*np.pi*np.sum(size[fine]**2),rtol=.001)
    liquid._remove_frame(cloud)
    liquid._remove_frame(frame)
    mist.discard()


# One immersed packet and a spray packet reach separate optical media.
# The marked point rows remain exportable. The plume carries geometric
# area, with the full area-weighted linear velocity.
def moment(n=1.333):
    # Exclude the forward diffraction peak. Average the Fresnel ray
    # tree of an air sphere under uniform illumination of its disk.
    u,w=np.polynomial.legendre.leggauss(64)
    s=(u+1)/(2*n*n)
    i,t=np.arcsin(np.sqrt(s)),np.arcsin(n*np.sqrt(s))
    R=((np.sin(i-t)/np.sin(i+t))**2+(np.tan(i-t)/np.tan(i+t))**2)/2
    first=R*np.cos(np.pi-2*i)
    others=(1-R)**2*np.exp(2j*(i-t))/(1-R*np.exp(1j*(np.pi-2*t)))
    # Total internal reflection outside the critical disk.
    return float(w @ (first+others.real)/(2*n*n)+n**-2-n**-4)

with tempfile.TemporaryDirectory() as tmp:
    packet = np.zeros((2,8),"f")
    packet[:,0] = [-.02,.02]
    packet[:,4] = [2,-1]
    radius = np.array([.00008,.003],"f")
    packet[1,3] = -np.pi*radius[1]**2
    phases = np.array([1,3],"f")
    fine = np.array([True,True])
    limits = liquid._cloud_limits(packet[:,:3],None,[])
    particles = packet,radius,phases,np.zeros((2,3),"f"),np.ones(2,"f"),fine,limits,None
    mesh = bpy.data.meshes.new("Plume test")
    liquid.add_particles(mesh,packet,radius,phases)
    assert "liquid.gas_volume" not in mesh.attributes
    obj = liquid.install_frame(bpy.context.scene.collection,mesh,1)
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(tmp)/'mixed.blend'))
    mist = liquid.Mist()
    drop,plume = mist.draw(obj,particles,.01,1)
    assert drop.data.filepath!=plume.data.filepath
    group = next(n for n in plume.data.materials[0].node_tree.nodes if n.type=="GROUP")
    shader = next(n for n in group.node_tree.nodes if n.bl_idname=="ShaderNodeVolumePrincipled")
    np.testing.assert_allclose(shader.inputs['Anisotropy'].default_value,moment(),atol=1.e-6)
    grids = {g.name:g for g in openvdb.readAll(bpy.path.abspath(plume.data.filepath))[0]}
    total = sum(v.value for v in grids['density'].citerOnValues())
    np.testing.assert_allclose(total*.003**3,-packet[1,3],rtol=.001)
    np.testing.assert_allclose(grids['velocity'].getConstAccessor().getValue((7,0,0)),[-1,0,0])
    del grids
    for ob in (drop,plume,obj):
        liquid._remove_frame(ob)
    mist.discard()


# The cubic interpolant has two pitches of support on either side of
# every nonzero node. Include a packet too close for its initial
# quadratic stencil, and a gate much thinner than one grid spacing.
with tempfile.TemporaryDirectory() as tmp:
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(tmp)/'gate.blend'))
    area = np.pi*.002**2
    volume = (4/3)*.0009*area
    for i,x in enumerate((-.002,.0004,.00045)):
        if i==2:
            # 10,000 small bubbles, one parcel. A three-millimetre
            # wet slot cannot hold even one coarse cubic footprint.
            area = np.pi*.005**2
            volume = (4/3)*.00005*area
        water = [[a,b,c,1.,0,0,0,0,0] for a in (-.01,-.005,0.)
                 for b in (-.005,0,.005) for c in (-.005,0,.005)]
        data = np.array(water+[[x,0,0,-area,0,0,0,-.1,volume]])
        gate = [([.0005,-1,-1],[.0006,1,1])]
        if i==2:
            gate.append(([-.0026,-1,-1],[-.0025,1,1]))
        result = liquid._prepare(data,.01,None,4,3,None,gate)
        assert result[1][5].all() and result[1][4].max()<=512
        obj = liquid.install_frame(bpy.context.scene.collection,liquid._mesh(*result),1)
        mist = liquid.Mist()
        plume, = mist.draw(obj,result[1],.01,1)
        grids = {g.name:g for g in openvdb.readAll(bpy.path.abspath(plume.data.filepath))[0]}
        nodes = [(v.min[0],v.value) for v in grids["density"].citerOnValues() if v.value]
        h = grids["density"].transform.voxelSize()[0]
        if i==2:
            assert h<.005 and (min(j for j,_ in nodes)-2)*h >= -.0025
        assert (max(j for j,_ in nodes)+2)*h <= .0005
        np.testing.assert_allclose(sum(w for _,w in nodes)*h**3,area,rtol=.001)
        path = Path(tmp)/f"gate{i}.npz"
        addon.export_liquid(obj,path)
        with np.load(path) as exported:
            np.testing.assert_allclose(exported["gas_volume"],[volume],rtol=1.e-6)
            np.testing.assert_allclose(exported["P"][:,0],[x],rtol=1.e-6)
        del grids
        for ob in (plume,obj):
            liquid._remove_frame(ob)
        mist.discard()


# Inspect submissions without retaining four large arrays. Real packet,
# draw count and RSS for this area are exercised by foam/budget.py.
class FilmTake:
    manifest = {"schemas":{"liquid.0":[{"name":"liquid.gas_volume"}]},
                "clock":{"spans":[{"dt":"1/24","ticks":3}]}}
    def collider_instances(self,k):
        return []
    def column(self,k,table,name):
        if name=="liquid.id":
            return np.array([9],"<u8")
        if name=="liquid.phase":
            return np.array([2],"<u4")
        if name in ("P","v"):
            return np.zeros(3,"<f4")
        return np.array([{"liquid.area":self.area,"liquid.gas_volume":self.area*.001,
                          "liquid.age":.1}.get(name,0.)],"<f4")

class CountingPool:
    pending = peak = 0
    def submit(self,*args):
        self.pending += 1
        self.peak = max(self.peak,self.pending)
        return self
    def result(self):
        self.pending -= 1

def check_queue():
    take = FilmTake()
    # Treating every draw as the smallest disk serialized an ordinary
    # half-square-metre frame. The actual uncut stream fits four times.
    for area,expected in ((.001,4),(.5,4),(100.,1)):
        take.area = area
        pool = CountingPool()
        row = dict(voxel=.05,solids=[[]]*4)
        assert [k for k,_ in liquid._frames(pool,take,0,row,4)]==list(range(4))
        assert pool.peak==expected,(area,pool.peak)
    ids = np.array([9,37,51,104],dtype="<u8")
    markers = np.zeros((len(ids),9))
    markers[:,3] = [-.001,-1.,-.4,.2]
    markers[:,7] = [.1,.1,-.1,0.]
    rows = sum(len(i) for i,_,_ in liquid._film_samples(-markers[:2,3],ids[:2]))
    assert liquid._frame_bytes(markers,ids)==markers.nbytes+ids.nbytes+rows*6*8

def check_plume_mean():
    # The writer averages first and rounds the node once. Individually
    # safe packet velocities can average to a pair of half-float ties.
    n = np.array([1.,1.,0.])/np.sqrt(2.)
    gate = np.r_[-.104*n,[.1,1.,1.],n,[-n[1],n[0],0.,0.,0.,1.],0.]
    distance = .004-.002*abs(n).sum()
    speed = 2.0005/np.sqrt(2.)+48*distance
    old = gate.copy()
    old[:3] -= speed*n/24
    p = np.zeros((2,8))
    p[:,3] = -1.e-9
    p[:,4:6] = [[1.0003,.9999],[.9999,1.0003]]
    p[:,7] = -.1
    limits = liquid._volume_limits(p[:,:3],None,[],None,[gate],([old],1/24))
    phase,radius = np.full(2,3,'f'),np.full(2,.001)
    particles = p,radius,phase,np.zeros((2,3)),np.ones(2),np.ones(2,bool),limits,None
    mesh = bpy.data.meshes.new("Mixed velocities")
    liquid.add_particles(mesh,p,radius,phase)
    obj = liquid.install_frame(bpy.context.scene.collection,mesh,1)
    mist = liquid.Mist()
    try:
        plume, = mist.draw(obj,particles,.01,1)
        grids = {g.name:g for g in openvdb.readAll(bpy.path.abspath(plume.data.filepath))[0]}
        assert grids["density"].getConstAccessor().getValue((0,0,0))>0
        v = np.array(grids["velocity"].getConstAccessor().getValue((0,0,0)))
        assert abs(v @ n-speed)<=48*distance,v
        liquid._remove_frame(plume)
    finally:
        liquid._remove_frame(obj)
        mist.discard()


def check_plume(far):
    # Two micrometres wide at x = 10 km, and an ordinary packet
    # approaching a 0.1 mm gate at 1 m/s during a centred shutter.
    xyz = [10000.,0.,0.] if far else [-.002,0.,0.]
    r = .001
    p = np.array([[*xyz,-np.pi*r*r,1.,.25,0.,-.1]])
    low = np.array([[-np.inf,-1.e-6 if far else -np.inf,-np.inf]])
    high = np.array([[np.inf,1.e-6,np.inf]]) if far else np.array([[.0005,np.inf,np.inf]])
    phase = np.array([3],"f")
    radius = np.array([r],"f")
    particles = p,radius,phase,np.zeros((1,3)),np.ones(1),np.array([True]),(low,high),None
    mesh = bpy.data.meshes.new("Plume stencil")
    liquid.add_particles(mesh,p,radius,phase)
    obj = liquid.install_frame(bpy.context.scene.collection,mesh,1)
    mist = liquid.Mist()
    try:
        plume, = mist.draw(obj,particles,.01,1)
        fields = {g.name:g for g in openvdb.readAll(bpy.path.abspath(plume.data.filepath))[0]}
        density = fields["density"]
        pitch = density.transform.voxelSize()[0]
        nodes = [(v.min,v.value) for v in density.citerOnValues() if v.value]
        np.testing.assert_allclose(sum(w for _,w in nodes)*pitch**3,-p[0,3],rtol=.001)
        position = np.array([index for index,_ in nodes])*pitch+np.array(plume.location)
        if far:
            assert np.max(abs(position[:,1]))+2*pitch<=1.e-6
            assert np.max(abs(position[:,0]-10000.))<=2*pitch
        else:
            velocity = fields["velocity"].getConstAccessor()
            v = np.array([velocity.getValue(i) for i,_ in nodes])
            np.testing.assert_allclose(v[:,1],.25,rtol=.001)
            reach = (position[:,0]+2*pitch+v[:,0]/48).max()
            assert reach<=.0005,reach
        liquid._remove_frame(plume)
    finally:
        liquid._remove_frame(obj)
        mist.discard()


check_queue()
with tempfile.TemporaryDirectory() as tmp:
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(tmp)/"shutter.blend"))
    render = bpy.context.scene.render
    render.fps = 24
    render.fps_base = 1.
    render.motion_blur_position = "CENTER"
    render.motion_blur_shutter = 1.
    check_plume(True)
    check_plume(False)
    check_plume_mean()

    # Translating gate, packet on its negative side. At a shutter
    # endpoint, the wall has moved too. Keep the tangential velocity.
    wall = np.array([.00055,0,0,.00005,1,1,*np.eye(3).ravel(),0.])
    old = wall.copy()
    old[0] -= .25/24
    xyz = np.array([[-.002,0.,0.]])
    lo,hi,geometry = liquid._volume_limits(xyz,None,[],None,[wall],([old],1/24))
    for method,t in (("CENTER",1/48),("START",1/24),("END",-1/24)):
        render.motion_blur_position = method
        advection = liquid._plume_velocity(xyz,np.array([[np.sign(t),.25,0.]]),.001,
                                    (lo+.002,hi-.002),render,xyz,np.zeros(3),geometry)
        assert .25<=advection[0,0] if t>0 else advection[0,0]<=.25
        np.testing.assert_allclose(advection[0,0],.25+hi[0,0]/t,rtol=np.finfo(np.float16).eps)
        assert advection[0,1]==.25
        assert t*advection[0,0]<=hi[0,0]+t*.25


# A spinning shaft must have a stationary radial support. Following a
# material point incorrectly moved the tangent by one radius per tick.
def check_shaft_exposure():
    render = bpy.context.scene.render
    render.fps = 24
    render.fps_base = render.motion_blur_shutter = 1.
    render.motion_blur_position = "CENTER"
    old = np.r_[np.zeros(3),[.01,.01,.1],np.eye(3).ravel(),1.]
    rotor = old.copy()
    rotor[6:15] = [0.,1.,0.,-1.,0.,0.,0.,0.,1.]
    xyz = np.array([[.014,0.,0.],[-.014,0.,0.]])
    lo,hi,geometry = liquid._volume_limits(xyz,None,[],None,[rotor],([old],1/24))
    v = liquid._plume_velocity(xyz,np.zeros_like(xyz),.001,(lo+.002,hi-.002),render,xyz,np.zeros(3),geometry)
    np.testing.assert_allclose(v,0.,atol=1.e-10)
    for sign in (-1,1):
        assert (abs(xyz[:,0]+sign*v[:,0]/48)-.003>=.01).all()


check_shaft_exposure()


def plates(*heights,edge=2.):
    # Two triangles per open plate, in one evaluated receiver.
    triangles = []
    for z in heights:
        a,b,c,d = [-2.,-2.,z],[edge,-2.,z],[edge,2.,z],[-2.,2.,z]
        triangles.extend(([a,b,c],[a,c,d]))
    class Plates:
        def collider_instances(self,tick):
            return [([0,0,0],[0,0,0,1],[1,1,1],memoryview(np.asarray(triangles)),None)]
    return surface_module.collider_frames(Plates(),0)[1][0]


def clear_rim():
    # Both markers beyond the plate, a third just past the rim, and
    # a plate ending inside the radius of the nearest wet markers.
    for points,z,edge in (([[0,0,0],[0,0,1]],.5,-.25),
                          ([[0,0,0],[0,0,1],[.6,0,0]],.5,.5),
                          ([[.45,0,0],[.45,0,.25],[.25,0,0]],.125,.5)):
        verts,faces = surface_module.surface(np.array(points,float),3,smoothing=0,bodies=plates(z,edge=edge))
        a,b,c = verts[faces].astype(float).transpose(1,0,2)
        volume = abs((a*np.cross(b,c)).sum()/6)
        assert abs(volume/(len(points)*1.5**3)-1)<.003,volume


def translating_plate():
    old = plates(.004).ravel()
    body = plates(-.004).ravel()
    xyz = np.zeros((1,3))
    _,_,bottom,_ = liquid._cloud_limits(xyz,None,[],bodies=[body],velocity=xyz,body_motion=([old],.01))
    np.testing.assert_allclose(bottom[0,2],-.8,atol=1.e-9)


def stationary_plate():
    # Stretch only a disconnected triangle. Its moving bounds centre
    # must not drag the query off the stationary plate.
    def pair(edge):
        class Plates:
            def collider_instances(self,tick):
                vertices = [[[-1,-1,0],[1,-1,0],[1,1,0]],[[-1,-1,0],[1,1,0],[-1,1,0]],
                            [[7,-1,0],[edge,-1,0],[edge,1,0]]]
                return [([0,0,0],[0,0,0,1],[1,1,1],memoryview(np.array(vertices,float)),None)]
        return surface_module.collider_frames(Plates(),0)[1][0].ravel()
    _,_,speed = liquid._support_plane(np.array([[0.,0.,.1]]),pair(13),pair(9),1)
    np.testing.assert_allclose(speed,0.,atol=1.e-10)

    # A receding ceiling was closer to the sample last frame. Its
    # motion must not be attributed to the stationary floor.
    p = np.array([[0.,0.,.1]])
    _,_,speed = liquid._support_plane(p,plates(0.,.30).ravel(),plates(0.,.11).ravel(),1.)
    np.testing.assert_allclose(speed,0.,atol=1.e-10)


def channel_drops():
    p = np.array([[0.,0.,-.05,.2],[0.,0.,.05,.2]])
    pair = plates(-.75,.75)
    verts,faces = surface_module.surface(p,1.,smoothing=0,bodies=pair)
    assert len(verts)==6 and len(faces)==8,(len(verts),len(faces))
    assert len(list(surface_module._sheet_regions(p,pair,1.)))==1


def batch_builds():
    from unittest.mock import Mock,patch
    body,old = plates(-.004).ravel(),plates(-.005).ravel()
    xyz = np.zeros((9,3))
    render = bpy.context.scene.render
    render.fps = 24
    render.fps_base = render.motion_blur_shutter = 1.
    render.motion_blur_position = "CENTER"
    lo,hi,geometry = liquid._volume_limits(xyz,None,[],None,[body],([old],1/24))
    kernels = surface_module._kernels()
    build,release = (Mock(wraps=kernels[key]) for key in ("support","release"))
    with patch.object(liquid,'_CAP_BATCH',2),patch.dict(kernels,support=build,release=release):
        v = liquid._plume_velocity(xyz,xyz,.001,(lo+.002,hi-.002),render,xyz,np.zeros(3),geometry)
    assert build.call_count==release.call_count==2
    np.testing.assert_array_equal(v,0.)


def released_planes():
    import gc,weakref
    gc.collect()
    samples = np.array([[1.,0.,0.]])
    normal = samples.copy()
    ref = weakref.ref(normal)
    enabled = gc.isenabled()
    gc.disable()
    try:
        v = liquid._plane_projection(samples,[(normal,np.zeros(1),np.zeros(1))])
        del normal
        np.testing.assert_array_equal(v,0.)
        assert ref() is None
    finally:
        if enabled:
            gc.enable()


clear_rim()
translating_plate()
stationary_plate()
channel_drops()
batch_builds()
released_planes()


def rim_bulk():
    p = np.array([[0.,0.,.25,1.],[-2.,0.,-2.,.01],[-2.,0.,2.,.01]])
    verts,faces = surface_module.surface(p,3.,smoothing=0,bodies=plates(.5,edge=.25))
    a,b,c = verts[faces].astype(float).transpose(1,0,2)
    volume = abs((a*np.cross(b,c)).sum()/6)
    assert abs(volume/(1.02*1.5**3)-1)<.01,volume


def tilted_drops():
    plate = plates(0.)
    plate[0,5] = .1
    plate[1:,8:15:3] = plate[1:,6:15:3]
    p = np.array([[0.,0.,-.09,.2],[0.,0.,.09,.2]])
    verts,faces = surface_module.surface(p,1.,smoothing=0,bodies=plate)
    gap = (verts[:,2]-.05*verts[:,0])[faces]
    assert (gap.min(1)>=-1.e-7).sum()==8 and (gap.max(1)<=1.e-7).sum()==8,gap


def mesh_frame(triangles,angle=0.):
    class Mesh:
        def collider_instances(self,tick):
            q = [0.,0.,np.sin(angle/2),np.cos(angle/2)]
            return [([0.,0.,0.],q,[1,1,1],memoryview(np.asarray(triangles,float)),None)]
    return surface_module.collider_frames(Mesh(),0)[1][0]

def check_inclined_level():
    # A planar density level, with neither particles nor receivers.
    # Moving the plane across raster slices must not create a wave.
    x,y,z = np.ogrid[:112,:16,:64]
    for slope in (.16,.27,.39):
        level = .24
        d = 10.3+slope*x-z+0.*y
        density = 1./(1.+((1-level)/level)*np.exp(-d))
        (p,_,quads),_ = surface_module._contour(density,level)
        x0,y0,z0 = p.T
        inside = (x0>5)&(x0<106)&(y0>2)&(y0<13)&(z0>6)
        error = z0[inside]-(10.3+slope*x0[inside])
        pp = np.ptp(error)
        assert len(error)>800 and pp<.004, (slope,pp)

    # Reverse the gradient for the underside and put the level across
    # a tile seam. Both tiles need the same far samples for shared arcs.
    grid = np.ascontiguousarray(density[:,:,::-1],dtype="f")
    middle = 29
    right = middle-3
    tiles = [(np.ascontiguousarray(grid[:,:,:middle+4]),(0,0,0),(-1,)*3,(*grid.shape[:2],middle)),
             (np.ascontiguousarray(grid[:,:,right:]),(0,0,right),(-1,-1,3),(*grid.shape[:2],grid.shape[2]-right))]
    def contour(g):
        (points,_,faces),v = surface_module._contour(g,level)
        return points[np.lexsort(points.T)],len(faces),v
    full,n,v = contour(grid)
    split,count,volume = contour(surface_module._Raster(grid.shape,tiles))
    assert n==count
    np.testing.assert_allclose(volume,v,rtol=1.e-10)
    np.testing.assert_allclose(full,split,rtol=0.,atol=1.e-10)


check_inclined_level()


def check_flat_shoulder():
    # A receding shoulder on either side of the crossing must not
    # move the level by a finite amount when two samples become equal.
    def height(e,reverse):
        profile = np.array([0,.2,.3,.4,.6,.6+e,.6,.6],"f")
        if reverse:
            profile = profile[::-1]
        grid = np.broadcast_to(profile,(7,7,len(profile)))
        (xyz,_,_),_ = surface_module._contour(grid,.5)
        x,y,z = xyz.T
        return z[(x>1)&(x<5)&(y>1)&(y<5)&(z>3)&(z<4)]

    for reverse in (False,True):
        tie = height(0.,reverse)
        assert len(tie)
        np.testing.assert_allclose(tie,3.5,atol=1.e-6)
        for epsilon in (-1.e-6,1.e-6):
            np.testing.assert_allclose(height(epsilon,reverse),tie,rtol=0.,atol=1.e-5)


check_flat_shoulder()


def check_crossing_support():
    # An open foil separates the crossing from an adjacent sample,
    # even when the density on both sides of the foil is below level.
    for z in (3.5,5.5):
        a,b,c,d = [[x,y,z] for x,y in ((-1,-1),(9,-1),(9,9),(-1,9))]
        foil = mesh_frame([[a,b,c],[a,c,d]]).ravel()
        def height(change):
            values = .65+.1*(np.arange(10)-4)
            values[3 if z<4 else 6] += change
            grid = np.broadcast_to(values,(9,9,10)).astype('f').copy(order='C')
            origin = np.zeros(3,dtype=int)
            raster = surface_module._Raster(grid.shape,[(grid,origin,(0,)*3,grid.shape)])
            with surface_module.mesh_queries() as support:
                owned = np.array([origin,grid.shape],dtype='<i4')
                surface_module._cut_body(grid,foil,origin,owned=owned,support=support)
                raster.meshes = [support.index(foil)]
                (p,_,_),_ = surface_module._contour(raster,.7)
            x,y,h = p.T
            selected = h[(x>2)&(x<6)&(y>2)&(y<6)&(h>4)&(h<5)]
            assert len(selected)
            return selected
        np.testing.assert_array_equal(height(.02),height(0.))


check_crossing_support()


def check_wet_bed():
    # A section through a resting layer must follow the solid, even
    # when the bank gains a raster row every five columns.
    h = .1
    slope = .2
    xyz = np.indices((32,12,8)).reshape(3,-1).T*(h/2)
    xyz[:,2] += slope*xyz[:,0]+.033
    a,b,c,d = [[x,y,x*slope] for x,y in ((-1,-1),(3,-1),(3,2),(-1,2))]
    bed = mesh_frame([[a,b,c],[a,c,d]])
    for samples in (3,4):
        vertices,faces = surface_module.surface(xyz,h,samples=samples,bodies=bed)
        x,y,z = vertices.T
        gap = z-slope*x
        centre = (.25<x)&(x<1.25)&(.15<y)&(y<.4)&(gap<h)
        assert centre.any() and np.max(abs(gap[centre]))<1.e-5,(samples,gap[centre].max())
        a,b,c = vertices[faces].astype(float).transpose(1,0,2)
        volume = abs((a*np.cross(b,c)).sum()/6)
        assert abs(volume/(len(xyz)*(h/2)**3)-1)<.003,volume
    # A sheet leaving the bank and a free drop retain their clear gaps.
    lifted = xyz+[0,0,.08]
    free,_ = surface_module.surface(lifted,h)
    wet,_ = surface_module.surface(lifted,h,bodies=bed)
    np.testing.assert_allclose(wet,free,atol=1.e-6)
    drop = np.array([[0.,0.,.05,.01]])
    free,_ = surface_module.surface(drop,h)
    wet,_ = surface_module.surface(drop,h,bodies=bed)
    np.testing.assert_array_equal(wet,free)

check_wet_bed()


def check_wet_edge(slope,phase,samples):
    # Even half-cell columns on an incline. The pressure solve keeps
    # centres clear of the bed even as the final weights run down to zero.
    h=.15
    x,y=(np.mgrid[-28:0,-12:12].reshape(2,-1)+.5)/2
    depth=-slope*x
    layers=np.maximum(1,np.rint(2*depth)).astype(int)
    rows=np.repeat(np.arange(len(x)),layers)
    weight=2*depth[rows]/layers[rows]
    z=(np.arange(len(rows))-np.repeat(np.cumsum(layers)-layers,layers)+.5)*weight/2
    z=np.maximum(z,.22*np.hypot(1,slope))+slope*x[rows]+phase
    water=np.column_stack((x[rows]*h,y[rows]*h,z*h,weight))
    face=np.array([[-20.,-20.,phase-20*slope],[10.,-20.,phase+10*slope],
                   [10.,20.,phase+10*slope],[-20.,20.,phase-20*slope]])*h
    slab=np.vstack((face,face-[0,0,10*h]))
    tris=[[0,1,2],[0,2,3],[6,5,4],[7,6,4]]
    for i in range(4):
        j=(i+1)%4
        tris.extend([[i,i+4,j],[j,i+4,j+4]])
    body=mesh_frame(slab[tris])
    points,faces=surface_module.surface(water,h,bodies=body,samples=samples)
    # A single closed shell without tunnels, even at the transition
    # from single-layer markers to the deeper pool.
    assert len(faces)==2*len(points)-4,(len(faces),len(points))
    labels=np.arange(len(points))
    while True:
        old=labels.copy()
        np.minimum.at(labels,faces,labels[faces].min(1)[:,None])
        labels=labels[labels]
        if np.array_equal(labels,old):
            break
    assert not labels.any()
    a,b,c=points[faces].astype(float).transpose(1,0,2)
    volume=np.sum(a*np.cross(b,c))/6
    target=weight.sum()*(.5*h)**3
    assert abs(volume/target-1)<.003
    x,y,z=(points/h).T
    gap=z-slope*x-phase
    inner=abs(y)<4
    front=x[inner].max()
    assert abs(front)<.5,front
    assert gap[inner&(x>front-2/3)].max()<.25
    assert gap[inner&(x>front-.1)].max()<.08
    # A raised, isolated drop retains its free surface.
    drop=np.array([[0.,0.,3*h,1.]])
    free=surface_module.surface(drop,h,samples=samples)
    held=surface_module.surface(drop,h,samples=samples,bodies=body)
    for original,actual in zip(free,held):
        np.testing.assert_array_equal(original,actual)

for args in ((.15,.11,3),(.21,0.,3),(.28,.23,4)):
    check_wet_edge(*args)


def check_film_corner():
    # A wedge thins out over a slope. At the side of the wedge the
    # perpendicular wall sweeps past the distance of the closest bed.
    def plate(a,b,c,d):
        return mesh_frame([[a,b,c],[a,c,d]]).ravel()
    bed=[[0,0,7.07],[32,0,13.07],[32,32,13.07],[0,32,7.07]]
    floor=plate(*bed)
    x,y=np.mgrid[6:27:2,6:27:2].reshape(2,-1).astype(float)
    xyz=np.column_stack((x,y,7.07+6*x/32+np.hypot(1.,6/32)))
    weight=(28-x)/24
    def raster(*bodies):
        with surface_module.mesh_queries() as support:
            meshes=[support.index(body) for body in bodies]
            return surface_module._density(xyz,weight,np.zeros(len(x),bool),
                2.,4,(32,)*3,[],np.zeros(3),meshes,np.array([[0,0,0],[32,32,32]]))
    expected=raster(floor)
    # The side wall still clips the contour separately. It cannot
    # change the evidence for a film aligned only with the bed.
    for s in (4.99,5.001,5.01):
        side=[[0,s,0],[32,s,0],[32,s,32],[0,s,32]]
        wall=plate(*side)
        np.testing.assert_array_equal(raster(wall,floor),expected)
        np.testing.assert_array_equal(raster(floor,wall),expected)

        both=mesh_frame(np.array(bed+side)[[[0,1,2],[0,2,3],[4,5,6],[4,6,7]]]).ravel()
        np.testing.assert_array_equal(raster(both),expected)

    # The closest point on this upright lip is an edge. The offset to
    # that edge is nearly vertical even though the face is vertical too.
    lip=plate([0,5.9,0],[32,5.9,0],[32,5.9,13.3],[0,5.9,7.3])
    np.testing.assert_array_equal(raster(floor,lip),expected)

check_film_corner()


def check_deck_order():
    # Thin water spans two decks at slightly different heights. Both
    # tangent footprints reach the join, regardless of marker order.
    def deck(lo,hi,z):
        a,b,c,d=[[lo,0,z],[hi,0,z],[hi,32,z],[lo,32,z]]
        return mesh_frame([[a,b,c],[a,c,d]]).ravel()
    bodies=[deck(0.,16.,10.),deck(16.,32.,10.5)]
    x,y=np.mgrid[6:27:2,6:27:2].reshape(2,-1).astype(float)
    x-=.5
    points=np.column_stack((x,y,np.where(x<16,11.,11.5)))
    def raster(q):
        with surface_module.mesh_queries() as support:
            meshes=[support.index(body) for body in bodies]
            return surface_module._density(np.ascontiguousarray(q),np.ones(len(q)),
                np.zeros(len(q),bool),2.,4,(32,)*3,[],np.zeros(3),meshes,
                np.array([[0,0,0],[32,32,32]]))
    np.testing.assert_allclose(raster(points),raster(points[::-1]),atol=1e-6)

check_deck_order()


def check_wet_motion():
    # Match the normal speed of a moving bed at the shutter, retaining
    # slip along it. Keep the optical boundary inside the closed solid.
    bed = np.array([0.,0.,-.5,2.,2.,.5,*np.eye(3).ravel(),0.])
    old = bed.copy()
    old[2] -= .01
    x = np.array([[0.,0.,0.],[.01,0.,0.],[0.,.01,0.],[0.,0.,.03]],"f")
    flow = np.tile(np.array([2.,3.,-.2],"f"),(4,1))
    corners = np.array([[0,1,2],[0,2,3]],"i")
    surface_module._wet_boundary(x,corners,flow,.1,np.array([0,0,0,-1]),[bed],([old],.04))
    np.testing.assert_allclose(flow[:3],np.tile([2.,3.,.25],(3,1)))
    np.testing.assert_array_equal(flow[3],np.array([2.,3.,-.2],"f"))
    assert (x[:3,2]<0).all() and (x[:3,2]>-.0005).all()
    assert x[3,2]==np.float32(.03)

    # A sampled box has independent velocities at its two faces.
    # This foil has less room than the optical offset.
    foil = bed.copy()
    foil[2],foil[5] = -.00001,.00001
    x[:3,2] = 0.
    rates = [np.array([[0.,0.,-.3],[0.,0.,.4]])]
    surface_module._wet_boundary(x,corners,flow,.1,np.array([0,0,0,-1]),[foil],None,rates)
    assert (x[:3,2]==0).all()
    np.testing.assert_allclose(flow[:3,2],.4)

    # A chord across a slight hollow must not leave an air wedge along
    # the shared edge. It has room to overlap this solid on both sides.
    front = [[u,-1.,z] for u,z in ((-1.,.1),(0.,0.),(1.,.1),(1.,-1.),(-1.,-1.))]
    points = np.array(front+[[u,1.,z] for u,y,z in front])
    triangles = [[0,1,4],[4,1,3],[1,2,3]]
    triangles += [[a+5,c+5,b+5] for a,b,c in triangles]
    for j in range(5):
        k = (j+1)%5
        triangles.extend([[j,j+5,k],[k,j+5,k+5]])
    receiver = mesh_frame(points[triangles]).ravel()
    x = np.array([[-.01,0.,.001],[.01,0.,.001],[.01,.01,.001]],"f")
    surface_module._wet_boundary(x,corners[:1],None,.1,np.zeros(3,"i"),[receiver],None)
    assert (x[:,2]<0).all() and (x[:,2]>-.0002).all()

check_wet_motion()


def check_departure():
    # A lifted layer can still be inside the artificial contour gap.
    # Its markers have cleared the floor and its release speed is real.
    xyz = np.indices((18,12,8)).reshape(3,-1).T*.05
    xyz[:,2] += .037
    water = np.column_stack((xyz,np.tile([1.,0.,0.,1.],(len(xyz),1))))
    bed = [([-1.,-1.,-1.],[3.,2.,0.])]
    (v,_,_,speed,_),_,_ = liquid._prepare(water,.1,None,4,3,None,bed)
    x,y,z = v.T
    centre = (.25<x)&(x<.6)&(.15<y)&(y<.4)&(z<.1)
    assert centre.any() and z[centre].min()>0
    np.testing.assert_allclose(speed[centre,2],1.)
    # Identical motion relative to the camera can be rest relative to
    # a translating slab. Keep its wet face in the shutter.
    motion = [np.array([[0.,0.,1.],[0.,0.,1.]])]
    (v,_,_,speed,_),_,_ = liquid._prepare(water,.1,None,4,3,None,bed,motion=motion)
    assert v[:,2].min()<0
    np.testing.assert_allclose(speed[:,2],1.)


def fit_pinned_quad(verts,face,target,tank,floor,above,box,limit,epsilon,owner):
    # Start the clipping tests with the first quad already pinned.
    # Some feet are buried in the second receiver, so no marker
    # could be visible there during contact selection.
    import ctypes
    owner.fill(-1)
    owner[:4] = 0
    proposal = verts.copy()
    proposal[:4,2] = floor[1,2]
    assert surface_module._kernels()["fit"](
        verts,len(verts),face,len(face),target,tank,floor,1,above,1,box,len(box),
        limit,epsilon,proposal,owner,ctypes.byref(ctypes.c_double()))


def check_owner():
    # A second receiver can displace a wet quad during clipping. Its
    # corners must no longer follow the original, buried floor.
    floor = np.array([[-2.,-2.,-1.],[2.,2.,0.]])
    above = np.array([[-2.,-2.,0.],[2.,2.,2.]])
    tank = np.array([[-2.]*3,[2.]*3])
    box = np.array([[0.,0.,-.45,1.,1.,.55,*np.eye(3).ravel(),0.]])
    verts = np.array([[-.3,-.3,.04],[.3,-.3,.04],[.3,.3,.04],[-.3,.3,.04]])
    face = np.array([[0,1,2,3]],"i")
    owner = np.empty(4,"i")
    fit_pinned_quad(verts,face,1.,tank,floor,above,box,0,0.,owner)
    assert (verts[:,2]>.09).all() and (owner!=0).all(),(verts,owner)
    # The next box pushes two of the four corners along the floor.
    # They are still wet even though another wall has moved them.
    box[0,:6] = .5,0.,0.,.5,1.,1.
    verts[:,2] = .01
    verts[1:3,0] = .1
    fit_pinned_quad(verts,face,1.,tank,floor,above,box,0,0.,owner)
    assert verts[:,0].max()<=1.e-12
    np.testing.assert_array_equal(owner,np.zeros(4,"i"))
    # Reconstructing centre and half extent can round the very same
    # plane inward. Returning to the slab by one ULP keeps its owner.
    floor[1,2] = above[0,2] = np.nextafter(.125,1.)
    verts[:,2] = .25
    fit_pinned_quad(verts,face,1.,tank,floor,above,np.empty(0),0,0.,owner)
    np.testing.assert_array_equal(owner,np.zeros(4,"i"))
    # A slide ending exactly at the rim has no unique support normal.
    # The box side must not acquire the floor's tangential velocity.
    floor[0,0] = above[0,0] = 0.
    floor[1,2] = above[0,2] = 0.
    box[0,1] = 1.
    verts[:] = [[.08,-.3,.01],[.16,-.3,.01],[.16,.3,.01],[.08,.3,.01]]
    fit_pinned_quad(verts,face,1.,tank,floor,above,box,0,0.,owner)
    np.testing.assert_allclose(verts[:,0],0.,atol=1.e-12)
    np.testing.assert_array_equal(owner,[-1,-1,-1,-1])


def check_packed_wall():
    xyz = np.indices((8,8,8)).reshape(3,-1).T*.05+[0,0,.025]
    a,b,c,d = [[x,y,0] for x,y in ((-1,-1),(3,-1),(3,2),(-1,2))]
    bed = mesh_frame([[a,b,c],[a,c,d]])
    arrays,_,_ = liquid._prepare(xyz,.1,None,4,3,None,[],bodies=bed.tolist())
    assert abs(arrays[0][:,2].min())<1.e-5


def check_contact_donor():
    # The support ball is open. A lifting marker exactly one pitch
    # above each foot leaves no donor, as does an empty neighbourhood.
    tank = np.array([[-2.]*3,[2.]*3])
    floor = np.array([[-2.,-2.,-1.],[2.,2.,0.]])
    above = np.array([[-2.,-2.,0.],[2.,2.,2.]])
    face = np.array([[0,1,2,3]],"i")
    owner = np.empty(4,"i")
    for height,speed,expected in ((1.,1.,-1),(1.01,0.,-1),(.99,0.,0),(.99,1.,-1)):
        p = np.array([[-.3,-.3,.1],[.3,-.3,.1],[.3,.3,.1],[-.3,.3,.1]])
        markers = p.copy()
        markers[:,2] = height
        flow = markers,np.tile([0.,0.,speed],(4,1)),np.zeros(3),1.,[0],None
        surface_module._fit_region(p,face,1.,tank,floor,above,np.empty(0),0,0.,1.,owner,flow)
        np.testing.assert_array_equal(owner,expected)
        np.testing.assert_allclose(p[:,2],0. if expected==0 else .1,atol=1.e-15)


def check_contact_indices():
    from unittest.mock import Mock,patch
    # Two disconnected pools per moving receiver. Reuse both poses
    # through all five batches, the optical boundary and the next pool.
    a,b,c,d = [[x,y,0.] for x,y in ((-1,-1),(1,-1),(1,1),(-1,1))]
    plate = np.array([[a,b,c],[a,c,d]])
    centers = np.arange(12)*4.
    bodies = [mesh_frame(plate+[x,0.,0.]) for x in centers]
    previous = [mesh_frame(plate+[x,0.,-.01]) for x in centers]
    samples = np.array([[x,y,.1,1.,0.,0.,0.] for x in centers for y in (-.6,.6)])
    kernels = surface_module._kernels()
    build,release = (Mock(wraps=kernels[key]) for key in ("support","release"))

    def batches(group,*args):
        assert len(group)==1
        x,y = group[0,:2]
        xyz = np.array([[x,y,0.],[x+.1,y,0.],[x,y+.1,0.]])
        owner = np.full(3,int(x/4),"i")
        for _ in range(5):
            np.testing.assert_allclose(args[-1](owner,xyz),.25)
            assert build.call_count-release.call_count<=2
        return xyz,np.array([[0,1,2]],"i"),owner

    with patch.object(surface_module,"_component",batches),patch.dict(kernels,support=build,release=release):
        for frame in (1,2):
            bulk,_,_ = liquid._prepare(samples,.1,None,4,3,None,[],bodies=np.vstack(bodies),
                                      body_motion=(previous,.04),gravity=0.)
            assert build.call_count==release.call_count==2*len(bodies)*frame,(build.call_count,release.call_count)
            np.testing.assert_allclose(bulk[3][:,2],.25)

    # The active pool can straddle two receivers. Alternating between
    # their shutter pairs must not reindex either on every batch.
    def bridge(group,*args):
        xyz = np.array([[0.,0.,0.],[4.,0.,0.],[0.,.1,0.]])
        owner = np.array([0,1,0],"i")
        for _ in range(5):
            np.testing.assert_allclose(args[-1](owner,xyz),.25)
        return xyz,np.array([[0,1,2]],"i"),owner

    build.reset_mock()
    release.reset_mock()
    with patch.object(surface_module,"_component",bridge),patch.dict(kernels,support=build,release=release):
        liquid._prepare(samples[:1],.1,None,4,3,None,[],bodies=np.vstack(bodies),
                        body_motion=(previous,.04),gravity=0.)
        assert build.call_count==release.call_count==4,(build.call_count,release.call_count)


def check_ripple():
    # One patch is lifting off a translating foil. The water farther
    # along the foil, and across its thin back, remains at rest on it.
    xyz = np.indices((32,14,7)).reshape(3,-1).T*.05
    xyz[:,2] += .037
    water = np.column_stack((xyz,np.tile([1.,0.,0.,.25],(len(xyz),1))))
    water[xyz[:,0]<.8,6] += 1.
    # Small outward drift in a sliding layer cannot clear the inset.
    water[xyz[:,0]>=.8,6] += .015
    lower = water.copy()
    lower[:,2] = -.002-xyz[:,2]
    lower[:,6] = .25
    foil = [([-1.,-1.,-.002],[3.,2.,0.])]
    rates = [np.array([[0.,0.,.25],[0.,0.,.25]])]
    (v,_,_,speed,_),_,_ = liquid._prepare(np.vstack((water,lower)),.1,None,4,3,None,foil,motion=rates)
    x,y,z = v.T
    strip = (.2<y)&(y<.45)&(z>-.001)&(z<.1)
    lifting = strip&(.25<x)&(x<.55)
    resting = strip&(1.<x)&(x<1.3)
    assert resting.any() and z[resting].max()<=0
    np.testing.assert_allclose(speed[resting,2],.25)
    assert lifting.any() and z[lifting].min()>0, z[lifting].min()
    np.testing.assert_allclose(speed[lifting,2],1.25)

    # Opposite ends of a rotating slab have opposite normal speeds.
    body = np.array([0.,0.,-.1,2.,1.,.1,*np.eye(3).ravel(),0.])
    old = body.copy()
    c,s = np.cos(.04),np.sin(.04)
    old[6:15] = [c,0.,-s,0.,1.,0.,s,0.,c]
    sample = surface_module._wall_speed([body],([old],.04),None,.1,0.)
    actual = sample(np.zeros(2,"i"),np.array([[-1.,0.,0.],[1.,0.,0.]]))
    np.testing.assert_allclose(actual,np.array([.1*(c-1)-s,.1*(c-1)+s])/.04)

    # Rounding a contact back into world space can put the start of
    # every visibility ray just inside a rotated receiver.
    c,s = np.cos(np.pi/12),np.sin(np.pi/12)
    axes = np.array([[c,0.,-s],[0.,1.,0.],[s,0.,c]])
    centre = np.array([20.,10.,7.])
    box = np.array([[*centre,4.,4.,.1,*axes.ravel(),0.]])
    local = np.array([[-.3,-.3,.1],[.3,-.3,.1],[.3,.3,.1],[-.3,.3,.1]])
    quad = np.array([[0,1,2,3]],"i")
    tank = np.array([[-50.]*3,[50.]*3])
    for gap in (.1,.11,.12):
        markers = centre+(local+[0.,0.,.37]) @ axes
        for speed,expected in ((1.,-1),(0.,0)):
            points = centre+(local+[0.,0.,gap]) @ axes
            flow = markers,np.tile(speed*axes[2],(4,1)),np.zeros(3),1.,[0],None
            owner = np.empty(4,"i")
            surface_module._fit_region(points,quad,1.,tank,[],tank,box,0,0.,1.,owner,flow)
            np.testing.assert_array_equal(owner,expected)


def check_retreating_wall():
    # At a corner both receivers face the quad. The nearer, sloping
    # plate retreats from the still water. The floor remains wet.
    tank = np.array([[-5.]*3,[5.]*3])
    floor = np.array([[-5.,-5.,-1.],[5.,5.,0.]])
    above = np.array([[-5.,-5.,0.],[5.,5.,5.]])
    a = np.deg2rad(80)
    c,s = np.cos(a),np.sin(a)
    axes = np.array([[c,0.,-s],[0.,1.,0.],[s,0.,c]])
    box = np.array([*(-axes[2]),2.,2.,1.,*axes.ravel(),0.])
    old = box.copy()
    old[:3] += .04*axes[2]
    bed = np.array([0.,0.,-.5,5.,5.,.5,*np.eye(3).ravel(),0.])
    speed = surface_module._wall_speed([bed,box],([bed,old],.04),None,1.,9.81)
    p = np.array([[.05,-.3,.16],[.08,-.3,.135],[.08,.3,.135],[.05,.3,.16]])
    markers = p+[.25,0.,.22]
    flow = markers,np.zeros((4,3)),np.zeros(3),1.,[0,1],speed
    face = np.array([[0,1,2,3]],"i")
    owner = np.empty(4,"i")
    surface_module._fit_region(p,face,1.,tank,floor,above,box[None],0,0.,1.,owner,flow)
    np.testing.assert_array_equal(owner,[0,0,0,0])

    # At the exact edge of a box, the body ID alone cannot tell the
    # shutter whether to use the side or the top normal.
    p[:] = [[-.2,-.3,.05],[0.,-.3,.05],[0.,.3,.05],[-.2,.3,.05]]
    floor[1,0] = 0.
    flow = p.copy(),np.zeros_like(p),np.zeros(3),1.,[0],None
    surface_module._fit_region(p,face,1.,tank,floor,above,np.empty(0),0,0.,1.,owner,flow)
    np.testing.assert_array_equal(owner,[-1,-1,-1,-1])


def check_overlapping_receivers():
    # Linked copies of the same floor can all be candidates. Visit
    # them in bounded batches and retain the last receiver on a tie.
    cells = 4096
    floor = np.array([0.,0.,-.5,2.,2.,.5,*np.eye(3).ravel(),0.])
    walls = np.tile(floor,(20,1))
    p = np.tile([[-.3,-.3,.05],[.3,-.3,.05],[.3,.3,.05],[-.3,.3,.05]],(cells,1))
    quads = np.arange(len(p),dtype="i").reshape(-1,4)
    tank = np.array([[-3.]*3,[3.]*3])
    owner = np.empty(len(p),"i")
    batches = []
    def rates(ids,xyz):
        batches.append(len(ids))
        return 0.

    flow = np.array([[0.,0.,.25]]),np.zeros((1,3)),np.zeros(3),1.,range(len(walls)),rates
    surface_module._fit_region(p,quads,1.,tank,[],tank,walls,0,0.,1.,owner,flow)
    assert sum(batches)==len(p)*len(walls) and len(batches)>1,batches
    np.testing.assert_array_equal(owner,len(walls)-1)


def check_rollback():
    # A sloping box obstructs a volume correction near the floor.
    # The third trial returns the second surface, including its pins.
    tank = np.array([[-3.]*3,[3.]*3])
    floor = np.array([[-3.,-3.,-1.],[3.,3.,0.]])
    above = np.array([[-3.,-3.,0.],[3.,3.,3.]])
    face = np.array([[0,1,2,3],[7,6,5,4],[0,4,5,1],[1,5,6,2],[2,6,7,3],[3,7,4,0]],"i")
    c,s = np.cos(np.pi/12),np.sin(np.pi/12)
    box = np.array([[0.,.5,-.1,.6,.2,.4,c,0.,s,0.,1.,0.,-s,0.,c,0.]])
    def trial(limit):
        verts = np.array([[-.5,-.5,.05],[.5,-.5,.05],[.5,.5,.05],[-.5,.5,.05],
                          [-.276,-.420,.056],[.798,-.350,.559],[.268,.201,.307],[-.821,.824,.256]])
        owner = np.empty(8,"i")
        fit_pinned_quad(verts,face,.25,tank,floor,above,box,limit,1.e-12,owner)
        return verts,owner

    accepted,pins = trial(2)
    assert pins[0]==0
    restored,owners = trial(3)
    np.testing.assert_array_equal(restored,accepted)
    np.testing.assert_array_equal(owners,pins)


check_contact_donor()
check_contact_indices()
check_ripple()
check_retreating_wall()
check_overlapping_receivers()
check_rollback()
check_departure()
check_owner()
check_packed_wall()


def tank_cycle():
    import bmesh
    # Eight layers enter a 20 × 16 cm open tank, then drain.
    # The first and last occupied frames have just 5 mm of clearance.
    h = .02
    corners = h*np.array([[x,y,z] for z in (0,10) for y in (-4,4) for x in (-5,5)])
    triangles = []
    for a,b,c,d in [(0,1,3,2),(0,4,5,1),(1,5,7,3),(3,7,6,2),(2,6,4,0)]:
        triangles.extend([[a,b,c],[c,d,a]])
    tank = mesh_frame(corners[triangles])
    for depth in [*range(9),*range(7,-1,-1)]:
        points = (np.indices((20,16,depth)).reshape(3,-1).T+[-9.5,-7.5,.5])*(h/2)
        markers = len(points)*(h/2)**3
        water = np.column_stack((points,np.ones(len(points)),np.zeros_like(points)))
        bounds = h*np.array([[-5,-4,0],[5,4,10]])
        mesh = liquid._mesh(*liquid._prepare(water,h,None,4,3,bounds,[],bodies=tank))
        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            volume = bm.calc_volume(signed=True)
        finally:
            bm.free()
            bpy.data.meshes.remove(mesh)
        assert abs(volume-markers)<=.01*markers,(depth,volume,markers)


def in_plane_paddle():
    a,b,c,d = [-.1,-.05,0.],[.1,-.05,0.],[.1,.05,0.],[-.1,.05,0.]
    blade = [[a,b,c],[a,c,d]]
    old = mesh_frame(blade).ravel()
    now = mesh_frame(blade,np.deg2rad(10.)).ravel()
    p = np.array([[.08,.055,.002]])
    _,_,bottom,_ = liquid._cloud_limits(p,None,[],bodies=[now],velocity=np.zeros_like(p),body_motion=([old],1/24))
    np.testing.assert_allclose(bottom[0,2],0.,atol=1.e-10)

    # A local mesh animation cancels the pose rotation. Only the
    # translation of the plane remains in world space.
    c = np.sqrt(.5)
    axes = np.array([[c,0.,-c],[0.,1.,0.],[c,0.,c]])
    now = mesh_frame(blade @ axes.T).ravel()
    now[6:15] = axes.ravel()
    now[2] = .001
    _,_,speed = liquid._support_plane(np.array([[.08,0.,.002]]),now,old,1/24)
    np.testing.assert_allclose(speed,.024,atol=1.e-10)


tank_cycle()
in_plane_paddle()


def turning_blade():
    # Closed 200 x 100 x 10 mm blade. Its positive X tip turns down
    # five degrees per frame about Y, passing through horizontal.
    corners = np.array([[x,y,z] for z in (-.005,.005) for y in (-.05,.05) for x in (-.1,.1)])
    triangles = []
    for a,b,c,d in [(0,2,3,1),(4,5,7,6),(0,1,5,4),(2,6,7,3),(1,3,7,5),(0,4,6,2)]:
        triangles.extend([[a,b,c],[a,c,d]])
    blade = mesh_frame(corners[triangles]).ravel()
    step = np.pi/36
    def pose(angle):
        body = blade.copy()
        c,s = np.cos(angle),np.sin(angle)
        body[6:15] = [c,0.,s,0.,1.,0.,-s,0.,c]
        return body

    points = np.array([[.08,0.,.007],[.08,0.,-.007],[.102,0.,.003],[.102,0.,0.],[.102,0.,-.003]])
    old = pose(step)
    now = pose(0.)
    _,_,bottom,_ = liquid._cloud_limits(points[:1],None,[],bodies=[now],
        velocity=np.zeros((1,3)),body_motion=([old],1/24))
    np.testing.assert_allclose(bottom[0,2],-.168,atol=.0005)

    # Angular speed is 24*pi/36 rad/s about +Y. At (x,y,z) the
    # rigid velocity is omega*(z,0,-x) in the current blade frame.
    # The upper and lower faces have opposite outward normals.
    expected = 24*step*np.array([-.08,.08,.003,0.,-.003])
    for i in range(72):
        now = pose(-i*step)
        xyz = points @ now[6:15].reshape(3,3)
        _,_,speed = liquid._support_plane(xyz,now,old,1/24)
        np.testing.assert_allclose(speed,expected,atol=1.e-10)
        old = now

    # The parent pivot is 200 mm below the blade. At horizontal the
    # origin moves sideways, with no vertical speed from its arc.
    angle = np.pi/12
    old,now = pose(angle),pose(0.)
    for body in (old,now):
        body[:3] = .2*body[12:15]
    xyz = np.array([[.01,0.,.207]])
    _,_,speed = liquid._support_plane(xyz,now,old,1/24)
    np.testing.assert_allclose(speed,-24*angle*.01,atol=1.e-10)


turning_blade()


def rotating_paddle():
    def pose(a):
        plate = plates(0.)
        c,s = np.cos(a),np.sin(a)
        plate[0,6:15] = [c,0.,s,0.,1.,0.,-s,0.,c]
        return plate.ravel()
    xyz = np.array([[.1,0.,0.]])
    body,old = pose(.04),pose(-.04)
    _,_,speed = liquid._support_plane(xyz,body,old,.01)
    np.testing.assert_allclose(speed,-.8,atol=.002)


def distant_receiver():
    from unittest.mock import Mock,patch
    grid = np.ones((3,3,3),'f')
    kernels = surface_module._kernels()
    cut = Mock(wraps=kernels["cut_mesh"])
    with patch.dict(kernels,cut_mesh=cut):
        surface_module._cut_body(grid,plates(40.).ravel(),np.zeros(3))
    assert not cut.called and grid.all()


rim_bulk()
tilted_drops()
rotating_paddle()
distant_receiver()


def disk_mesh(radius,depth,z=0.):
    ring = np.arange(16)*np.pi/8
    top = np.column_stack((radius*np.cos(ring),radius*np.sin(ring),np.full(16,depth)))
    bottom = top*[1,1,-1]
    faces = []
    for i in range(16):
        a,b,c,d = top[i-1],top[i],bottom[i],bottom[i-1]
        faces.extend(([[0,0,depth],a,b],[[0,0,-depth],c,d],[a,d,b],[b,d,c]))
    class Disk:
        def collider_instances(self,tick):
            return [([0,0,z],[0,0,0,1],[1,1,1],memoryview(np.asarray(faces)),None)]
    return surface_module.collider_frames(Disk(),0)[1][0]


def check_dense_fit():
    # A removed entry must not shuffle the next breadth-first frontier.
    # The last point is bulk and only reachable from the second frontier.
    x = [.01,.41,.82,.23,.27,2.,1.17]
    xyz = np.zeros((len(x),3))
    xyz[:,0] = x
    roots = np.arange(len(x)-1,dtype="i")
    micro = np.arange(len(x))<len(roots)
    order,ends = surface_module._drop_components(xyz,np.full(len(x),.21),micro,roots,[],np.empty((0,16)))
    np.testing.assert_array_equal(order,[0,1,3,4,2,5])
    np.testing.assert_array_equal(ends,[-5,0,0,0,0,6])

    # Both faces of a thin closed disk share stencil nodes. A wall can
    # obscure some donors while other rays from the same node miss it.
    cut = disk_mesh(.5,.015).reshape(-1,16)
    donors = np.array([[0.,0.,-.05,1.,-1.,0.,0.],[0.,0.,.05,1.,1.,0.,0.]])
    air = donors[:,:4].copy()
    air[:,3] = [-1.,-2.]
    points = np.array([[0.,0.,-.05],[0.,0.,.05],[.6,0.,.05],[.6,0.,-.05]])
    speed = surface_module.surface_velocity(donors,points,1.,cut)
    depth = surface_module.coverage(air,points,1.,cut)
    np.testing.assert_array_equal(speed[:2,0],[-1.,1.])
    assert depth[1]==2*depth[0] and depth[0]>0
    repeated = np.tile(points,(1025,1))
    np.testing.assert_array_equal(surface_module.surface_velocity(donors,repeated,1.,cut),np.tile(speed,(1025,1)))
    np.testing.assert_array_equal(surface_module.coverage(air,repeated,1.,cut),np.tile(depth,1025))

    # A ray can pass the tolerant edge tests just beyond a very thin
    # triangle. Both triangles belong to the same contact tree leaf.
    blade = np.zeros((3,16))
    blade[0,3:6] = 4
    blade[0,6:15] = np.eye(3).ravel()
    blade[0,15] = -2
    blade[1,6:15] = np.array([0.,0.,0.,2.,0.,0.,1.,1.e-14,0.])/4
    blade[2,6:15] = np.array([3.,0.,0.,3.,1.,0.,3.,0.,1.])/4
    donor = np.array([[2.4,0.,-.025,-1.]])
    sample = np.array([[2.4,0.,.025]])
    assert surface_module.coverage(donor,sample,.1,blade)[0]==0


check_dense_fit()


def check_rounded_contact():
    # Both endpoints project to zero. The first leaf ends just short
    # of zero, while the second leaf's bounds contain the query.
    faces = [
        [[-1,0,0],[-2.**-56,0,0],[-1,1,0]],
        [[0,0,-1],[0,0,-2.**-55],[0,1,-1]],
    ]
    faces.extend([[x,0,0],[x,1,0],[x,0,1]] for x in (-4,-3,3,4))
    body = np.zeros((1+len(faces),16))
    body[0,3:6] = 4
    body[0,6:15] = np.eye(3).ravel()
    body[0,15] = -len(faces)
    body[1:,6:15] = np.asarray(faces).reshape(-1,9)/4
    normal,gap,_ = surface_module.mesh_support(np.zeros((1,3)),body)
    assert gap[0]==0
    np.testing.assert_array_equal(normal[0],[0,0,1])


check_rounded_contact()


def grazing_exit():
    # A tilted drum in a full raster. A grazing exit at its rim must
    # stay inside the pool even with 0.06 cell of rounding clearance.
    drum = disk_mesh(2.5,.226).ravel()
    drum[:3] = [-.46,.199,-.116]
    u,v = np.cos(.831),np.sin(.831)
    c,d = np.cos(1.464),np.sin(1.464)
    drum[6:15] = [u*c,u*d,v,-d,c,0.,-v*c,-v*d,u]
    drum[19] = .06
    grid = np.ones((9,9,9),'f')
    origin = np.full(3,-4)
    raster = surface_module._Raster(grid.shape,[(grid,origin,(0,)*3,grid.shape)])
    with surface_module.mesh_queries() as support:
        owned = np.array([origin,origin+9],dtype='<i4')
        surface_module._cut_body(grid,drum,origin,owned=owned,support=support)
        raster.meshes = [support.index(drum)]
        (vertices,_,_),_ = surface_module._contour(raster,.5)
    assert abs(vertices).max()<=4.5,abs(vertices).max()


grazing_exit()


# A filled raster should need no array proportional to its occupied volume.
def mesh_memory():
    import tracemalloc
    tank = disk_mesh(64.,40.,32.)
    # Reverse the inner skin of the drum to leave a hollow centre.
    inner = tank[1:].copy()
    inner[:,6:15] = (.9*inner[:,6:15].reshape(-1,3,3)[:,::-1]).reshape(-1,9)
    tank = np.vstack((tank,inner))
    tank[0,15] = 1-len(tank)
    grid = np.ones((64,64,64),'f')
    tracemalloc.start()
    try:
        surface_module._cut_body(grid,tank.ravel(),np.array([-32,-32,0]))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert grid.all()
    assert peak<2**21,peak


def mesh_disk():
    disk = disk_mesh(5.,.02,.5)
    grid = np.ones((13,13,4),'f')
    surface_module._cut_body(grid,disk.ravel(),np.array([-6,-6,-1]))
    assert not grid[6,6,1:3].any(),grid[6,6]
    assert grid[1,1].all()
    drops = np.array([[0,0,.25],[0,0,.75]])
    assert len(list(surface_module._sheet_regions(drops,disk,1.)))==2
    # A pair beyond the polygon, but still inside its bounding box.
    assert len(list(surface_module._sheet_regions(drops+[4,4,0],disk,1.)))==1
    # Halfway between raster planes. Check the reconstructed faces too.
    disk = disk_mesh(.5,.0001,.005)
    pool = (np.indices((6,6,6)).reshape(3,-1).T-2.5)*.015+[0,0,.005]
    vertices,faces = surface_module.surface(pool,.03,bodies=disk)
    dz = vertices[:,2]-.005
    assert dz.min()<0<dz.max()
    assert np.all((dz[faces].min(1)>=.0001-1.e-7)|(dz[faces].max(1)<=-.0001+1.e-7))


def submerged_receivers():
    # A disk inside a connected pool crosses links with a wet sample
    # at each end. Keep both internal faces and the path around its rim.
    pool = np.indices((13,13,13)).reshape(3,-1).T.astype(float)-6
    def reconstruct(body):
        vertices,faces = surface_module.surface(pool,3.,smoothing=0,bodies=body)
        edges = np.sort(np.vstack([faces[:,[i-1,i]] for i in range(3)]),axis=1)
        _,count = np.unique(edges,axis=0,return_counts=True)
        assert len(count) and (count==2).all()
        return vertices,faces

    # Staggered ends of a narrow strip. Two arcs cross the same
    # square, then meet around the rim in both adjacent cells.
    class Strip:
        def collider_instances(self,tick):
            triangles = []
            rows = [(-2,6),(0,1.25),(1,1.25),(3,6)]
            for (y,r),(z,t) in zip(rows,rows[1:]):
                a,b = ([.9-1.8*y+x,y,0.] for x in (-r,r))
                c,d = ([.9-1.8*z+x,z,0.] for x in (t,-t))
                triangles.extend([[a,b,c],[c,d,a]])
            return [([0,0,.5],[0,0,0,1],[1,1,1],memoryview(np.asarray(triangles)),None)]
    reconstruct(surface_module.collider_frames(Strip(),0)[1][0])
    for phase in (0.,.5):
        vertices,faces = reconstruct(disk_mesh(4.,.02,phase))
        z = vertices[:,2]-phase
        inner = (np.linalg.norm(vertices[:,:2],axis=1)<3.) & (abs(z)<1.)
        assert (z[inner]<0).any() and (z[inner]>0).any()
        heights = z[faces[inner[faces].all(1)]]
        assert len(heights) and ((heights.min(1)>=.01999)|(heights.max(1)<=-.01999)).all()
    near = np.array([[.45,0.,-.125],[.45,0.,.125]])
    assert len(list(surface_module._sheet_regions(near,plates(0.,edge=.5),1.)))==1


submerged_receivers()


def mesh_rim():
    plate = np.zeros((3,16))
    plate[0] = np.r_[[-1.,0.,0.],[1.,1.,.001],np.eye(3).ravel(),-2.]
    plate[1:,6:15] = [[-1,-1,0,1,-1,0,1,1,0],[-1,-1,0,1,1,0,-1,1,0]]
    plate[1:,15] = -1
    face = np.array([[-1.,-.2,.1],[1.,-.2,-.05],[-1.,.2,.1],[-1.5,0,.2]])
    # Both edges cross z=0 at x=1/3, beyond the rim at x=0.
    original = face.copy()
    tank = np.array([[-20.]*3,[20.]*3])
    surface_module._fit_region(face,np.array([[0,1,2,3]],"<i4"),1.,tank,np.empty(0),
                               tank,plate,0,0.,3.,np.empty(4,"i"))
    np.testing.assert_array_equal(face,original)
    face[1,0] = .25
    surface_module._fit_region(face,np.array([[0,1,2,3]],"<i4"),1.,tank,np.empty(0),
                               tank,plate,0,0.,3.,np.empty(4,"i"))
    assert face[:,2].min()>=-1.e-12


def mesh_spin():
    old = disk_mesh(.01,.1).ravel()
    rotor = old.copy()
    rotor[6:15] = [0.,1.,0.,-1.,0.,0.,0.,0.,1.]
    xyz = np.array([[.014,0.,0.],[-.014,0.,0.]])
    render = bpy.context.scene.render
    render.fps = 24
    render.fps_base = render.motion_blur_shutter = 1.
    render.motion_blur_position = "CENTER"
    lo,hi,geometry = liquid._volume_limits(xyz,None,[],None,[rotor],([old],1/24))
    v = liquid._plume_velocity(xyz,np.zeros_like(xyz),.001,(lo+.002,hi-.002),render,xyz,np.zeros(3),geometry)
    np.testing.assert_allclose(v,0.,atol=1.e-10)
    # A point off the facet midpoint has tangential material
    # travel even when the rotated polygon occupies the same space.
    a = np.pi/16
    normal = np.array([[np.cos(a),np.sin(a),0.]])
    point = .014*normal+.0015*np.array([[-np.sin(a),np.cos(a),0.]])
    _,_,speed = liquid._support_plane(point,rotor,old,1/24)
    np.testing.assert_allclose(speed,0.,atol=1.e-10)
    # A translation of the same shaft really does sweep the wall.
    old[0] = -.001
    _,_,low,high = liquid._cloud_limits(xyz,None,[],bodies=[rotor],velocity=np.zeros_like(xyz),
                                        body_motion=([old],1/24))
    np.testing.assert_allclose([low[0,0],high[1,0]],.024,atol=1.e-10)


mesh_memory()
mesh_disk()
mesh_rim()
mesh_spin()


# An oblique gate advances beside the tank wall. X is already bounded
# by the tank. The plume must clear the full swept distance along Y.
def check_plume_corner(drift,sliding=False):
    render = bpy.context.scene.render
    render.fps = 24
    render.fps_base = render.motion_blur_shutter = 1.
    render.motion_blur_position = "CENTER"
    n = np.array([.8,.6,0.])
    gate = np.r_[-(.1+.0042)*n,[.1,1.,1.],n,[-.6,.8,0.,0.,0.,1.],0.]
    previous = gate.copy()
    previous[:3] -= drift/24
    xyz = np.zeros((1,3))
    tank = ([-.0029,-1.,-1.],[1.,1.,1.])
    gates,old = [gate],[previous]
    if sliding:
        # Same boundary on a second wall sliding along itself.
        side = np.r_[[-.1029,0.,0.,.1,1.,1.],np.eye(3).ravel(),0.]
        gates.insert(0,side)
        old.insert(0,side.copy())
        old[0][1] += .01
    lo,hi,geometry = liquid._volume_limits(xyz,None if sliding else tank,[],None,gates,(old,1/24))
    v = liquid._plume_velocity(xyz,np.zeros_like(xyz),.001,(lo+.002,hi-.002),render,xyz,np.zeros(3),geometry)
    for t in (-1/48,1/48):
        # Check all the active nodes plus the two-pitch cubic support.
        first = np.maximum(-.001,(np.floor((lo+.002)/.001)+1)*.001)
        edge = first[0]-.002+t*v[0]
        assert edge[0]>=tank[0][0]
        assert edge @ n >= -.0042+t*(drift @ n), (edge,v)


check_plume_corner(np.array([0.,.8,0.]))
check_plume_corner(np.array([0.,.8,0.]),sliding=True)
for sign in (-1.,1.):
    check_plume_corner(sign*np.array([.6,-.8,0.]))


# Two oblique faces move together. Their joint constraint permits
# vertical motion. Freezing the first normal's X and Y components
# independently prevents the second face from carrying the packet.
def check_plume_wedge():
    render = bpy.context.scene.render
    render.fps = 24
    render.fps_base = render.motion_blur_shutter = 1.
    render.motion_blur_position = "CENTER"
    drift = np.array([0.,.8,0.])
    gates = []
    for sign in (1.,-1.):
        n = np.array([sign*.8,.6,0.])
        gates.append(np.r_[-(.1+.004)*n,[.1,1.,1.],n,[-.6,n[0],0.,0.,0.,1.],0.])
    xyz = np.zeros((1,3))
    for pair in (gates,gates[::-1]):
        old = np.array(pair)
        old[:,:3] -= drift/24
        lo,hi,geometry = liquid._volume_limits(xyz,None,[],None,pair,(old,1/24))
        v = liquid._plume_velocity(xyz,np.array([[0.,0.,.25]]),.001,
                                   (lo+.002,hi-.002),render,xyz,np.zeros(3),geometry)
        stored = v[0].astype(np.float32).astype(float)
        assert stored[2]==.25
        for gate in gates:
            n = gate[6:9]
            for t in (-1/48,1/48):
                assert .004-.002*abs(n).sum()+t*((stored-drift) @ n)>=0, (stored,n,t)


check_plume_wedge()


tiny = surface(np.array([[1/60]*3+[.008]]),.1)
assert len(tiny.polygons)
mixed = surface(np.array([[0.,0.,0.,1.],[1.,1.,1.,1e-6]]),.1)
assert len(mixed.polygons)>8
for weight in (1e-6,.05,.8):
    pair = surface(np.array([[1/60]*3+[weight],[1/60+.001,1/60,1/60,weight]]),.1)
    assert len(pair.polygons)>0
# The first two merge and their larger radius reaches the third.
cluster = surface(np.array([[0.,0.,0.,.001]]*2+[[.0096,0.,0.,.001]]),.1)
assert len(cluster.polygons)==8
coincident = surface(np.array([[1/60]*3+[1e-6]]*2),.1)
bm = bmesh.new()
bm.from_mesh(coincident)
assert abs(bm.calc_volume(signed=True)/(.05**3*2e-6)-1)<.001
bm.free()


# Disconnected droplets must not allocate a grid across empty space.
reconstruct=surface_module.surface
foam = np.array([[0., 0., 0., -.005], [40., 40., 40., -.005]])
np.testing.assert_allclose(liquid._coverage(foam, np.array([[0.,0.,0.], [20.,20.,20.], [40.,40.,40.]]), .1),
                           [.5, 0., .5])

def check_parts(v,t,pieces):
    linked=[set() for _ in v]
    for face in t:
        for i in face:
            linked[i].update(face)
    remaining=set(range(len(v)))
    count=0
    while remaining:
        count+=1
        group=[remaining.pop()]
        for i in group:
            for j in linked[i]:
                if j in remaining:
                    remaining.remove(j)
                    group.append(j)
    assert count==pieces,(count,pieces)

# A plate thinner than the drop diameter separates the motion as
# well as the visible surfaces of two bulk samples.
slit=[([.0012,-1,-1],[.0016,1,1])]
pair=np.array([[0.,0.,0.,1.,1.,2.,3.,0.],[.0028,.0028,0.,1.,-1.,2.,3.,0.]])
skin,packet,_=liquid._prepare(pair,.007,None,4,3,None,slit)
assert packet is None
check_parts(*skin[:2],2)
assert not ((skin[0][:,0]>.0012)&(skin[0][:,0]<.0016)).any()
np.testing.assert_allclose(skin[3][:,0],np.where(skin[0][:,0]<.0014,1.,-1.))

# A one-marker lobe just over one pressure spacing beyond a flat pool must
# not leave a second glass surface. Preserve the combined volume.
pool_samples=np.array([[x*.05,y*.05,z*.05,1.] for x in range(-4,5)
                       for y in range(-4,5) for z in range(-3,1)]+[[0,0,.11,1.]])
vertices,faces=reconstruct(pool_samples,.1,smoothing=2)
assert vertices[:,2].max()<.08
a,b,c=vertices[faces].astype(float).transpose(1,0,2)
assert abs(np.sum(a*np.cross(b,c))/6/(.05**3*len(pool_samples))-1)<.003
traces=pool_samples.copy()
traces[-1,2:]=[.08,.005]
vertices,faces=reconstruct(traces,.1,smoothing=2)
assert vertices[:,2].max()<.08
train=np.array([[0.,0.,0.,1.]]*8+[[.099*i,0.,0.,.5] for i in range(1,101)])
vertices,faces=reconstruct(train,.1,smoothing=2)
assert vertices[:,0].max()>9.89
# A full cell concentrated at one node has just 27 positive samples
# after one smoothing pass, even on a 4x4x4 raster.
compact=np.repeat([[0.,0.,0.,1.]],8,axis=0)
assert len(reconstruct(compact,.1,smoothing=1,samples=4)[1])
# The radius of this isolated marker rounds just below a raster
# half-diagonal in half precision. Its volume resolves in the bulk.
border = np.array([[0,0,0,.0013933181762695312]],np.float16)
assert len(reconstruct(border,.1,samples=25)[1])>8
class Plate:
    def collider_instances(self, tick):
        q = np.float32(np.sqrt(.5))
        yield (1,2,3), (0,0,q,q), (-2,1,1), (5,.01,.25), None
lo,hi=surface_module.box_colliders(Plate(),0)[0]
np.testing.assert_allclose(lo,[.99,-8,2.75])
np.testing.assert_allclose(hi,[1.01,12,3.25])
receiver = object()
class ReceiverAssets:
    def collider_instances(self,tick,*,columns):
        assert columns is receiver and tick == 3
        return Plate().collider_instances(tick)
np.testing.assert_allclose(surface_module.box_colliders(receiver,3,assets=ReceiverAssets()),[(lo,hi)])

# Rotated cargo, including a non-Z cylinder with different radial
# scales. Check chords as well as vertices and use the collider service's
# larger radial scale. Work at two poses from the same asset.
class Cargo:
    def collider_instances(self,tick):
        angle = .31+.12*tick
        q = (0.,0.,np.sin(angle),np.cos(angle))
        yield (0,0,0),q,(1.,1.,1.),(.08,.12,.12),None
        yield (.4,0,0),q,(1.,-1.,2.),(.04,.13),0


for tick in (0,1):
    boxes,drums = surface_module.collider_frames(Cargo(),tick)
    assert not surface_module.aligned_cuts(boxes)
    np.testing.assert_allclose(drums[0][1],[.08,.08,.13])
    bodies = surface_module.body_cuts(boxes,drums)
    markers = []
    for frame in (boxes[0],drums[0]):
        # Marker centres lie just outside the hull. The contour extends
        # across it before projection.
        local = np.mgrid[0:3,0:9,0:9].reshape(3,-1).T*.014+[.081,-.056,-.056]
        markers.extend(frame[0]+local @ frame[2:])
    vertices,faces = reconstruct(np.array(markers),.028,bodies=bodies)
    a,b,c = vertices[faces].astype(float).transpose(1,0,2)
    np.testing.assert_allclose(np.sum(a*np.cross(b,c))/6,len(markers)*.014**3,rtol=.003)
    probes = np.vstack((vertices,(a+b)/2,(b+c)/2,(a+c)/2,(a+b+c)/3))
    for frame in (boxes[0],drums[0]):
        local = (probes-frame[0]) @ frame[2:].T
        if frame is boxes[0]:
            distance = (abs(local)-frame[1]).max(1)
        else:
            distance = np.maximum(np.hypot(*local[:,:2].T)-.08,abs(local[:,2])-.13)
        assert -1.e-7 <= distance.min() < .0001, distance.min()
    # One unresolved drop. Translating its centre retains every vertex.
    drop = drums[0][0]+.081*drums[0][2]
    vertices,faces = reconstruct(np.array([[*drop,.008]]),.05,bodies=bodies)
    assert len(faces)==8
    assert ((vertices-drums[0][0]) @ drums[0][2]).min()>=.08-1.e-7

# The floor blocks the nearest tangent and the caps lie outside
# the domain. A whole drop still fits beside the horizontal drum.
drum=np.array([[0,0,.115],[.1,.1,.5],[1,0,0],[0,0,1],[0,1,0]])
# Exposing the caps must not move a drop to the far end of the drum.
for span,length in ((.2,.5),(1.,.5),(1.,.05)):
    drum[1,2]=length
    drop=np.array([[0.,0.,.01]])
    surface_module._project(drop,np.array([[-.5,-span,0],[.5,span,1]]),[],
                            np.array([.01]),surface_module.body_cuts([],[drum]))
    assert np.linalg.norm(drop[0,[0,2]]-drum[0,[0,2]])>=.11-1.e-9
    assert drop[0,2]>=.01
    assert np.linalg.norm(drop[0,:2])<.034
# A tilted foil spans the pool between raster nodes. Vertex motion
# alone cannot create the internal faces on both sides of the wall.
c=np.sqrt(.5)
rotation=np.array([[c,c,0],[-c,c,0],[0,0,1.]])
origin=np.array([.005,0,0])
foil=np.vstack((origin,[.0001,.5,.5],rotation))
pool=(np.indices((10,10,10)).reshape(3,-1).T-4.5)*.015
foil_vertices,t=reconstruct(pool @ rotation+origin,.03,bodies=surface_module.body_cuts([foil],[]))
side=(foil_vertices-origin) @ rotation[0]
assert side.min()<0<side.max()
assert np.all((side[t].min(1)>=.0001-1.e-7)|(side[t].max(1)<=-.0001+1.e-7))
# The opposing streams must remain distinct in the shutter as well.
streams=np.column_stack((pool @ rotation+origin,np.ones(len(pool)),np.zeros((len(pool),2)),np.sign(pool[:,0])))
vertices,_,flow,_=surface_module.surface_frame(streams,.03,4,3,None,(),surface_module.body_cuts([foil],[]))
expected=np.sign((vertices-origin) @ rotation[0])
np.testing.assert_allclose(flow[:,2],expected,atol=1.e-6)
# The short arm of a T-junction spans one side only. The separator
# can appear first or last in the collider stream.
k=np.sqrt(.5)
axes=np.array([[k,k,0],[-k,k,0],[0,0,1.]])
bars=[np.vstack((p @ axes,size,axes)) for p,size in
      (([0.,-.04,0.],[.0001,.04,.5]),([0.,0.,0.],[.5,.0001,.5]))]
donors=np.array([[-.004,-.004,0,1,-1,0,0],[.004,-.004,0,1,1,0,0],[.004,.004,0,1,0,0,0]])
donors[:,:3]=donors[:,:3] @ axes
for order in (bars,bars[::-1]):
    cuts=surface_module.body_cuts(order,[])
    assert [len(g) for g,_ in surface_module._sheet_regions(donors,cuts,.03)]==[1,1,1]
    forecast=surface_module.surface_velocity(donors,donors[:,:3],.03,cuts)
    np.testing.assert_allclose(forecast[:,0],donors[:,4])
k=np.sqrt(.5)
axes=np.array([[k,k,0],[-k,k,0],[0,0,1.]])
# The side of a long shaft hides opposing donors. The two points
# above the end cap still share velocity through their overlapping hats.
h=.01
axle=surface_module.body_cuts([],[np.array([[0.,0.,0.],[.2*h,.2*h,8*h],*np.eye(3)])])
flow=np.array([[-.45*h,0,0,1.,0,-1.,0],[.45*h,0,0,1.,0,1.,0]])
result=surface_module.surface_velocity(flow,flow[:,:3],h,axle)
np.testing.assert_allclose(result[:,1],flow[:,5],atol=1.e-6)
flow[:,2]=9*h
np.testing.assert_allclose(surface_module.surface_velocity(flow,flow[:,:3],h,axle),
                           surface_module.surface_velocity(flow,flow[:,:3],h),atol=1.e-6)
# This stack is deliberately ordered so only the longest divider
# applies on the first pass. Each split exposes the next divider.
n=64
verts=(np.arange(n)[:,None]*np.array([.002,.001,0])) @ axes
screens=surface_module.body_cuts([np.vstack((np.array([(i-.5)*.002,0.,0.]) @ axes,
                                           [.0001,(i+.25)*.001,.2],axes))
                                 for i in range(1,n)],[])
states=np.ones((n,7))
states[:,:3],states[:,5]=verts,np.arange(n)
vel=surface_module.surface_velocity(states,verts,.01,screens)
np.testing.assert_allclose(vel[:,1],states[:,5],atol=1.e-5)
# One triangle rests on a thin plate. The other would move the
# shared diagonal to the opposite side if clipped independently.
domain = np.array([[-1.]*3,[1.]*3])
quad = np.array([[0,1,2,3]],"<i4")
verts = .0001*np.array([[1.,-1.,-1.],[5.,1.,-1.],[1.,1.,1.],[-5.,-1.,1.]])
cut = np.array([[0.,0.,0.,.0001,.5,.5,*np.eye(3).ravel(),0.]])
surface_module._fit_region(verts,quad,.0001**3,domain,np.empty(0),domain,cut,0,0.,3.,np.empty(4,"i"))
assert verts[:,0].min()>=.0001-1.e-12 or verts[:,0].max()<=-.0001+1.e-12,verts
# A contour may already follow a corner. Each half is clear on
# its own normal, so forcing a single exterior plane would flatten it.
cut[0,3:6] = .0001
verts = .0001*np.array([[2.,2.,-1.],[2.,-2.,0.],[2.,2.,1.],[-2.,2.,0.]])
before = verts.copy()
surface_module._fit_region(verts,quad,.0001**3,domain,np.empty(0),domain,cut,0,0.,3.,np.empty(4,"i"))
np.testing.assert_array_equal(verts,before)
# A disk only 1% of a voxel thick lies on a sample plane. Clearing
# both neighbouring raster planes used to delete the entire trace.
pitch=1/64
units=np.array([[0.,0.,-.25],[0.,0.,.25]])*pitch
slice_disk=surface_module.body_cuts([],[np.array([[0.,0.,0.],[4*pitch,4*pitch,.005*pitch],*np.eye(3)])])
k=np.sqrt(.5)
tilted=surface_module.body_cuts([],[np.array([[0.,0.,0.],[4*pitch,4*pitch,.005*pitch],
                                             [k,0,-k],[0,1,0],[k,0,k]])])
trace=np.array([[-.16,0,-.16,.2],[.16,0,.16,.2]])*[pitch,pitch,pitch,1.]
for pair,cut in ((units,slice_disk),(trace,tilted)):
    vpair,fpair=surface_module.surface(pair,pitch,smoothing=0,bodies=cut)
    signed=vpair @ cut[0,12:15]
    assert signed.min()<0<signed.max()
    assert np.all((signed[fpair].min(1)>=.005*pitch-1.e-8)|(signed[fpair].max(1)<=-.005*pitch+1.e-8))
    for sign in (1,-1):
        tri=fpair[(sign*signed[fpair[:,0]])>0]
        a,b,c=vpair[tri].astype(float).transpose(1,0,2)
        volume=abs((a*np.cross(b,c)).sum()/6)
        target=(pitch/2)**3*(pair[0,3] if pair.shape[1]>3 else 1.)
        assert abs(volume/target-1)<.003, (volume,target)
# A third, unrelated parcel beside the disk means the entire group
# cannot be split. The two wet sides still cannot coalesce locally.
partial=tilted.copy()
partial[0,3:5]=.6*pitch
trio=np.vstack((trace,[0.,1.3*pitch,0.,.2]))
vtrio,ftrio=surface_module.surface(trio,pitch,smoothing=0,bodies=partial)
assert len(vtrio)==18, len(vtrio)
# A middle layer can lie entirely between raster planes. A distant
# drop outside a short disk must not erase the two layers at its hub.
def layer_disk(z,radius=4.):
    return np.array([[0.,0.,z*pitch],[radius*pitch,radius*pitch,.005*pitch],*np.eye(3)])
stack=np.array([[0.,0.,-.5],[0.,0.,.165],[0.,0.,.75]])*pitch
outlier=np.array([[0.,0.,-.25,1],[0.,0.,.25,1],[1.25,0.,0.,.2]])*[pitch,pitch,pitch,1.]
for layers,washers,weight in ((stack,[layer_disk(.05),layer_disk(.28)],3.),
                              (outlier,[layer_disk(0,.75)],2.2)):
    for blur in (0,4):
        grid_v,grid_f=surface_module.surface(layers,pitch,smoothing=blur,
                                             bodies=surface_module.body_cuts([],washers))
        a,b,c=grid_v[grid_f].astype(float).transpose(1,0,2)
        volume=abs((a*np.cross(b,c)).sum()/6)
        assert abs(volume/(weight*(pitch/2)**3)-1)<.003
        if len(washers)==2:
            assert np.any((grid_v[:,2]>.05*pitch)&(grid_v[:,2]<.28*pitch))
# Halfway between z samples a submerged disk still has two sides.
disk=np.array([[0.,0.,.005],[.5,.5,.0001],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
pool=(np.indices((10,10,10)).reshape(3,-1).T-4.5)*.015
dv,dt_faces=surface_module.surface(pool+disk[0],.03,bodies=surface_module.body_cuts([],[disk]))
dz=dv[:,2]-.005
assert dz.min()<0<dz.max()
assert np.all((dz[dt_faces].min(1)>=.0001-1.e-7)|(dz[dt_faces].max(1)<=-.0001+1.e-7))
# A threadlike axle can run through the corners of four voxel columns.
axle=np.array([[4.5,4.5,4.5],[.01,.01,3.],*np.eye(3)])
grid=np.ones((9,9,9))
surface_module._cut_body(grid,surface_module.body_cuts([],[axle])[0],np.zeros(3))
assert not grid[4:6,4:6,2:8].any() and grid[3,3,4]==1
# One-sided donors can still cover a resolved shaft after smoothing.
pitch=1/64
sheet=np.indices((1,17,17)).reshape(3,-1).T-[-1,8,8]
shaft=np.array([[0.,0.,0.],[.8*pitch,.8*pitch,3*pitch],*np.eye(3)])
vshaft,ts=surface_module.surface(np.column_stack((sheet*pitch,np.full(len(sheet),1.5))),3*pitch,
                                bodies=surface_module.body_cuts([],[shaft]))
rshaft=np.linalg.norm(vshaft[:,:2],axis=1)/pitch
assert np.any((abs(vshaft[:,2])<pitch)&(rshaft<1.5))
# A sub-sample disk below an isolated marker cannot erase it.
pitch=1/64
washer=np.array([[0,0,.5*pitch],[4*pitch,4*pitch,.01*pitch],*np.eye(3)])
dv,dt_faces=surface_module.surface([[0.,0.,pitch,1]],3*pitch,smoothing=0,
                                  bodies=surface_module.body_cuts([],[washer]))
assert dv[:,2].min()>=.51*pitch-1.e-8
a,b,c=dv[dt_faces].astype(float).transpose(1,0,2)
assert abs((a*np.cross(b,c)).sum()/6/(1.5*pitch)**3-1)<.003
# A neighbouring drop in the same layer cannot enlarge the disk.
dv,dt_faces=surface_module.surface([[0.,0.,pitch,1],[pitch,0.,pitch,1]],3*pitch,smoothing=0,
                                  bodies=surface_module.body_cuts([],[washer]))
assert dv[:,2].min()>=.51*pitch-1.e-8
# Projection of the world bounds can invent axial thickness.
pitch=1/64
k=np.sqrt(.5)
washer=np.array([[0.,0.,0.],[4*pitch,4*pitch,.01*pitch],[k,0,-k],[0,1,0],[k,0,k]])
dv,dt_faces=surface_module.surface([[pitch,0.,0.,1],[2*pitch,0.,-pitch,1]],3*pitch,smoothing=0,
                                  bodies=surface_module.body_cuts([],[washer]))
assert (dv @ washer[4]).min()>=.01*pitch-1.e-8

try:
    reconstruct(np.array([[.005,0,0,.008]]),.1,bounds=([0,-1,-1],[.01,1,1]))
except ValueError as error:
    assert "diameter" in str(error)
else:
    raise AssertionError("unresolved drop crossed the domain")
corner=np.array([[.11,.11,.01]])
project=surface_module._project
project(corner,np.array([[0.,0.,0.],[1.,1.,1.]]),
        [(np.array([-.01,-.01,-.01]),np.array([.2,.3,.3])),
         (np.array([.19,0.,0.]),np.array([.23,.18,.3]))])
assert np.allclose(corner,[[.2,.18,.01]])
trail=np.array([[.5*i]*3+[.008] for i in range(40)]+[[25.]*3+[1000.]])
vertices,faces=reconstruct(trail,.1)
assert np.ptp(vertices[:,0])>25 and len(faces)>40*8
a,b,c=(vertices[faces].astype(float)-25.).transpose(1,0,2)
assert abs(np.sum(a*np.cross(b,c))/6/(.05**3*trail[:,3].sum())-1)<.003
for samples in (3,8):
    far=np.array([[0.,0.,0.,.008],[11.,11.,11.,.008]])
    vertices,faces=reconstruct(far,.1,samples=samples)
    assert len(faces)==16 and np.ptp(vertices[:,0])>10
    wall=[(np.array([-.005,-1,-1]),np.array([.005,1,1]))]
    vertices,faces=reconstruct(np.array([[-.026,0,0,1],[.026,0,0,1]]),.1,samples=samples,solids=wall)
    assert np.min(abs(vertices[:,0]))>=.005-1e-6
    assert not np.ptp(np.sign(vertices[faces][:,:,0]),axis=1).any()
    vertices,faces=reconstruct(np.array([[0.,0.,.022,1.]]),.1,samples=samples,
                               bounds=([-1,-1,0],[1,1,1]))
    assert vertices[:,2].min()>=0
    a,b,c=vertices[faces].astype(float).transpose(1,0,2)
    assert abs(np.sum(a*np.cross(b,c))/6/.05**3-1)<.003


# Check a free body through native playback. A prescribed animation could
# pass a surface-only comparison without ever receiving a pressure load.
sc=empty_scene()
def box(location,scale,kind=None):
    bpy.ops.mesh.primitive_cube_add(location=location)
    obj=bpy.context.object
    obj.scale=scale
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    if kind:
        bpy.ops.rigidbody.object_add()
        rb=obj.rigid_body
        rb.type=kind
        rb.collision_shape='BOX'
        rb.use_margin=True
        rb.collision_margin=0
    return obj
box((0,0,-.1),(1,1,.1),'PASSIVE')
for sign in (-1,1):
    box((sign*.85,0,.5),(.1,1,.5),'PASSIVE')
    box((0,sign*.85,.5),(1,.1,.5),'PASSIVE')
pool=box((0,0,.3),(.74,.74,.3))
crate=box((0,0,.78),(.2,.2,.16),'ACTIVE')
v.float_box(crate,density=550)
assert abs(crate.rigid_body.mass-.4*.4*.32*550)<1e-4
sc.rigidbody_world.point_cache.frame_end=32
with tempfile.TemporaryDirectory() as tmp:
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(tmp)/"float.blend"))
    v.liquid(pool,voxel=.075,vx=.25)
    v.bake()
    def track():
        for i in range(1,sc.rigidbody_world.point_cache.frame_end+1):
            sc.frame_set(i)
            yield tuple(crate.matrix_world.translation)
    heights=[p[2] for p in track()]
    trough=min(heights)
    assert .35<trough<.7 and max(heights[heights.index(trough):])>trough+.04, heights
    sc.frame_set(1)
    bpy.ops.object.select_all(action='DESELECT') # with the crate selected its water would stay, and hide the pool
    v.clear()
    # A centered light box must bob without picking up lateral thrust
    # from the discrete pressure quadrature in still water.
    v.float_box(crate,density=200)
    sc.rigidbody_world.point_cache.frame_end=80
    v.liquid(pool,voxel=.075)
    v.bake()
    still=np.asarray(list(track()))
    assert np.linalg.norm(still[:,:2],axis=1).max()<.02,still
    assert still[:,2].min()>.55 and np.ptp(still[:,2])>.04,still
    sc.frame_set(1)
    bpy.ops.object.select_all(action='DESELECT')
    v.clear()
    v.float_box(crate,density=550)
    pool.location=(-.38,0,.35)
    pool.dimensions=(.7,1.48,.7)
    crate.location=(.12,0,.165)
    bpy.context.view_layer.update()
    sc.rigidbody_world.point_cache.frame_end=8
    v.liquid(pool,voxel=.075,vx=1.5)
    v.bake()
    x=[p[0] for p in track()]
    assert x[-1]>x[0]+.1, x

def check_origin():
    # Blender rounded this 10 km domain's origin onto the coarser
    # object lattice. Mesh-space and both VDB maps need the same tail.
    from mathutils import Matrix
    empty_scene()
    origin = np.array([10000.00037,-8000.00019,1.])
    p = np.array([[0.,0.,0.,1.e-6,0.,0.,0.,.1]])
    radius = np.array([.00008],"f")
    phase = np.ones(1,"f")
    finite = np.ones(1,bool)
    limits = liquid._cloud_limits(p[:,:3],None,[])
    particles = p,radius,phase,np.zeros((1,3)),phase,finite,limits,None
    mesh = bpy.data.meshes.new("Distant drop")
    liquid.add_particles(mesh,p,radius,phase)
    frame = liquid.install_frame(bpy.context.scene.collection,mesh,1)
    frame.location = origin
    mesh.transform(Matrix.Translation(origin-np.array(frame.location)))
    mist = liquid.Mist()
    mist.origin = origin
    cloud, = mist.draw(frame,particles,.01,1)
    expected = np.array(frame.location,dtype=float)+np.array(mesh.vertices[0].co)
    for grid in openvdb.readAll(bpy.path.abspath(cloud.data.filepath))[0]:
        np.testing.assert_allclose(grid.transform.indexToWorld((0,0,0)),
                                   origin-np.array(frame.location),rtol=0,atol=1.e-10)
        actual = np.array(cloud.location)+grid.transform.indexToWorld((0,0,0))
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1.e-10)
    liquid._remove_frame(cloud)
    liquid._remove_frame(frame)
    mist.discard()


check_origin()


# Cycles uses one material for a joined point cloud. Probe the two
# closures with emission so lighting and denoising cannot hide a swap.
def check_point_materials():
    scene = empty_scene()
    scene.render.engine = "CYCLES"
    scene.render.resolution_x,scene.render.resolution_y = 64,32
    scene.render.resolution_percentage = 100
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    scene.view_settings.view_transform = "Standard"
    bpy.ops.object.camera_add(location=(0,0,2))
    scene.camera = bpy.context.object
    scene.camera.data.type = "ORTHO"
    scene.camera.data.ortho_scale = 2.
    mesh = bpy.data.meshes.new("Two points")
    mesh.vertices.add(1)
    mesh.vertices[0].co = (.5,0,0)
    mesh.attributes.new("liquid.cap","FLOAT","POINT").data[0].value = .3
    liquid.add_particles(mesh,np.array([[-.5,0,0,.01,0,0,0,.1]]),np.array([.3]),
                         np.array([1.]),counts=np.ones(1))
    liquid.install_frame(scene.collection,mesh,1)
    tree = liquid._water_material(points=True).node_tree
    mix = tree.nodes["Cap or spray"]
    # Only camera rays see the white background. Through an isolated
    # film we expect a clear centre and a darker grazing rim.
    scene.world = bpy.data.worlds.new("Backlight")
    scene.world.use_nodes = True
    sky = scene.world.node_tree
    sky.nodes["Background"].inputs[0].default_value = (1,1,1,1)
    sky.links.new(sky.nodes.new("ShaderNodeLightPath").outputs["Is Camera Ray"],
                  sky.nodes["Background"].inputs["Strength"])
    with tempfile.TemporaryDirectory() as tmp:
        scene.render.filepath = str(Path(tmp)/"film.exr")
        scene.render.image_settings.file_format = "OPEN_EXR"
        scene.cycles.samples = 64
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(scene.render.filepath)
        t = np.array(image.pixels).reshape(32,64,4)[:,32:,0]
        bpy.data.images.remove(image)
        r = np.linalg.norm(np.indices(t.shape)-15.5,axis=0)/9.6
        centre,rim = t[r<.3].mean(),t[(r>.88)&(r<.95)].mean()
        print("Film transmission",centre,rim,flush=True)
        # The filtered film still has a clear centre. At the rim it transmits
        # more than the unfiltered film (0.824 on this target).
        assert .9<centre<.995 and .83<rim<.9*centre
        # White furnace. The far-field sum of reflected and transmitted
        # light must remain one even where the rims return most light.
        sky.links.remove(sky.nodes["Background"].inputs["Strength"].links[0])
        sky.nodes["Background"].inputs["Strength"].default_value = 1
        mesh.attributes.new("liquid.foam","FLOAT","POINT").data[0].value = 5
        mesh.update()
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(scene.render.filepath)
        rgb = np.array(image.pixels).reshape(32,64,4)[:,32:,:3]
        np.testing.assert_allclose(rgb[r<1].mean(axis=0),1,atol=.035)
        bpy.data.images.remove(image)
        scene.render.image_settings.file_format = "PNG"
        scene.cycles.samples = 1
    for i,color in enumerate(((0,1,0,1),(1,0,0,1)),1):
        emission = tree.nodes.new("ShaderNodeEmission")
        emission.inputs[0].default_value = color
        tree.links.new(emission.outputs[0],mix.inputs[i])
    with tempfile.TemporaryDirectory() as tmp:
        scene.render.filepath = str(Path(tmp)/"points.png")
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(scene.render.filepath)
        rgb = np.array(image.pixels).reshape(32,64,4)[16,[16,48],:3]
        np.testing.assert_allclose(rgb,[[0,1,0],[1,0,0]],atol=.01)
        bpy.data.images.remove(image)


check_point_materials()


def check_clear_drops():
    scene = empty_scene()
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = scene.render.resolution_y = 16
    scene.render.resolution_percentage = 100
    scene.cycles.samples = 32
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = scene.cycles.transmission_bounces = 64
    scene.cycles.min_light_bounces = 64
    scene.world = bpy.data.worlds.new("Black")
    scene.world.color = (0,0,0)
    bpy.ops.object.camera_add(location=(0,0,1))
    scene.camera = bpy.context.object
    scene.camera.data.type = "ORTHO"
    scene.camera.data.ortho_scale = .005
    # Look through the centres of 20 drops at a unit-radiance wall.
    bpy.ops.mesh.primitive_plane_add(size=8,location=(0,0,-5))
    wall = bpy.data.materials.new("White")
    wall.use_nodes = True
    tree = wall.node_tree
    emit = tree.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (1,1,1,1)
    tree.links.new(emit.outputs[0],tree.nodes["Material Output"].inputs["Surface"])
    bpy.context.object.data.materials.append(wall)
    points = np.zeros((20,8))
    points[:,2] = -.22*np.arange(20)
    points[:,3] = .01
    points[:,7] = .1
    mesh = bpy.data.meshes.new("Clear drops")
    liquid.add_particles(mesh,points,np.full(20,.1),np.ones(20),counts=np.ones(20))
    liquid.install_frame(scene.collection,mesh,1)
    scene.render.image_settings.file_format = "OPEN_EXR"
    with tempfile.TemporaryDirectory() as tmp:
        scene.render.filepath = str(Path(tmp)/"drops.exr")
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(scene.render.filepath)
        mean = np.array(image.pixels).reshape(-1,4)[:,:3].mean(axis=0)
        bpy.data.images.remove(image)
    # Direct transmission through 40 near-normal water interfaces.
    # Internal reflections may return more. Allow sampling noise.
    reflectance = ((1.333-1)/(1.333+1))**2
    assert np.all(mean > (1-reflectance)**40 - .05), mean
    # Missing points or a transparent closure would show the unit wall.
    assert np.all(mean < .95), mean


check_clear_drops()


def check_whitewater_groups():
    scene = empty_scene()
    # A 0.5.0 take has a boolean group marker and a shared "points" shader.
    mesh = bpy.data.meshes.new("Drops")
    liquid.add_particles(mesh,np.array([[0,0,0,.01,0,0,0,.1]]),np.array([.1]),np.ones(1),counts=np.ones(1))
    take = bpy.data.objects.new("Released take",mesh)
    scene.collection.objects.link(take)
    old = bpy.data.node_groups.new("Liquid whitewater","GeometryNodeTree")
    old["physika_whitewater"] = True
    take.modifiers.new("Whitewater","NODES").node_group = old
    for direction in ("INPUT","OUTPUT"):
        old.interface.new_socket(name="Geometry",in_out=direction,socket_type="NodeSocketGeometry")
    points = old.nodes.new("GeometryNodeMeshToPoints")
    shade = old.nodes.new("GeometryNodeSetMaterial")
    old.links.new(old.nodes.new("NodeGroupInput").outputs[0],points.inputs["Mesh"])
    old.links.new(points.outputs[0],shade.inputs["Geometry"])
    old.links.new(shade.outputs[0],old.nodes.new("NodeGroupOutput").inputs[0])
    previous = bpy.data.materials.new("Aerated water")
    previous["physika_water_shader"] = "points"
    previous.use_nodes = True
    tint = previous.node_tree.nodes["Principled BSDF"].inputs["Base Color"]
    tint.default_value = (.94,.99,1,1)
    shade.inputs["Material"].default_value = previous

    def bake():
        frame = liquid.install_frame(scene.collection,mesh.copy(),1)
        return frame.modifiers["Whitewater"].node_group

    group = bake()
    assert group!=old and group["physika_whitewater"]==14
    material = group.nodes["Film caps"].inputs["Material"].default_value
    assert material!=previous and material.node_tree.nodes["Cap or spray"]
    assert bake()==group
    # These exact values were once treated as defaults and overwritten.
    drop = material.node_tree.nodes["Principled BSDF"]
    drop.inputs["Base Color"].default_value = (.8,.8,.8,1)
    drop.inputs["Roughness"].default_value = .09
    custom = bpy.data.materials.new("Custom foam")
    group.nodes["Film caps"].inputs["Material"].default_value = custom
    assert bake()==group and group.nodes["Film caps"].inputs["Material"].default_value==custom
    assert np.isclose(drop.inputs["Roughness"].default_value,.09)
    np.testing.assert_allclose(drop.inputs["Base Color"].default_value,(.8,.8,.8,1))
    assert take.modifiers["Whitewater"].node_group==old and old["physika_whitewater"]==1
    assert shade.inputs["Material"].default_value==previous
    np.testing.assert_allclose(tint.default_value,(.94,.99,1,1))


check_whitewater_groups()
print("World liquid passed")


def check_scattering():
    """A dark hemisphere, its complement, and a white furnace, in linear RGB."""
    sc = empty_scene()
    sc.render.engine = "CYCLES"
    sc.render.resolution_x = sc.render.resolution_y = 32
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_depth = '32'
    sc.cycles.samples = 48
    sc.cycles.use_denoising = sc.cycles.use_adaptive_sampling = False
    budget = sc.cycles.volume_bounces,sc.cycles.max_bounces
    assert budget[0]==0
    bpy.ops.object.camera_add(location=(0,0,1))
    sc.camera = bpy.context.object
    sc.camera.data.type = "ORTHO"
    sc.camera.data.ortho_scale = .018
    sc.world = bpy.data.worlds.new("Furnace")
    sc.world.use_nodes = True
    tree = sc.world.node_tree
    node,link = tree.nodes.new,tree.links.new
    z = node("ShaderNodeSeparateXYZ")
    link(node("ShaderNodeTexCoord").outputs["Normal"],z.inputs[0])
    above = node("ShaderNodeMath")
    above.operation = 'GREATER_THAN'
    above.inputs[1].default_value = 0
    link(z.outputs["Z"],above.inputs[0])
    below = node("ShaderNodeMath")
    below.operation = 'SUBTRACT'
    below.inputs[0].default_value = 1
    link(above.outputs[0],below.inputs[1])
    rgb = node("ShaderNodeCombineXYZ")
    link(above.outputs[0],rgb.inputs[0])
    link(below.outputs[0],rgb.inputs[1])
    rgb.inputs[2].default_value = 1
    bg = tree.nodes.get("Background")
    link(rgb.outputs[0],bg.inputs["Color"])

    def radiance():
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(sc.render.filepath,check_existing=False)
        pixels = np.array(image.pixels).reshape(-1,4)
        bpy.data.images.remove(image)
        return pixels[:,:3].mean(axis=0)

    h = .001
    xyz = np.indices((40,40,16)).reshape(3,-1).T-[20,20,8]
    rows = np.zeros((len(xyz),13))
    rows[:,:3] = xyz*h
    rows[:,7:10],rows[:,10:] = -np.inf,np.inf
    with tempfile.TemporaryDirectory() as tmp:
        sc.render.filepath = str(Path(tmp)/'furnace.exr')
        for gas in (True,False):
            # Projected area per column divided by its area is optical depth.
            for tau in (1,10):
                mist = liquid.Mist(Path(tmp)/'water.blend')
                rows[:,3] = tau*h*h/16
                cloud = mist._volume(sc.camera,1,gas,h,rows,0,np.zeros(3),4)
                sc.frame_set(1)
                assert (sc.cycles.volume_bounces,sc.cycles.max_bounces)==budget
                bg.inputs["Strength"].default_value = 1
                t,r,white = radiance()
                print("Scattering",gas,tau,t,r,white,flush=True)
                assert .96 < white < 1.04, white
                assert .95 < t+r < 1.04, (t,r)
                assert (.04 < r < .24 if tau==1 else .42 < r < .87), r
                if gas and tau==1:
                    # With enough volume bounces, the volume boundary must
                    # have no surface closure of its own.
                    sc.cycles.volume_bounces = 12
                    sc.update_tag()
                    sc.frame_set(1)
                    t,r,white = radiance()
                    print("Long path",t,r,white,flush=True)
                    assert .84 < t < .95 and .05 < r < .16 and .96 < white < 1.04
                    sc.cycles.volume_bounces = 0
                    sc.update_tag()
                    group = next(n for n in cloud.active_material.node_tree.nodes if n.type=="GROUP")
                    group.inputs["Albedo"].default_value = (0,0,0,1)
                    t,r,white = radiance()
                    print("Absorption",t,r,white,flush=True)
                    assert abs(t-np.exp(-tau)) < .05 and r < .01
                    # Cycles applies OBJECT overrides to generated geometry
                    # too. The stock shader must work after a switch back.
                    port = cloud.material_slots[0]
                    original = port.material
                    port.link = "OBJECT"
                    port.material = bpy.data.materials.new("Empty volume")
                    np.testing.assert_allclose(radiance()[2],1,atol=.02)
                    port.material = original
                    assert abs(radiance()[2]-np.exp(-tau)) < .05
                    group.inputs["Albedo"].default_value = (1.1,1.1,1.1,1)
                    assert .96 < radiance()[2] < 1.04
                bg.inputs["Strength"].default_value = 0
                np.testing.assert_allclose(radiance(),0,atol=1.e-6)
                liquid._remove_frame(cloud)
                mist.discard()


check_scattering()


def check_scattering_rebake():
    sc = empty_scene()
    sc.render.engine = 'CYCLES'
    bpy.ops.object.camera_add()
    source = bpy.context.object
    rows = np.zeros((1,13))
    rows[0,3] = 1.e-6
    rows[0,7:10],rows[0,10:] = -1,1
    with tempfile.TemporaryDirectory() as tmp:
        def bake(before=None):
            mist = liquid.Mist(Path(tmp)/"water.blend")
            if before:
                mist.reuse([before])
            cloud = mist._volume(source,1,True,.001,rows,0,np.zeros(3),4)
            return mist,cloud

        mist,cloud = bake()
        mat = cloud.active_material
        assert cloud.modifiers and len(mat.node_tree.nodes)==2
        parcels = cloud.data["physika_parcels"]
        assert not parcels.visible_shadow and not parcels.visible_diffuse
        # Driver preparation must never write the visibility word shared with the frame keys.
        assert not any(f.data_path in ("visible_shadow","visible_diffuse") for f in cloud.animation_data.drivers)
        group = next(n for n in mat.node_tree.nodes if n.type=='GROUP')
        group.inputs["Albedo"].default_value = (.2,.4,.7,1)
        for volume_steps,total in ((12,12),(12,1),(0,12)):
            sc.cycles.volume_bounces = volume_steps
            sc.cycles.max_bounces = total
            short = min(volume_steps,total)<4
            sc.update_tag()
            sc.frame_set(1)
            assert cloud.modifiers[0].show_render==short
            assert cloud.visible_shadow and cloud.visible_diffuse
        extra = bpy.data.materials.new("Secondary")
        cloud.data.materials.append(extra)
        cloud.active_material_index = 1
        cloud.material_slots[1].link = "OBJECT"
        override = bpy.data.materials.new("Override")
        cloud.active_material = override
        again,next_cloud = bake(cloud)
        assert list(next_cloud.data.materials)==[mat,extra] and next_cloud.modifiers
        assert next_cloud.active_material_index==1 and next_cloud.active_material==override
        sc.frame_set(1)
        diffuse = next(n for n in next_cloud.data["physika_air"].node_tree.nodes if n.type=="BSDF_DIFFUSE")
        f = (1-.689832)*9/13
        np.testing.assert_allclose(diffuse.inputs["Color"].default_value[:3],
                                   np.array([.2,.4,.7])*f/(.8+.2*f),rtol=1.e-6)
        np.testing.assert_allclose(group.inputs["Albedo"].default_value,(.2,.4,.7,1))
        next_cloud.material_slots[0].link = "OBJECT"
        next_cloud.material_slots[0].material = override
        overridden,third = bake(next_cloud)
        assert third.material_slots[0].material==override
        assert third.data.get("physika_volume_material")==mat
        assert not third.modifiers
        third.material_slots[0].link = "DATA"
        restored,fourth = bake(third)
        assert fourth.material_slots[0].material==mat and fourth.modifiers
        assert fourth.data["physika_air"]==cloud.data["physika_air"]
        assert fourth.data["physika_parcels"]
        liquid._remove_frame(fourth)
        restored.discard()
        # Edited scattering and replacement materials must render as volumes.
        shader = next(n for n in group.node_tree.nodes if n.type=='PRINCIPLED_VOLUME')
        shader.inputs["Anisotropy"].default_value = .3
        for edited in (mat,override):
            cloud.material_slots[0].material = edited
            custom,frame = bake(cloud)
            assert frame.material_slots[0].material==edited and not frame.modifiers
            liquid._remove_frame(frame)
            custom.discard()
        assert np.isclose(shader.inputs["Anisotropy"].default_value,.3)
        liquid._remove_frame(cloud)
        liquid._remove_frame(next_cloud)
        liquid._remove_frame(third)
        overridden.discard()
        assert extra.users==override.users==0 and len(bpy.data.materials)==2
        mist.discard()
        again.discard()


check_scattering_rebake()


def check_air_parcels(case):
    sc = empty_scene()
    sc.render.engine = "CYCLES"
    h = .01
    n = 4096 if case=="tiles" else 64
    xyz = np.zeros((n,3),"f")
    xyz[:,0] = -.001 if case=="wall" else -.15
    xyz[:,1] = .08*np.arange(n)
    radii = np.full(n,.00008,"f")
    phases = np.ones(n,"f")
    if case=="tiles":
        xyz[:,0] = -.001
        xyz[:,1:] = h*np.indices((64,64)).reshape(2,-1).T
    if case=="sweep":
        radii[:] = .001
        phases[:] = 3
        xyz[:n//2,0] = -.0001
        xyz[n//2:,0] = -.0035
        sc.render.motion_blur_position = "START"
        sc.render.motion_blur_shutter = .5
    if case=="slit":
        radii[:] = .001
        phases[:] = 3
        xyz[:,1] = .001*np.arange(n)
    keys = np.arange(n,dtype="u8")+331
    with tempfile.TemporaryDirectory() as tmp:
        mist = liquid.Mist(Path(tmp)/"air.blend")

        def bake(tick,order):
            p = np.zeros((n,8),"f")
            p[:,:3] = xyz[order]
            p[:,3] = 1
            if case=="sweep":
                p[:,4] = .0005*sc.render.fps/sc.render.fps_base/sc.render.motion_blur_shutter
                p[n//2:,4] *= 4
            if case in ("slit","sweep"):
                p[:,3] = -np.pi*radii**2
            box = ([-4,-4,-1.e-6],[0,9,1.e-6]) if case=="slit" else ([-4,-4,-4],[0,9,4])
            limits = liquid._cloud_limits(p[:,:3],box,[])
            particles = p,radii,phases,np.zeros((n,3),"f"),phases,np.ones(n,bool),limits,None
            mesh = bpy.data.meshes.new("Air parcels")
            liquid.add_particles(mesh,p,radii,phases,keys=keys[order])
            obj = liquid.install_frame(sc.collection,mesh,tick)
            cloud, = mist.draw(obj,particles,h,tick)
            sc.frame_set(tick)
            return obj,cloud

        def samples(cloud):
            # Read the points as mesh vertices, including their actual
            # post-control radii. Leave the shared shader graph alone.
            source = cloud.data["physika_parcels"]
            tree = source.modifiers[0].node_group
            points = next(x for x in tree.nodes if x.type=="SET_MATERIAL")
            output = next(x for x in tree.nodes if x.type=="GROUP_OUTPUT")
            radius = tree.nodes.new("GeometryNodeInputRadius")
            store = tree.nodes.new("GeometryNodeStoreNamedAttribute")
            store.data_type = 'FLOAT'
            store.inputs["Name"].default_value = "measured"
            tree.links.new(points.outputs[0],store.inputs[0])
            tree.links.new(radius.outputs[0],store.inputs["Value"])
            verts = tree.nodes.new("GeometryNodePointsToVertices")
            tree.links.new(store.outputs[0],verts.inputs[0])
            tree.links.new(verts.outputs[0],output.inputs[0])
            # Blender now and then misses an edit of the node tree alone.
            source.update_tag()
            mesh = source.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
            return np.array([(*v.co,r.value) for v,r in zip(mesh.vertices,mesh.attributes["measured"].data)])

        cache = liquid.playback_cache
        if case=="missing":
            mist.folder = cache.directory(mist.destination)
            mist.index = cache.index(mist.folder)
        obj,cloud = bake(1,np.arange(n))
        mat = cloud.active_material
        group = next(x for x in mat.node_tree.nodes if x.type=="GROUP")
        if case=="tiles":
            grid = next(g for g in openvdb.readAll(bpy.path.abspath(cloud.data.filepath))[0] if g.name=="density")
            # Main touches one layer, with a one-node halo at each end.
            assert grid.leafCount()<=2*10*10,grid.leafCount()
        elif case=="sweep":
            source = cloud.data["physika_parcels"]
            speed = np.array([v.vector.x for v in source.data.attributes["velocity"].data])
            pts = samples(cloud)
            end = pts[:,0]+pts[:,3]+speed*sc.render.motion_blur_shutter*sc.render.fps_base/sc.render.fps
            assert end.max()<=0,end.max()
            # The second row can move the full 2 mm even though the
            # outermost VDB nodes would hit the wall in that time.
            duration = sc.render.motion_blur_shutter*sc.render.fps_base/sc.render.fps
            np.testing.assert_allclose(speed[n//2:]*duration,.002,rtol=1.e-6)
        elif case=="longer":
            port = cloud.material_slots[0]
            port.link = "OBJECT"
            port.material = None
            mist.reuse([cloud])
            obj2,second = bake(2,np.arange(n))
            assert second.active_material and second.modifiers,second.active_material
            # An empty data slot alongside an object override is not
            # a shared material for the rest of a longer take either.
            port.link = "DATA"
            port.material = None
            second.material_slots[0].link = "OBJECT"
            second.material_slots[0].material = mat
            previous = mist
            mist = liquid.Mist(previous.destination)
            mist.reuse([cloud,second])
            obj3,third = bake(3,np.arange(n))
            assert third.active_material and third.modifiers,third.active_material
            liquid._remove_frame(third)
            liquid._remove_frame(obj3)
            liquid._remove_frame(second)
            liquid._remove_frame(obj2)
            previous.discard()
        elif case=="missing":
            cloud["physika_mist"] = "Mist"
            cloud.data[cache.TICK] = 1
            data = cloud.data["physika_parcels"].data
            path,_ = cache._source(data)
            path.unlink()
            eevee = "BLENDER_EEVEE_NEXT" if bpy.app.version<(5,0,0) else "BLENDER_EEVEE"
            for engine,depth,needed in (("CYCLES",12,False),("CYCLES",0,True),(eevee,12,True)):
                sc.render.engine = engine
                sc.cycles.max_bounces = 12
                sc.cycles.volume_bounces = depth
                cache.preflight(sc)
                try:
                    assert (sc.render.engine==cache._FailedRender.bl_idname)==needed
                    if needed:
                        assert path.name in cache._FailedRender.message
                finally:
                    cache.finish(sc)
            # The parked frame selects the VDB, but a render job can
            # advance to short paths after its single preflight.
            sc.render.engine = "CYCLES"
            sc.cycles.volume_bounces = 0
            for tick,depth in ((1,12),(2,16)):
                sc.cycles.max_bounces = depth
                sc.keyframe_insert("cycles.max_bounces",frame=tick)
            assert list(cache._render_data(sc))==[data]  # fixed short volume budget
            sc.animation_data_clear()
            for tick,depth in ((1,0),(2,12)):
                sc.cycles.volume_bounces = depth
                sc.keyframe_insert("cycles.volume_bounces",frame=tick)
            sc.frame_set(2)
            assert sc.cycles.volume_bounces==12
            cache.preflight(sc)
            try:
                assert sc.render.engine==cache._FailedRender.bl_idname
            finally:
                cache.finish(sc)
        elif case=="slot":
            other = mat.copy()
            cloud.data.materials.append(other)
            cloud.active_material_index = 1
            assert cloud.modifiers[0].show_render
            for link in ("DATA","OBJECT"):
                port = cloud.material_slots[0]
                port.link = link
                port.material = other
                bpy.context.view_layer.update()
                assert not cloud.modifiers[0].show_render and cloud.visible_shadow and cloud.visible_diffuse
                assert not cloud.modifiers[0].show_viewport
                port.material = mat
                bpy.context.view_layer.update()
                assert cloud.modifiers[0].show_render
            group.node_tree.nodes.new("ShaderNodeValue")
            sc.frame_set(1)
            assert not cloud.modifiers[0].show_render
        elif case=="wall":
            grid = next(g for g in openvdb.readAll(bpy.path.abspath(cloud.data.filepath))[0] if g.name=="density")
            x = [grid.transform.indexToWorld(c.min)[0] for c in grid.citerOnValues() if c.value>0]
            print("Wall nodes",min(x),max(x),flush=True)
            assert min(x)>=-h and max(x)<0
        elif case=="slit":
            pts = samples(cloud)
            print("Slit extent",np.max(abs(pts[:,2])+pts[:,3]),flush=True)
            assert len(pts)==n and (pts[:,3]>0).all()
            assert (abs(pts[:,2])+pts[:,3]<=1.e-6).all()
        elif case=="budget":
            group.inputs["Extinction"].default_value = 100
            sc.frame_set(1)
            pts = samples(cloud)
            print("Controlled count",len(pts),flush=True)
            assert len(pts)==n
            factor = (1-.76)*9/13
            area = 2*np.pi*radii**2*100*(.01+.99*factor)
            np.testing.assert_allclose(np.pi*pts[:,3]**2,area,rtol=1.e-5)
        else:
            a = samples(cloud)
            print("Sparse count",len(a),flush=True)
            assert len(a)==n
            np.testing.assert_allclose(a[:,1],xyz[:,1],atol=h)
            xyz[:,0] += .013
            other,second = bake(2,np.arange(n)[::-1])
            b = samples(second)
            np.testing.assert_allclose(b[::-1],a+[.013,0,0,0],rtol=0,atol=1.e-6)
            liquid._remove_frame(second)
            liquid._remove_frame(other)
        liquid._remove_frame(cloud)
        liquid._remove_frame(obj)
        mist.discard()


for case in ("tiles","sweep","longer","missing","slot","wall","budget","sparse","slit"):
    check_air_parcels(case)
