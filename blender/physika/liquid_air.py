# SPDX-License-Identifier: GPL-3.0-or-later
"""Conservative transport of unresolved air and spray at short path lengths."""
from math import ceil, pi

import numpy as np

import bpy


# Mean cosine for air in water at n=1.333 (see test_liquid_world) and for spray.
ANISOTROPY = {True:.689832,False:.76}
_ALBEDO = {True:(1.,1.,1.),False:(.99,.995,1.)}


def _control(driver,name,material,port,index=""):
    var = driver.variables.new()
    var.name = name
    target = var.targets[0]
    target.id_type = 'MATERIAL'
    target.id = material
    target.data_path = "node_tree."+port.path_from_id("default_value")+index


# Group color controls accept HDR values. Bound the physical response,
# leaving the artist's controls and any animation untouched.
_MIN_ALBEDO = "min(1,max(0,min(r,g,b)))"


def _weights(driver,material,group,g):
    # Only scattering has reduced area f. Keep absorption at full area:
    # D_i = (1-a_i) + f*a_i for albedo a_i. Sample the largest D_i and
    # transmit the excess in the other channels without a change of ray.
    for i,name in enumerate("rgb"):
        _control(driver,name,material,group.inputs["Albedo"],f"[{i}]")
    extra = 1/_factor(g)-1
    return f"(1+{extra}*(1-{_MIN_ALBEDO}))"


def _surface(material,group,g):
    # A surface on the volume material would shade the VDB bounding box.
    point = bpy.data.materials.new(material.name+" scattering")
    point["physika_air"] = True
    point.use_nodes = True
    tree = point.node_tree
    tree.nodes.clear()
    diffuse = tree.nodes.new("ShaderNodeBsdfDiffuse")
    diffuse.location = (-520,0)
    through = tree.nodes.new("ShaderNodeBsdfTransparent")
    through.location = (-520,-240)
    total = tree.nodes.new("ShaderNodeAddShader")
    total.location = (-260,0)
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(diffuse.outputs[0],total.inputs[0])
    tree.links.new(through.outputs[0],total.inputs[1])
    tree.links.new(total.outputs[0],output.inputs["Surface"])
    for i,name in enumerate("rgb"):
        a = f"min(1,max(0,{name}))"
        excess = f"({a}-{_MIN_ALBEDO})*{1/_factor(g)-1}"
        for node,numerator in ((diffuse,a),(through,excess)):
            driver = node.inputs["Color"].driver_add("default_value",i).driver
            driver.expression = numerator+"/"+_weights(driver,material,group,g)
    return point


def _samples(material,group,point,g):
    """The number of points is the number of parcels, independent of the controls."""
    # Keep the point material on its own geometry. Otherwise Cycles
    # overwrites it with an OBJECT-linked slot, even if the artist has
    # restored the stock volume in that slot.
    wrapper = bpy.data.node_groups.new("Water scattering", "GeometryNodeTree")
    graph = bpy.data.node_groups.new("Air parcels", "GeometryNodeTree")
    for tree in (wrapper,graph):
        tree["physika_air"] = True
        for direction in ("INPUT","OUTPUT"):
            tree.interface.new_socket(name="Geometry",in_out=direction,socket_type="NodeSocketGeometry")
    wrapper["physika_recipe"] = _recipe(material.node_tree,True)
    port = wrapper.interface.new_socket(name="Parcels",in_out='INPUT',socket_type="NodeSocketObject")
    info = wrapper.nodes.new("GeometryNodeObjectInfo")
    info.inputs["As Instance"].default_value = True
    src = wrapper.nodes.new("NodeGroupInput")
    src.location = (-240,0)
    dst = wrapper.nodes.new("NodeGroupOutput")
    dst.location = (240,0)
    wrapper.links.new(src.outputs[port.name],info.inputs["Object"])
    wrapper.links.new(info.outputs["Geometry"],dst.inputs[0])

    link = graph.links.new
    def node(kind,x,y):
        n = graph.nodes.new(kind)
        n.location = (x,y)
        return n

    src = node("NodeGroupInput",-600,100)
    radius = node("GeometryNodeInputNamedAttribute",-600,-220)
    radius.data_type = "FLOAT"
    radius.inputs["Name"].default_value = "liquid.radius"
    scale = node("ShaderNodeMath",-380,-220)
    scale.operation = 'MULTIPLY'
    link(radius.outputs[0],scale.inputs[0])
    driver = scale.inputs[1].driver_add("default_value").driver
    _control(driver,"ext",material,group.inputs["Extinction"])
    # Scale projected area, not sample count. A hundred times the
    # extinction needs ten times the radius at constant albedo.
    driver.expression = "sqrt(max(0,ext)*"+_weights(driver,material,group,g)+")"
    # A sample is already opaque across its projected disk. Additional
    # extinction cannot widen that disk through an impermeable wall.
    gap = node("GeometryNodeInputNamedAttribute",-600,-460)
    gap.data_type = 'FLOAT'
    gap.inputs["Name"].default_value = "liquid.clearance"
    fit = node("ShaderNodeMath",-190,-220)
    fit.operation = 'MINIMUM'
    link(scale.outputs[0],fit.inputs[0])
    link(gap.outputs[0],fit.inputs[1])
    points = node("GeometryNodeMeshToPoints",-120,100)
    link(src.outputs[0],points.inputs["Mesh"])
    link(fit.outputs[0],points.inputs["Radius"])
    shade = node("GeometryNodeSetMaterial",100,100)
    shade.inputs["Material"].default_value = point
    link(points.outputs[0],shade.inputs[0])
    link(shade.outputs[0],node("NodeGroupOutput",320,100).inputs[0])
    return wrapper,graph


def steps(gas):
    return ceil(1/(1-ANISOTROPY[gas]))


def _factor(g):
    # Uniform illumination of a Lambert sphere: both projected incidence
    # and the exiting cosine have mean 2/3. Thus the mean deflection cosine
    # is -4/9. Match transport cross section A(1-g) with A' (1+4/9).
    return (1-g)*9/13


def _parcels(rows,keys,pitch,residual,g,positions,gas,motion):
    # Stratify by packet, not by voxel. A fixed subcell offset breaks up
    # aligned columns without swimming as packets cross voxel boundaries.
    # Use the same ID after array compaction or a change of grid level.
    seed = keys[:,None].astype("u4") ^ np.array([741103597,1597334677,3812015801],"u4")
    for _ in range(2):
        seed = (seed ^ (seed>>16))*np.uint32(0x45d9f3b)
    jitter = (seed ^ (seed>>16))*(1./2**32)-.5
    radius = np.sqrt(rows[:,3]*(_factor(g)/pi))
    # Base the offset on the physical packet and its ID. Bound it by
    # the grid support and keep isolated fine spray close to its path.
    xyz = positions+jitter*np.minimum(pitch,8*np.sqrt(rows[:,3:4]/pi))
    low,high = rows[:,7:10],rows[:,10:]
    if gas:  # Only submerged air erodes its bounds by the cubic support.
        low,high = low-2*pitch,high+2*pitch
    albedo = min(_ALBEDO[gas])
    # Leave room for the default mist absorption as well as scattering.
    stock = np.sqrt(rows[:,3:4]*((1-albedo)+albedo*_factor(g))/pi)
    clearance = np.minimum(stock,(high-low)*.5)
    xyz = (np.clip(xyz,low+clearance,high-clearance)+residual).astype("f")
    # Measure from the actual binary32 centre. Round inward so even a
    # subcell slot cannot leak after a live edit of the shader controls.
    local = xyz.astype(float)-residual
    room = np.minimum(local-low,high-local).min(axis=1)
    velocity = rows[:,4:7]
    if motion:
        from .liquid import _plume_velocity
        render,origin,geometry,velocity = motion
        # Reserve the stock disk before allowing motion. Live material
        # edits can expand it only into the space left by the sweep.
        travel = abs(velocity).max(axis=1)*render.motion_blur_shutter*render.fps_base/render.fps
        room = np.minimum(room,np.maximum(stock[:,0],room-travel))
    room = np.nextafter(np.clip(room,0,np.finfo("f").max).astype("f"),np.float32(0))
    if motion:
        velocity = _plume_velocity(local,velocity,0,(low,high),render,positions+origin,origin,
                                   geometry,radius=room[:,None])
    return xyz,radius.astype("f"),room,velocity.astype("f")


def scatter(obj,graphs,pitch,rows,g,keys,residual,folder,index,positions,gas,motion):
    from . import liquid_playback as cache
    xyz,radius,room,velocity = _parcels(rows,keys,pitch,residual,g,positions,gas,motion)
    mesh = bpy.data.meshes.new("Air parcels")
    mesh["physika_air"] = True
    source = bpy.data.objects.new("Air parcels",mesh)
    # Mask rays on the instance source alone. On the cloud Blender 5.2's
    # DRIVER_UNSHARE can race the frame keys writing Object.visibility_flag.
    source.visible_shadow = source.visible_diffuse = False
    obj.data["physika_parcels"] = source
    cache.geometry(mesh,xyz,np.empty((0,3),"i"))
    for name,kind,field,values in (("velocity","FLOAT_VECTOR","vector",velocity),
                                   ("liquid.radius","FLOAT","value",radius),
                                   ("liquid.clearance","FLOAT","value",room),("id","INT","value",keys)):
        mesh.attributes.new(name,kind,"POINT").data.foreach_set(field,values.ravel())
    if index:
        from pathlib import Path
        mesh[cache.INDEX] = index
        cache.store(mesh,folder,Path(bpy.path.basename(obj.data.filepath)).stem)
    graph,points = graphs
    source.modifiers.new("Air parcels",'NODES').node_group = points
    mod = obj.modifiers.new("Water scattering",'NODES')
    mod.node_group = graph
    key = graph.interface.items_tree["Parcels"].identifier
    if hasattr(mod,"properties"):
        getattr(mod.properties.inputs,key).value = source
    else:
        mod[key] = source
    obj["physika_scatter"] = True
    if not index:
        cache.register()

    # Collapse the random walk to one encounter when Cycles cannot trace
    # even one transport mean free path. Sample the incident field once:
    # do not shadow that field or multiply it by another such encounter.
    # EEVEE has no volume bounce budget. Resolve these in the evaluating
    # scene, including scene copies, without loading Python on reopen.
    # The built-in EEVEE engine occupies RNA enum slot zero in 4.5 and 5.2.
    for key in ("show_render","show_viewport"):
        driver = mod.driver_add(key).driver
        for name,path in (("b","cycles.volume_bounces"),("depth","cycles.max_bounces"),("engine","render.engine")):
            var = driver.variables.new()
            var.name = name
            var.type = 'CONTEXT_PROP'
            var.targets[0].context_property = 'ACTIVE_SCENE'
            var.targets[0].data_path = path
        var = driver.variables.new()
        var.name = "stock"
        var.targets[0].id = obj
        var.targets[0].data_path = '["physika_scatter"]'
        driver.expression = f"stock and (engine == 0 or min(b,depth) < {steps(gas)})"


def _recipe(tree,controls=False):
    """Snapshot the generated shader, excluding the two supported live controls."""
    if not tree or tree.library or (tree.animation_data and not controls):
        return ""
    nodes = list(tree.nodes)
    recipe = []
    for node in nodes:
        recipe.append((node.bl_idname,node.mute,node.label,len(node.outputs),
                       *(getattr(node,key,None) for key in
                         ("operation","use_clamp","attribute_name","attribute_type","target"))))
        if node.type=="GROUP":
            recipe.append(_recipe(node.node_tree))
        for port in node.inputs:
            if port.is_linked:
                link = port.links[0]
                value = link.is_muted,nodes.index(link.from_node),link.from_socket.identifier
            elif controls and node.type=="GROUP" and port.name in {"Extinction","Albedo"}:
                value = None
            else:
                value = getattr(port,"default_value",None)
                if hasattr(value,"__len__"):
                    value = tuple(value)
            recipe.append((port.identifier,value))
    return repr(recipe)


def sync(objects):
    """Only the effective first slot can authorize the generated approximation."""
    recipes = {}
    for obj in objects:
        if obj.type!="VOLUME" or "physika_scatter" not in obj or not obj.is_editable:
            continue
        material = obj.material_slots[0].material if obj.material_slots else None
        enabled = False
        if (material and material==obj.data.get("physika_volume_material") and material.get("physika_generated") and
                material.use_nodes and material.cycles.volume_interpolation=='CUBIC'):
            if material not in recipes:
                recipes[material] = _recipe(material.node_tree,True)
            enabled = any(m.type=='NODES' and m.node_group and
                          m.node_group.get("physika_recipe")==recipes[material] for m in obj.modifiers)
        if obj["physika_scatter"]!=enabled:
            obj["physika_scatter"] = enabled
            obj.update_tag(refresh={'TIME'})


def medium(name, gas, g, pitch, prior):
    """Reuse the paired shaders only while the volume still matches its recipe."""
    from . import volume
    if prior:
        old,owned,point = prior
        if not owned or old.library or not old.get("physika_generated"):
            return old,None,False,None
        if not old.use_nodes or not isinstance(point,bpy.types.Material) or not point.get("physika_air"):
            return old,None,True,None

    material = bpy.data.materials.new(name)
    material["physika_generated"] = True
    group = volume.shader(material,_ALBEDO[gas],False,pitch)
    shader = next(n for n in group.node_tree.nodes if n.bl_idname=="ShaderNodeVolumePrincipled")
    shader.inputs["Anisotropy"].default_value = g
    if prior:
        # Compare against this Blender's recipe, then discard the template.
        # Even untouched shaders can be shared with hand-authored objects.
        use_samples = (old.cycles.volume_interpolation=='CUBIC'
                       and _recipe(old.node_tree,True)==_recipe(material.node_tree,True))
        nodes = group.node_tree
        bpy.data.materials.remove(material)
        bpy.data.node_groups.remove(nodes)
        if not use_samples:
            return old,None,True,None
        material = old
        group = next(n for n in old.node_tree.nodes if n.type=="GROUP")
    else:
        point = _surface(material,group,g)
    return material,_samples(material,group,point,g),True,point
