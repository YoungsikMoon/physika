# SPDX-License-Identifier: GPL-3.0-or-later
import bpy

NAME = 'liquid.wetness'


def _finish():
    """Editable response on a receiver copy. All original dry inputs pass through."""
    tree = bpy.data.node_groups.new('Wet surface', 'ShaderNodeTree')
    tree[NAME] = True

    def node(kind, x, y):
        n = tree.nodes.new(kind)
        n.location = (x, y)
        return n

    link = tree.links.new
    for name in ('Base Color', 'Coat Weight', 'Coat Roughness', 'Coat IOR', 'Specular IOR Level', 'Coat Normal'):
        for side in ('INPUT', 'OUTPUT'):
            kind = {'Base Color': 'Color', 'Coat Normal': 'Vector'}.get(name, 'Float')
            socket = tree.interface.new_socket(name=name, in_out=side, socket_type='NodeSocket' + kind)
            if kind == 'Vector' and side == 'INPUT':
                socket.hide_value = True
    normal = tree.interface.new_socket(name='Surface Normal', in_out='INPUT', socket_type='NodeSocketVector')
    normal.hide_value = True
    for name, value in [('Height', .5), ('Relief (mm)', .8), ('Wet brightness', .36), ('Film roughness', .18)]:
        s = tree.interface.new_socket(name=name, in_out='INPUT', socket_type='NodeSocketFloat')
        s.min_value, s.max_value, s.default_value = 0, 10 if name == 'Relief (mm)' else 1, value
    dry = node('NodeGroupInput', -520, 0)
    result = node('NodeGroupOutput', 560, 0)
    field = node('ShaderNodeAttribute', -730, 280)
    field.attribute_name = NAME
    separate = node('ShaderNodeSeparateColor', -510, 280)
    link(field.outputs['Color'], separate.inputs[0])
    stain, film, contact = separate.outputs[:3]
    # The photographed grain and small pores change the wetting front, but
    # neither can create a mark on a dry surface. Use object-space coordinates.
    coord = node('ShaderNodeTexCoord', -1150, 900)
    noise = node('ShaderNodeTexNoise', -940, 900)
    link(coord.outputs['Object'], noise.inputs['Vector'])
    noise.inputs['Scale'].default_value = 210
    noise.inputs['Detail'].default_value = 3
    pigment = node('ShaderNodeRGBToBW', -700, 690)
    link(dry.outputs['Base Color'], pigment.inputs[0])
    grain = node('ShaderNodeMath', -490, 720)
    grain.operation = 'MULTIPLY_ADD'
    link(pigment.outputs[0], grain.inputs[0])
    grain.inputs[1].default_value = 1.6
    link(noise.outputs['Fac'], grain.inputs[2])
    front = node('ShaderNodeMixRGB', -240, 650)
    front.blend_type = 'OVERLAY'
    front.inputs[0].default_value = .86
    link(stain, front.inputs[1])
    link(grain.outputs[0], front.inputs[2])
    front.use_clamp = True
    stain = front.outputs[0]

    def math(op, x, y, *values, clamp=False):
        n = node('ShaderNodeMath', x, y)
        n.operation = op
        n.use_clamp = clamp
        for socket, value in zip(n.inputs, values):
            if isinstance(value, float):
                socket.default_value = value
            else:
                link(value, socket)
        return n.outputs[0]

    # The light fibres keep more of their dry brightness than dark pores.
    contrast = math('MULTIPLY_ADD', -220, 970, pigment.outputs[0], -.92, 1., clamp=True)
    stain = math('MULTIPLY', 0, 680, stain, contrast)
    dark = node('ShaderNodeMixRGB', 260, 370)
    dark.blend_type = 'MULTIPLY'
    link(stain, dark.inputs[0])
    link(dry.outputs['Base Color'], dark.inputs[1])
    link(dry.outputs['Wet brightness'], dark.inputs[2])
    link(dark.outputs[0], result.inputs['Base Color'])

    def mix(y, fac, a, b):
        n = node('ShaderNodeMix', 220 if y != 100 else -70, y)
        n.data_type = 'FLOAT'
        for i, value in ((0, fac), (2, a), (3, b)):
            if isinstance(value, float):
                n.inputs[i].default_value = value
            else:
                link(value, n.inputs[i])
        return n.outputs[0]

    # The same amount of water sits deeper in a joint than on a ridge.
    # Centre height around mid-grey and retain a small pore-scale variation.
    pores = math('MULTIPLY', -1280, -490, noise.outputs['Fac'], .33)
    height = math('MULTIPLY_ADD', -1070, -490, dry.outputs['Height'], .67, pores)
    valley = math('MULTIPLY_ADD', -870, -490, height, -2.8, 1.82, clamp=True)
    thickness = math('MULTIPLY_ADD', -670, -490, valley, .48, .025)
    depth = math('MULTIPLY', -470, -490, thickness, film)
    coverage = math('MULTIPLY', -250, -260, depth, 5., clamp=True)
    # Level the relief progressively, using millimetres for both inputs.
    total = math('ADD', -470, -740, dry.outputs['Relief (mm)'], depth)
    level = math('DIVIDE', -260, -740, depth, total)
    geometry = node('ShaderNodeNewGeometry', -680, -1010)

    def blend_normal(x, y, fac, a, b):
        n = node('ShaderNodeMix', x, y)
        n.data_type = 'VECTOR'
        link(fac, n.inputs[0])
        link(a, n.inputs[4])
        link(b, n.inputs[5])
        return n.outputs[1]

    relief = blend_normal(-50, -1000, level, dry.outputs['Surface Normal'], geometry.outputs['Normal'])
    rim = node('ShaderNodeBump', 170, -1000)
    rim.inputs['Distance'].default_value = .000075
    link(noise.outputs['Fac'], rim.inputs['Height'])
    link(relief, rim.inputs['Normal'])
    normal = blend_normal(385, -1000, coverage, dry.outputs['Coat Normal'], rim.outputs[0])
    link(normal, result.inputs['Coat Normal'])
    film = coverage
    # Suppress the buried specular lobe only under current water.
    weight = mix(100, stain, dry.outputs['Coat Weight'], 0.)
    link(mix(80, film, weight, 1.), result.inputs['Coat Weight'])
    link(mix(-170, film, dry.outputs['Coat Roughness'], dry.outputs['Film roughness']),
         result.inputs['Coat Roughness'])
    link(mix(-420, film, dry.outputs['Coat IOR'], 1.333), result.inputs['Coat IOR'])
    link(mix(-670, contact, dry.outputs['Specular IOR Level'], 0.), result.inputs['Specular IOR Level'])
    return tree


def coat(material):
    if not material or not material.is_editable or not material.use_nodes or material.node_tree.animation_data:
        return
    tree = material.node_tree
    # Respect custom shaders and materials already using the field.
    if any((n.type == 'ATTRIBUTE' and n.attribute_name == NAME) or
           (n.type == 'GROUP' and n.node_tree and n.node_tree.get(NAME)) for n in tree.nodes):
        return
    outputs = [n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output]
    if len(outputs) != 1 or not outputs[0].inputs['Surface'].is_linked:
        return
    shader = outputs[0].inputs['Surface'].links[0].from_node
    if shader.type != 'BSDF_PRINCIPLED':
        return
    group = tree.nodes.new('ShaderNodeGroup')
    group.node_tree = _finish()
    group.label = 'Wetness'
    group.width = 210
    group.parent = shader.parent
    group.location = (shader.location.x - 240, shader.location.y)
    normal = shader.inputs['Normal']
    if not normal.is_linked or not shader.inputs['Coat Normal'].is_linked:
        geometry = tree.nodes.new('ShaderNodeNewGeometry')
        geometry.parent = group.parent
        geometry.location = (group.location.x - 210, group.location.y - 380)
    if normal.is_linked:
        source = normal.links[0]
        tree.links.new(source.from_socket, group.inputs['Surface Normal'])
        group.inputs['Film roughness'].default_value = .11
        bump = source.from_node
        if bump.type == 'BUMP' and bump.inputs['Height'].is_linked:
            tree.links.new(bump.inputs['Height'].links[0].from_socket, group.inputs['Height'])
            scale = bump.inputs['Distance'].default_value * bump.inputs['Strength'].default_value
            group.inputs['Relief (mm)'].default_value = max(.05, min(10., scale * 1000.))
    else:
        tree.links.new(geometry.outputs['Normal'], group.inputs['Surface Normal'])
    for output in group.outputs:
        target = shader.inputs[output.name]
        source = group.inputs[output.name]
        if target.is_linked:
            tree.links.new(target.links[0].from_socket, source)
        elif output.name == 'Coat Normal':
            # Principled's unconnected coat is independent of the base bump.
            tree.links.new(geometry.outputs['Normal'], source)
        else:
            source.default_value = target.default_value
        tree.links.new(output, target)
    return group
