import bpy
context = bpy.context

context.cloth.settings.quality = 5
context.cloth.settings.mass = 0.45
context.cloth.settings.tension_stiffness = 14
context.cloth.settings.compression_stiffness = 14
context.cloth.settings.shear_stiffness = 10
context.cloth.settings.bending_stiffness = 0.1
context.cloth.settings.tension_damping = 5
context.cloth.settings.compression_damping = 5
context.cloth.settings.shear_damping = 5
context.cloth.settings.air_damping = 1
