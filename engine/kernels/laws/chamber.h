// SPDX-License-Identifier: MIT OR Apache-2.0
// Law 14. Read by Slang and C++, so only what both know.
// Boyle (1662): pressure times volume stays the same. The shell holds as much gas as presses with `scale` at the target volume, and
// `scale` presses on it from outside. Blender's first frame agrees from a tenth to ten times the target volume, within 1%
// (pressure.py).
#pragma once

// Pa, inside above outside, of a closed shell that holds `volume` m3.
// scale: Pressure Scale, Pa. offset: Pressure, in units of scale. target: m3 at which only the offset is left, 0: volume doesn't count.
inline float chamberPressure(float scale,float offset,float target,float volume) {
    return target>0 ? scale*(offset+(target-volume)/volume) : scale*offset;
}
// How much that falls as the volume grows, Pa/m3, never below 0.
inline float chamberStiffness(float scale,float offset,float target,float volume) {
    return target>0 ? scale*(target/volume)/volume : 0;
}
