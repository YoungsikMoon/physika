// SPDX-License-Identifier: MIT OR Apache-2.0
// Laws 12 and 13: what a gas source of an imported domain does to a cell that it covers.

// Law 12. Excess K. An absolute smoke inlet prescribes the carrier temperature.
// Its spatial mask sets the smoke concentration, not a second dilution of
// the buoyancy. At .087, .492 and .996 coverage gas.py measures the same
// contrast from the first sample. The last covering inlet sets the target.
// A burner mixes its feed before the reaction supplies heat. Rate sources
// also mix over their actual exposure, from the state before all inlets.
float inletHeat(float now,float source,float coverage,float dt,bool prescribed) {
    if(prescribed || coverage>=1) return source;
    return lerp(now,source,1-pow(1-coverage,24*dt));
}
// Law 13. How much of its burning a cell's fuel still has ahead of it, 0 to 1. At the rim of a source fresh fuel has begun to burn: measured
// (gas.py) is a flame of .320, .610, .843, .971 over a coverage of .054, .209, .463, .764. That is a quarter of a circle,
// sqrt(1-(1-coverage)^2), and the flame is the root of what this returns. Fuel that has more ahead of it, since it comes from the middle of
// the source, keeps that: a flame leaves the rim with .95 (flame.py), as bright as inside. Of a weak source the fresh share counts.
// left: before this source. fresh: the share of the cell's fuel that has just come from it, 0 to 1. coverage: 0 to 1.
float inletReaction(float left,float fresh,float coverage) {
    return left+fresh*max(0.,coverage*(2-coverage)-left);
}
