# SPDX-License-Identifier: MIT OR Apache-2.0
"""B3 unit tetrahedra. Compare the same loaded cell on CPU and device."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def scene(count, cell="0 1 2 3", viscosity=0):
    rows = [f"B3 1 {4*count} {4*count} {count} 6 60 4 32 0", f"{4*count} 0.001 0 0 0 {viscosity} 0 0"]
    for i in range(count):
        for j,pin in enumerate([1,1,1,0]):
            rows.append(f"{2*i+int(j==1)} {int(j==2)} {int(j==3)} {pin} 0 0")
    for i in range(count):
        for face in [(1,2,3),(0,3,2),(0,1,3),(0,2,1)]:
            rows.append(" ".join(str(4*i+j) for j in face))
    rows.append("30000 0.45 1000")
    for i in range(count):
        rows.append(" ".join(str(4*i+int(j)) for j in cell.split()))
    for _ in range(5):
        rows.append("0 0 0 0 0 -9.81")
        for i in range(count):
            rows.extend([f"{2*i} 0 0",f"{2*i+1} 0 0",f"{2*i} 1 0"])
    return "\n".join(rows)+"\n"


def solve(count,cell=None,viscosity=0):
    with tempfile.TemporaryDirectory() as tmp:
        src,dst,cp = (Path(tmp)/key for key in ("input","raw","checkpoint"))
        src.write_text(scene(count,cell) if cell else scene(count,viscosity=viscosity))
        cmd = [sys.argv[1],src,dst]
        result = subprocess.run(cmd,stderr=subprocess.PIPE)
        if cell:
            assert result.returncode and b"Invalid solid" in result.stderr
            return
        if result.returncode==77:
            sys.exit(77)
        assert not result.returncode,result.stderr
        raw = dst.read_bytes()
        dst.unlink()
        for tick,threads in [(2,4),(5,2)]:
            subprocess.run(cmd+[cp,str(tick),str(threads)],check=True)
            assert dst.read_bytes()==raw[:(tick+1)*48*count]
        z = [struct.unpack_from("<f",raw,len(raw)-48*(count-i)+44)[0] for i in range(count)]
        assert all(.966 < h < 1 for h in z)
        return z


# Stretch one edge by moving its pin. Scaling length and timestep together
# leaves the dimensionless projection unchanged, even at sub-mm scales.
def stretch(scale, fps):
    with tempfile.TemporaryDirectory() as tmp:
        src,dst = Path(tmp)/"input",Path(tmp)/"raw"
        rows = scene(1).splitlines()[:12]
        rows[0] = f"B3 1 4 4 1 2 {fps} 8 8 0"
        rows[1] = f"4 {scale*.01} 0 0 0 0 0 0"
        rows[2:6] = ["0 0 0 0 0 0",f"{scale} 0 0 1 0 0",f"0 {scale} 0 0 0 0",f"0 0 {scale} 0 0 0"]
        rows.extend(["0 0 0 0 0 0",f"{2*scale} 0 0"])
        src.write_text("\n".join(rows)+"\n")
        subprocess.run([sys.argv[1],src,dst],check=True)
        return struct.unpack_from("<f",dst.read_bytes(),48)[0]/scale


reference = stretch(.8, 100)
assert reference > .001 and abs(stretch(.00008, 1e6)-reference)<1e-5


# A large stiffness can overflow the coupled products even with no load.
with tempfile.TemporaryDirectory() as tmp:
    src,dst = Path(tmp)/"input",Path(tmp)/"raw"
    rows = scene(1).splitlines()[:12]
    rows[0] = "B3 1 4 4 1 2 1 4 512 0"
    rows[10] = "1e30 .25 1"
    rows.extend(["0 0 0 0 0 0","0 0 0","1 0 0","0 1 0"])
    src.write_text("\n".join(rows)+"\n")
    subprocess.run([sys.argv[1],src,dst],check=True)
    raw = dst.read_bytes()
    assert len(raw)==96 and raw[:48]==raw[48:]


# Entirely prescribed motion can cross the world origin. A fixed translation
# chosen at rest must not erase the final quarter-metre edge.
with tempfile.TemporaryDirectory() as tmp:
    src,dst = Path(tmp)/"input",Path(tmp)/"raw"
    rows = scene(1).splitlines()[:12]
    rows[0] = "B3 1 4 4 1 2 60 1 32 0"
    rows[2:6] = ["16777216 0 0 1 0 0","16777218 0 0 1 0 0",
                 "16777216 2 0 1 0 0","16777216 0 2 1 0 0"]
    rows.extend(["0 0 0 0 0 0","0 0 0",".25 0 0","0 2 0","0 0 2"])
    src.write_text("\n".join(rows)+"\n")
    subprocess.run([sys.argv[1],src,dst],check=True)
    assert struct.unpack_from("<f",dst.read_bytes(),60)[0] == .25

    # A short translation at a distant origin has a rounded midpoint where
    # both x coordinates become 16777220. Certify the actual linear chord.
    rows[0] = "B3 1 4 4 1 2 60 2 2 0"
    rows[2:6] = ["16777218 0 0 1 0 0","16777220 0 0 1 0 0",
                 "16777218 2 0 1 0 0","16777218 0 2 1 0 0"]
    rows[-4:] = ["16777220 0 0","16777222 0 0","16777220 2 0","16777220 0 2"]
    src.write_text("\n".join(rows)+"\n")
    subprocess.run([sys.argv[1],src,dst],check=True)
    assert struct.unpack_from("<f",dst.read_bytes(),60)[0] == 16777222

    # The same chord remains valid with a compliant strut. Its rest
    # length halves while strength goes to zero. Only the midpoint
    # can report the break, even though the tet needs no subdivision.
    # The longitudinal strut must not break when the interpolated
    # absolute x positions round together. Its relative length stays 2.
    linked = rows[:12]+["L 2", "0 2 4 4294967295 .01 0", "1 2 0 .2 0 0 0",
                        "0 1 4 4294967295 .01 0", "1 2 100 0 0 0 0"]
    linked += rows[12:]+["0 1 0 .2 0 0 0", "1 2 100 0 0 0 0"]
    src.write_text("\n".join(linked)+"\n")
    folder = Path(tmp)/"checkpoint"
    subprocess.run([sys.argv[1],src,dst,folder,"1","1"],check=True)
    event, = (folder/"constraints.txt").read_text().splitlines()
    assert event.split()[:5] == ["0","3","1","1","2"]

    # det=(t-1/3)^2+.0025. If the unsplit chord is inconclusive,
    # the authored thirds certify it, while halves and quarters do not.
    rows[0] = "B3 1 4 4 1 2 60 3 4 0"
    rows[2:6] = ["0 0 0 1 0 0","1 0 0 1 0 0",
                 "0 -.333333333 .05 1 0 0","0 -.05 -.333333333 1 0 0"]
    rows[-4:] = ["0 0 0","1 0 0","0 .666666667 .05","0 -.05 .666666667"]
    src.write_text("\n".join(rows)+"\n")
    subprocess.run([sys.argv[1],src,dst],check=True)
    assert dst.stat().st_size == 96

    # With a minimum at one half the middle third has a negative control.
    # The determinant itself stays strictly positive, even at Max Step.
    rows[0] = "B3 1 4 4 1 2 60 3 3 0"
    rows[4:6] = ["0 -.5 .05 1 0 0","0 -.05 -.5 1 0 0"]
    rows[-2:] = ["0 .5 .05","0 -.05 .5"]
    src.write_text("\n".join(rows)+"\n")
    subprocess.run([sys.argv[1],src,dst],check=True)
    assert dst.stat().st_size == 96


# An undeformed sliver below the sweep margin needs a geometry remedy,
# not time refinement. Reject it before publishing the initial sample.
with tempfile.TemporaryDirectory() as tmp:
    src,dst = Path(tmp)/"input",Path(tmp)/"raw"
    rows = scene(1).splitlines()
    rows[4:6] = ["1 .004 0 1 0 0","1 0 .004 0 0 0"]
    src.write_text("\n".join(rows)+"\n")
    result = subprocess.run([sys.argv[1],src,dst],stderr=subprocess.PIPE)
    assert result.returncode and b"Invalid solid" in result.stderr
    assert not dst.exists() or not dst.stat().st_size


# The two short transverse components cross zero at 1/3 and 2/3.
# Both endpoints are positive. A prescribed inversion cannot be repaired
# by temporal refinement, and the rejected sample must not be published.
with tempfile.TemporaryDirectory() as tmp:
    src,dst = Path(tmp)/"input",Path(tmp)/"raw"
    rows = scene(1).splitlines()[:12]
    rows[0] = "B3 1 4 4 1 2 60 1 32 0"
    rows[4:6] = ["2 .02 0 1 0 0","3 0 .02 1 0 0"]
    rows.extend(["0 0 0 0 0 0","0 0 0","1 0 0","2 -.04 0","3 0 -.01"])
    src.write_text("\n".join(rows)+"\n")
    result = subprocess.run([sys.argv[1],src,dst],stderr=subprocess.PIPE)
    assert result.returncode and b"positive solid volume" in result.stderr
    assert dst.stat().st_size == 48


# The exact end determinant is negative, while a rounded f32 cross
# followed by dot can return +3.999. Refuse the ambiguous orientation.
with tempfile.TemporaryDirectory() as tmp:
    src,dst = Path(tmp)/"input",Path(tmp)/"raw"
    rows = scene(1).splitlines()[:12]
    rows[0] = "B3 1 4 4 1 2 60 1 512 0"
    rows[3:6] = ["1000 -1000 0 1 0 0","4096 4097 4099 1 0 0","0 0 3000 1 0 0"]
    rows.extend(["0 0 0 0 0 0","0 0 0","1 1.0000001192092896 1","4096 4097 4099","4097 4099 4103"])
    src.write_text("\n".join(rows)+"\n")
    result = subprocess.run([sys.argv[1],src,dst],stderr=subprocess.PIPE)
    assert result.returncode and b"positive solid volume" in result.stderr
    assert dst.stat().st_size == 48


solve(1,"0 1 2 2")
solve(1,"0 2 1 3")
host = solve(1)[0]
# Resist shortening against the three fixed corners, including on restart.
damped = solve(1, viscosity=5000)[0]
assert damped > host+.001, (host, damped)
if "--device" in sys.argv:
    assert max(abs(h-host) for h in solve(513))<1e-5
    assert max(abs(h-damped) for h in solve(513, viscosity=5000))<1e-5


# Damped simple shear. Three base vertices fixed, free apex accelerated
# laterally for 0.25 s then unloaded. Restore in the yielding interval.
def residual(plastic):
    lines = scene(1).splitlines()[:12]
    lines[0] = f"B3 1 4 4 1 91 60 12 128 {plastic}"
    lines[1] = "4 .001 0 0 7 0 0 0"
    for i in range(90):
        lines.extend([f"0 0 0 {12 if i < 15 else 0} 0 0", "0 0 0", "1 0 0", "0 1 0"])
    with tempfile.TemporaryDirectory() as tmp:
        src, dst, cp = (Path(tmp)/key for key in ("input", "raw", "checkpoint"))
        src.write_text("\n".join(lines)+"\n")
        cmd = [sys.argv[1], src, dst]
        subprocess.run(cmd, check=True)
        raw = dst.read_bytes()
        dst.unlink()
        for tick, threads in [(13, 4), (90, 2)]:
            subprocess.run(cmd+[cp, str(tick), str(threads)], check=True)
            assert dst.read_bytes() == raw[:(tick+1)*48]
        return struct.unpack_from("<3f", raw, len(raw)-12)


elastic, dent = residual(0), residual(.7)
assert abs(elastic[0]) < .005 and .09 < dent[0] < .13, (elastic, dent)
assert abs(dent[2] - 1) < .02, dent


# Two cells share a fixed face. Sliding the upper apex parallel to that
# face preserves both volumes, even as the upper cell yields. Nodal
# shear can move the free lower apex laterally. Its height measures
# its volume ratio directly, so test that component for bulk strain.
with tempfile.TemporaryDirectory() as tmp:
    src,dst = Path(tmp)/"input",Path(tmp)/"raw"
    rows = ["B3 1 5 6 2 11 60 8 128 1", "5 .001 0 0 0 0 0 0",
            "0 0 0 1 0 0", "1 0 0 1 0 0", "0 1 0 1 0 0", "0 0 1 1 0 0", "0 0 -1 0 0 0",
            "1 2 3", "0 3 2", "0 1 3", "2 1 4", "0 4 1", "0 2 4",
            "30000 .499 1000", "0 1 2 3", "0 2 1 4"]
    for _ in range(10):
        rows.extend(["0 0 0 0 0 0", "0 0 0", "1 0 0", "0 1 0", ".5 0 1"])
    src.write_text("\n".join(rows)+"\n")
    subprocess.run([sys.argv[1],src,dst],check=True)
    raw = dst.read_bytes()
    for tick in range(11):
        assert abs(struct.unpack_from("<f",raw,60*tick+56)[0]+1) < .001
    dst.unlink()
    for tick in (4,10):
        subprocess.run([sys.argv[1],src,dst,Path(tmp)/"cp",str(tick),"2"],check=True)
        assert dst.read_bytes()==raw[:60*(tick+1)]
    # Enabling plastic flow below yield must leave the elastic response unchanged.
    elastic = []
    for plastic in (0,1):
        rows[0] = f"B3 1 5 6 2 11 60 8 128 {plastic}"
        src.write_text(("\n".join(rows)+"\n").replace(".5 0 1", ".01 0 1"))
        dst.unlink()
        subprocess.run([sys.argv[1],src,dst],check=True)
        elastic.append(dst.read_bytes())
    assert elastic[0]==elastic[1]


# Positive cells can share a singular mean gradient. Turn one of two
# vertex-connected cells by a half turn in two positive quarter turns.
for fixed in (True,False):
    with tempfile.TemporaryDirectory() as tmp:
        src,dst = Path(tmp)/"input",Path(tmp)/"raw"
        pins = 7 if fixed else 6
        rows = ["B3 1 7 8 2 3 60 4 128 1", "7 .001 0 0 0 0 0 0"]
        points = ["0 0 0","1 0 0","0 1 0","0 0 1","-1 0 0","0 -1 0","0 0 -1"]
        rows.extend(f"{p} {int(i<pins)} 0 0" for i,p in enumerate(points))
        rows.extend(["1 2 3","0 3 2","0 1 3","0 2 1","5 4 6","0 6 4","0 5 6","0 4 5",
                     "30000 .45 1000","0 1 2 3","0 5 4 6"])
        for a,b in [("0 1 0","-1 0 0"),("-1 0 0","0 -1 0")]:
            rows.extend(["0 0 0 0 0 0",points[0],a,b,*points[3:pins]])
        src.write_text("\n".join(rows)+"\n")
        subprocess.run([sys.argv[1],src,dst],check=True)
        assert struct.unpack_from("<3f",dst.read_bytes(),2*84+12)==(-1.,0.,0.)


# A small cell lands tip first from two metres. The finite pressure at
# collapse used to let the opposite face overtake the tip at Max Step.
with tempfile.TemporaryDirectory() as tmp:
    src,dst = Path(tmp)/"input",Path(tmp)/"raw"
    floor = ["-2 -2 0","2 -2 0","0 2 0"]
    rows = ["B3 2 7 5 1 32 32 20 300 0","4 .000001 0 0 .158 5.7 0 0","3 .02 158 0",
            "-.02 .02 2.02 0 0 0",".02 .02 2.02 0 0 0","0 -.02 2.02 0 0 0",
            "0 0 2 0 0 0",*floor,"1 2 3","0 3 2","0 1 3","0 2 1","4 5 6",
            "273675 .25 25133","0 1 2 3"]
    rows += ["0 0 0 0 0 -9.81 0 0 0 0 0 0",*floor]*31
    src.write_text("\n".join(rows)+"\n")
    subprocess.run([sys.argv[1],src,dst],check=True)
    heights = [min(frame[2:12:3]) for frame in struct.iter_unpack("<21f",dst.read_bytes())]
    assert len(heights)==32 and .0199 < min(heights) < .04 and max(heights[23:]) > .05

    # In free flight, translating more than three edge lengths per
    # frame still needs only the material clock. End before contact.
    rows[0] = "B3 2 7 5 1 20 32 20 20 0"
    rows[1] = "4 .000001 0 0 0 5.7 0 0"
    src.write_text("\n".join(rows[:-12*4])+"\n")
    dst.unlink()
    subprocess.run([sys.argv[1],src,dst],check=True)
    tip = struct.unpack_from("<f",dst.read_bytes(),(19*21+11)*4)[0]
    assert abs(tip-(2-4.905*(19/32)**2)) < .01


# Shrinking both transverse axes below float epsilon rounds I+grad(u)
# to rank one. The free axial point has no pressure direction. The
# second cell keeps the origin centred so the pin samples stay distinct.
with tempfile.TemporaryDirectory() as tmp:
    src,dst = Path(tmp)/"input",Path(tmp)/"raw"
    fixed = ["-1 0 0","0 -1 0","0 0 -1"]
    rows = ["B3 1 7 8 2 29 1000000 1 4 0","7 .001 0 0 0 0 0 0",
            "0 0 0 1 0 0","1 0 0 0 0 0","0 1 0 1 0 0","0 0 1 1 0 0",
            *(p+" 1 0 0" for p in fixed),"1 2 3","0 3 2","0 1 3","0 2 1",
            "5 4 6","0 6 4","0 5 6","0 4 5","30000 .45 1000","0 1 2 3","0 5 4 6"]
    for i in range(1,29):
        h = 2.**-i
        rows.extend(["0 0 0 0 0 0","0 0 0",f"0 {h} 0",f"0 0 {h}",*fixed])
    src.write_text("\n".join(rows)+"\n")
    subprocess.run([sys.argv[1],src,dst],check=True)
    assert dst.stat().st_size == 29*84
