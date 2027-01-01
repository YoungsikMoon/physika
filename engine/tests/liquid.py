# SPDX-License-Identifier: MIT OR Apache-2.0
import json
import math
import os
import shutil
import signal
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

# Reuse the compiled Vulkan pipelines across independent studies and bakes. Each
# request starts with empty marker state. Keep the standalone device probe
# and expected failures in separate processes (errors close the pipe).
with tempfile.TemporaryDirectory() as directory, subprocess.Popen(
        [sys.argv[2],"--worker-v1"],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as runner:
    def request(command,source,target):
        runner.stdin.write(command+b"\0"+str(source).encode()+b"\0"+str(target).encode()+b"\0")
        runner.stdin.flush()
        lines=[]
        for line in runner.stdout:
            if line.strip()==b"END":
                return b"".join(lines).decode()
            lines.append(line)
        raise AssertionError(b"".join(lines))

    def run_study():
        return request(b"study",src,dst)

    src, dst = (Path(directory)/name for name in ("input","output"))
    for source in (src, dst):
        dst.write_bytes(b"previous result")
        result = subprocess.run([sys.argv[1], source, dst], capture_output=True)
        assert result.returncode and dst.read_bytes() == b"previous result", source
    floor = (0,0,-1,0,5,5,1,0,0,0,0,0)
    # Free fall on a negative tile seam, plus a marker approaching the floor.
    src.write_bytes(struct.pack("<4f2I28f",.1,1e-6,1/24,1000,2,1,
                                -.8,0,2,1,0,0,0,0, .5,0,.023,1,0,0,-2,0, *floor))
    # A killed writer can leave its partial result. A retry must neither
    # trust nor remove that file. Only a live writer owns the output.
    abandoned = dst.with_suffix(".tmp")
    abandoned.mkdir()
    partial = abandoned/"result"
    partial.write_bytes(b"unfinished")
    # A lock file may already exist, for example after a POSIX bake.
    sidecar = dst.with_suffix(".lock")
    sidecar.write_bytes(b"existing file")
    if sys.platform == "linux":
        import fcntl
        with sidecar.open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            busy = subprocess.run([sys.argv[1],src,dst],capture_output=True)
            assert busy.returncode and b"liquid.lock" in busy.stderr and dst.read_bytes() == b"previous result"
    run = subprocess.run([sys.argv[1],src,dst],capture_output=True,text=True)
    assert partial.read_bytes() == b"unfinished"
    assert sidecar.read_bytes() == b"existing file"
    if run.returncode==77:
        sys.exit(77)
    assert run.returncode==0,run.stderr

    # The preview uses the same initial fill and pressure support as admission.
    # An oversized level must not hide the alternatives on the same card.
    def allocation(h):
        return dict(voxel=h, boxes=[dict(center=[0,0,0], velocity=[0,0,0],
                    size=[.3,.3,.3], behavior="GEOMETRY")], apic=0, secondary=0, viscosity=0)

    estimate = json.loads(subprocess.check_output([sys.argv[2], "--liquid-plan"],
        input=json.dumps(dict(small=allocation(.01), fine=allocation(.005),
                              overflow=allocation(.0001))).encode()))
    assert estimate["budget"] and estimate["binding"] and estimate["identity"]
    plans = estimate["levels"]
    assert plans["fine"]["bytes"] > plans["small"]["bytes"] >= plans["small"]["largest"] > 0
    assert "32-bit" in plans["overflow"]["error"]

    data = dst.read_bytes()
    n,*p = struct.unpack("<I16f",data)
    assert n==2 and all(map(math.isfinite,p))
    assert abs(p[0]+.8)<.001 and abs(p[6]+9.81/24)<.01 and 1.98<p[2]<2
    assert p[10]>=.02 and p[14]>=-.01, p
    if os.name == "posix":
        # The next writer needs the same access to a newly created
        # sidecar as to the study itself, including group access.
        sidecar.unlink()
        dst.parent.chmod(0o770)
        subprocess.run([sys.argv[1],src,dst],check=True,umask=0o002)
        assert sidecar.stat().st_mode & 0o060 == 0o060, oct(sidecar.stat().st_mode)
        sidecar.chmod(0)
        if not os.access(sidecar, os.R_OK | os.W_OK):
            denied = subprocess.run([sys.argv[1],src,dst],capture_output=True)
            assert denied.returncode and b"permission" in denied.stderr.lower(), denied.stderr
        sidecar.chmod(0o660)
        assert data==dst.read_bytes()
    dst.write_bytes(b"previous result")
    run_study()
    assert data==dst.read_bytes()

    # A quarter marker does not wet a pressure cell. Its normal impulse
    # and moment must arrive at the floor exactly once, both on initial
    # push-out and on impact during the sweep.
    h,dt=.04,1/60
    for z in (.008,.024):
        src.write_bytes(struct.pack("<4f2I20f",h,0,dt,1000,1,1,.2,0,z,.25,0,0,-1,0,*floor))
        study=run_study()
        marker=struct.unpack("<8f",dst.read_bytes()[4:])
        load=next(line.split() for line in study.splitlines() if line.startswith("TRACTION "))
        j=1000*(h/2)**3*.25*(-1-9.81*dt-marker[6])
        assert abs(marker[6])<1e-6,marker
        assert math.isclose(float(load[4]),j,abs_tol=1e-8),(j,load)
        assert math.isclose(float(load[6]),-.2*j,abs_tol=1e-8),(j,load)

    # The wall separates x=0 from x=h. The normal face at x=h/2 is
    # visible to the quarter marker on the right. Compression on the
    # left must not reach that sample through the closed pressure link.
    h=.1
    sheet=(.025,0,1,0,.005,1,1,0,0,0,0,0)
    for x in (-.1,-.075):
        src.write_bytes(struct.pack("<4f2I28f",h,0,1/120,1000,2,1,
                                    x,0,1,24,0,0,0,0,.075,0,1,.25,0,0,0,0,*sheet))
        run_study()
        left,right=struct.iter_unpack("<8f",dst.read_bytes()[4:])
        assert abs(right[4])<1e-6,(left,right)
        # The centred packet expands symmetrically. The offset packet
        # must accelerate on its own side, so a dead solve cannot pass.
        if x==-.075:
            assert left[4]<-1e-5,left

    # A quarter marker sees a sealed x-face with weight .95. Only
    # contact may clip it. No pressure cell is wet on either side.
    src.write_bytes(struct.pack("<4f2I20f",h,0,.01,1000,1,1,
                                .055,0,1,.25,-1,0,0,0,*sheet))
    study=run_study()
    marker=struct.unpack("<8f",dst.read_bytes()[4:])
    wall=float(next(l for l in study.splitlines() if l.startswith("TRACTION ")).split()[2])
    assert abs(marker[4])<1.e-6 and abs(marker[0]-.052)<1.e-6,marker
    assert abs(wall-1000*(h/2)**3*.25*(-1-marker[4]))<1.e-7,(wall,marker)

    # Both time strata of this horizontal jet hit the plate during
    # their birth sweep. Gravity is tangential. Keep the stream below
    # the pressure threshold so each frame must carry exactly Q*rho*v.
    dt=.01
    flux=1000*(h/2)**3*.0625/dt
    for start in (.053,.023):
        src.write_bytes(struct.pack("<4f2I20f",h,0,dt,1000,1,1,
                                    start,0,1,.0625,-1,0,0,1,*sheet)*10)
        study=run_study()
        force=[float(l.split()[2])/dt for l in study.splitlines() if l.startswith("TRACTION ")]
        # A nozzle buried inside the plate cannot inject water or force.
        expected=-flux if start>.03 else 0.
        assert len(force)==10 and all(abs(f-expected)<1.e-5 for f in force),force
        if not expected:
            assert dst.read_bytes()==bytes(4*len(force)), "buried stream emitted water"

    # A rejected nozzle also needs no exit from a sealed gap.
    left=(-1,0,1,0,1,5,5,0,0,0,0,0)
    right=(1.01,0,1,0,1,5,5,0,0,0,0,0)
    src.write_bytes(struct.pack("<4f2I8f24f",h,0,dt,1000,1,2,
                                -.001,0,1,.0625,-1,0,0,1,*left,*right))
    run_study()
    assert dst.read_bytes()==bytes(4)

    # The deposit at x=6 wets the buried centre at the end of the
    # tile (x=7). Its positive flux face belongs to the next tile.
    h=.125
    cloud=b"".join(struct.pack("<8f",x*h,y*h,z*h,1,0,0,0,0)
                   for x in (5.625,5.875) for y in (3.875,4.125) for z in (3.875,4.125))
    wall=(7.75*h,4*h,4*h,0,h,3*h,3*h,0,0,0,0,0)
    src.write_bytes(struct.pack("<4f2I",h,0,1/240,1000,8,1)+cloud+struct.pack("<12f",*wall))
    run_study()
    n,*p=struct.unpack("<I64f",dst.read_bytes())
    assert n==8 and all(map(math.isfinite,p))

    # Two adjacent staggered samples carry opposite tangential velocities.
    # Quarter markers keep the pair below the pressure threshold. The
    # antisymmetric mode of this two-node Laplacian has eigenvalue 2/h².
    # The largest coefficient used to require 150 explicit substeps.
    h,dt=.02,.01
    for nu in (0.,.007,1.):
        pair=b"".join(struct.pack("<8f",h/2,k*h,1,.25,v,0,0,0)
                      for k,v in enumerate((.1,-.1)))
        src.write_bytes(struct.pack("<4f2I",h,nu,dt,1000,2,1)+pair+struct.pack("<12f",*floor))
        run_study()
        left,right=struct.iter_unpack("<8f",dst.read_bytes()[4:])
        expected=.1/(1+2*nu*dt/h**2)
        assert abs(left[4]-expected)<1e-5 and abs(right[4]+expected)<1e-5,(nu,left,right)
        assert abs(left[0]-h/2-expected*dt)<1e-6 and abs(right[0]-h/2+expected*dt)<1e-6
        assert abs(left[6]+9.81*dt)<1e-5 and abs(right[6]+9.81*dt)<1e-5

    # With hat weights (3/4,1/4) and their mirror, a deposit and gather
    # preserves uniform translation and scales antisymmetric shear by 1/4.
    # Only (1-1/4)^2 of that shear is subject to residual relaxation.
    pair=b"".join(struct.pack("<8f",h/2,y*h,1,.25,v,0,0,0)
                  for y,v in ((.25,.3),(.75,.1)))
    src.write_bytes(struct.pack("<4f2I",h,0,dt,1000,2,1)+pair+struct.pack("<12f",*floor))
    run_study()
    left,right=struct.iter_unpack("<8f",dst.read_bytes()[4:])
    wave=math.sqrt(3)*math.pi/h
    retention=math.exp(-2*dt*math.sqrt(wave*(9.81+.072*wave**2/1000)))
    assert abs(left[4]+right[4]-.4)<1e-6,(left,right)
    assert abs(left[4]-.2-.1*(1-(1-retention)*.75**2))<1e-6,(left,right)

    # A subcell plate halfway between the two tangential samples
    # imposes a half-cell wall distance even with both centres outside.
    # Exchange moving and fixed roles. The same lost fluid impulse
    # acts on the plate, 20 cm above its centre, with reversed sign.
    for speed in (0.,.1):
        sheet=(0,h/2,.8,0,1,.001,1,0,speed,0,0,0)
        pair=b"".join(struct.pack("<8f",h/2,k*h,1,.25,.1-speed,0,0,0) for k in range(2))
        src.write_bytes(struct.pack("<4f2I",h,.02,dt,1000,2,1)+pair+struct.pack("<12f",*sheet))
        result=run_study()
        left,right=struct.iter_unpack("<8f",dst.read_bytes()[4:])
        load=next(line.split() for line in result.splitlines() if line.startswith("TRACTION "))
        impulse,torque=float(load[2]),float(load[6])
        expected=1000*(h/2)**3*.25*(2*(.1-speed)-left[4]-right[4])
        assert math.isclose(impulse,expected,abs_tol=1e-8),(impulse,expected)
        assert math.isclose(torque,.2*expected,abs_tol=1e-8),(torque,expected)
        assert abs(left[4]-.05)<1e-5 and abs(right[4]-.05)<1e-5,(left,right)

    # A compact moving box occupies the y link and straddles the
    # boundary of the z link. Both contribute tangential shear.
    # The x sample's owning centre is beyond the 1.22 h point query.
    plate=(-.375*h-.1*dt,.5*h,1+.375*h,0,.001,.001,.001,0,.1,0,0,0)
    src.write_bytes(struct.pack("<4f2I20f",h,.02,dt,1000,1,1,h/2,0,1,.25,0,0,0,0,*plate))
    run_study()
    marker=struct.unpack("<8f",dst.read_bytes()[4:])
    fraction=(2*plate[4]/h)**3
    drag=.02*dt/h**2*(fraction+.5*fraction)/1.22
    assert abs(marker[4]-.1*drag/(1+drag))<1e-7,marker

    # Mirror the patch and its velocity about the staggered x sample.
    # The two equally covered patches must exert no net shear.
    mirror=(h-plate[0],*plate[1:8],-.1,0,0,0)
    src.write_bytes(struct.pack("<4f2I32f",h,.02,dt,1000,1,2,h/2,0,1,.25,0,0,0,0,*plate,*mirror))
    run_study()
    marker=struct.unpack("<8f",dst.read_bytes()[4:])
    assert abs(marker[4])<1e-6,marker

    # Excess volume should generate the same expansion velocity when
    # distant spray forces a shorter step. Overfill a single wet cell.
    packet = b"".join(struct.pack("<8f", x, y, 1+z, 1, 0, 0, 0, 0)
                      for x in (-.025,.025) for y in (-.025,.025) for z in (-.025,.025))
    speeds = []
    for dt in (1/48,1/192):
        src.write_bytes(struct.pack("<4f2I",.1,0.,dt,1000,32,1) + packet*4 +
                        struct.pack("<12f",*floor))
        run_study()
        _,*first = struct.unpack_from("<I8f",dst.read_bytes())
        speeds.append(-first[4])
    assert min(speeds)>.01 and abs(speeds[0]-speeds[1])<.001,speeds

    # A high-weight isolated packet cannot exchange multiple cell
    # volumes with a neighbour merely because its density error is large.
    dense = b"".join(struct.pack("<8f", x, y, 1+z, 64, 0, 0, 0, 0)
                     for x in (-.025,.025) for y in (-.025,.025) for z in (-.025,.025))
    src.write_bytes(struct.pack("<4f2I",.1,0.,1/24,1000,8,1) + dense + struct.pack("<12f",*floor))
    run_study()
    water = list(struct.iter_unpack("<8f",dst.read_bytes()[4:]))
    assert len(water)==8
    for marker in water:
        assert 0 < math.copysign(1,marker[0])*marker[4]/24 <= .1, marker

    # Sealed pair. The cell on the right is already full. Forcing
    # additional water into it collapses both markers onto the wall.
    h=.05
    walls=[]
    for a in range(3):
        for side in (-1,1):
            p=[h/2,0.,0.]
            p[a]+=side*(h if a==0 else h/2)+side*.05
            w=[1.,1.,1.]
            w[a]=.05
            walls.append((*p,0,*w,0,0,0,0,0))
    points=[(0,0,0,32,0,0,0,0),(.045,0,0,4,0,0,0,0),(.055,0,0,4,0,0,0,0)]
    src.write_bytes(struct.pack("<4f2I",h,0,.1,1000,3,6)
                    +b"".join(struct.pack("<8f",*q) for q in points)
                    +b"".join(struct.pack("<12f",*w) for w in walls))
    run_study()
    water = list(struct.iter_unpack("<8f",dst.read_bytes()[4:]))
    assert len(water)==3 and abs(water[2][0]-water[1][0]-.01)<1e-5,water

    # Open the positive end and leave a full cell between the
    # overfilled donor and the free surface. It must transmit flow.
    walls.pop(1)
    points=[(0,0,0,16,0,0,0,0),(.05,0,0,8,0,0,0,0),(.1,0,0,6,0,0,0,0)]
    src.write_bytes(struct.pack("<4f2I",h,0,.02,1000,3,5)
                    +b"".join(struct.pack("<8f",*q) for q in points)
                    +b"".join(struct.pack("<12f",*w) for w in walls))
    run_study()
    water=list(struct.iter_unpack("<8f",dst.read_bytes()[4:]))
    assert water[1][0]>.05 and water[2][0]>.1,water

    # The far end of a packed channel has only one outlet. More
    # upstream donors must not multiply the allowed outlet travel.
    points = [(i*h,0,0,64,0,0,0,0) for i in range(16)]
    src.write_bytes(struct.pack("<4f2I",h,0,.02,1000,len(points),5)
                    +b"".join(struct.pack("<8f",*q) for q in points)
                    +b"".join(struct.pack("<12f",*w) for w in walls))
    run_study()
    water=list(struct.iter_unpack("<8f",dst.read_bytes()[4:]))
    assert len(water)==len(points) and 0 < max(q[4] for q in water)*.02 <= h

    # The last cell does not own the outlet. Compression throughout the
    # column should relax, including the marker at the sealed end.
    assert water[0][4] > 0 and water[0][4] < water[-1][4],water

    # An overfilled cell behind a bend cannot see any dry cell along
    # its three axes. Pressure can still relieve it through the elbow.
    h = .05
    walls = [(0,0,z,0,.4,.4,.05,0,0,0,0,0) for z in (-.075,.075)]
    walls.extend([(-.075,0,0,0,.05,.4,.4,0,0,0,0,0),
                  (.175,0,0,0,.05,.4,.4,0,0,0,0,0),
                  (0,-.075,0,0,.4,.05,.4,0,0,0,0,0),
                  (-.025,.225,0,0,.1,.2,.4,0,0,0,0,0)])
    points = [(x*h,y*h,0,16 if x==0 else 8,0,0,0,0)
              for x,y in ((0,0),(1,0),(2,0),(2,1),(2,2))]
    src.write_bytes(struct.pack("<4f2I",h,0,.02,1000,len(points),len(walls))
                    +b"".join(struct.pack("<8f",*q) for q in points)
                    +b"".join(struct.pack("<12f",*w) for w in walls))
    run_study()
    water = list(struct.iter_unpack("<8f",dst.read_bytes()[4:]))
    # One cell of excess gives h times the density relaxation rate.
    # The donor samples a closed face behind it. The outlet has both
    # faces open. Require substantial transport at both ends of the bend.
    speed = .5*math.sqrt(9.81*h+.072/(1000*h))
    assert water[0][4] > speed/4 and water[-1][5] > speed/2, water

    # Balanced fill errors in adjacent layers should redistribute water
    # without lifting the surface. The thin tank has dry grid centres
    # immediately outside, separated from the pool by fully blocked faces.
    walls = [(0,0,-.1,0,2,2,.1,0,0,0,0,0)]
    for side in (-1,1):
        walls.extend([(.355*side,0,.5,0,.005,.4,.5,0,0,0,0,0),
                      (0,.355*side,.5,0,.4,.005,.5,0,0,0,0,0)])
    pool = []
    for x in range(-3,4):
        for y in range(-3,4):
            # At the wall only this fraction of the linear kernel is
            # accessible, including the 0.22-cell marker clearance.
            fraction = 1-.5*(.5+.22)**2 if max(abs(x),abs(y))==3 else 1.
            for z in range(1,7):
                fill = 1.1 if z==2 else .9*fraction if z==3 else 1.
                pool.append((.1*x,.1*y,.1*z,8*fill,0,0,0,0))
    src.write_bytes(struct.pack("<4f2I",.1,0.,1/24,1000,len(pool),len(walls))
                    + b"".join(struct.pack("<8f",*row) for row in pool)
                    + b"".join(struct.pack("<12f",*row) for row in walls))
    projection=run_study()
    _,tick,error,discarded=next(line.split() for line in projection.splitlines()
                               if line.startswith("PROJECTION "))
    assert tick=="1" and float(error)<1e-3 and float(discarded)<1e-5,projection
    water = list(struct.iter_unpack("<8f",dst.read_bytes()[4:]))[:len(pool)]
    # The central pressure imbalance is only 12% of the gravity kick.
    # Near balance the drift must follow the projected velocity to
    # first order. Using half of it pumps energy into surface waves.
    center = next(q for p,q in zip(pool,water) if p[:3]==(0,0,.2))
    assert center[6] > .02 and math.isclose(24*(center[2]-.2),center[6],rel_tol=.01), center
    assert sum(p[6] for p in water[1::6])/49 > .02
    assert abs(sum(p[6] for p in water[5::6])/49) < .005

    # A level surface through grid centres deposits exactly half fill.
    # Roundoff must not switch a column between ballistic and supported.
    # Put all five solid planes directly on grid centres as well.
    h=1/16
    # The imported domain instead places walls half a cell off-grid.
    # Corner marker support then clips along all three axes.
    # Also put a thin floor just below the vertical MAC sample.
    # Both centres are outside the plate, but it supports the column.
    # In the last case the side wall is nearer than the floor at
    # both ends of a vertical link. It cannot support the column.
    for offset,side,base,half in ((0,7,0,1),(.5,7.5,-.5,1),
                                  (.5,7.5,.4,.05),(.5,7.49,.495,.003)):
        span=range(-12-int(2*offset),12+int(2*offset))
        tank=[(0,0,base*h,0,1,1,half*h,0,0,0,0,0)]
        for sign in (-1,1):
            tank.extend([(side*h*sign,0,.5,0,h,1,.5,0,0,0,0,0),
                         (0,side*h*sign,.5,0,1,h,.5,0,0,0,0,0)])
        water=b"".join(struct.pack("<8f",(x+.5)*h/2,(y+.5)*h/2,(z+.5)*h/2+(1-offset)*h,1,0,0,0,0)
                       for x in span for y in span for z in range(12))
        boxes=b"".join(struct.pack("<12f",*row) for row in tank)
        src.write_bytes(b"".join(struct.pack("<4f2I",h,1e-6,1/24,1000,len(water)//32 if not k else 0,len(tank))
                                 +(water if not k else b"")+boxes for k in range(12)))
        run_study()
        with dst.open("rb") as frames:
            for k in range(12):
                n,=struct.unpack("<I",frames.read(4))
                assert n*32==len(water)
                peak=max(math.hypot(*p[4:7]) for p in struct.iter_unpack("<8f",frames.read(32*n)))
                # At zero offset the top corner extends diagonally
                # from another column. Its pressure head must agree.
                assert peak < (1.e-4 if offset==0 else .01), (k,peak)

    # Each thick wall ends exactly at the next. The wet and dry
    # wedges in their shared cut cell must not communicate through
    # the edge. Lift the sides by a cell to check a real outlet.
    h,dt=.04,1/144
    for gap,shift in ((0,0),(h,0),(0,h/4),(h,h/4),(0,h/2),(h,h/2)):
        water=b"".join(struct.pack("<8f",(i+.5)*h/2+shift,(j+.5)*h/2+shift,
                                   (k+.5)*h/2+shift,1,0,0,0,0)
                       for i in range(-8,8) for j in range(-8,8) for k in range(12))
        tank=[(0,0,-h,0,4*h,4*h,h,0,0,0,0,0)]
        for sign in (-1,1):
            tank.extend([(sign*5*h,0,.5+gap,0,h,4*h,.5,0,0,0,0,0),
                         (0,sign*5*h,.5+gap,0,4*h,h,.5,0,0,0,0,0)])
        boxes=b"".join(struct.pack("<12f",x+shift,y+shift,z+shift,*tail)
                       for x,y,z,*tail in tank)
        src.write_bytes(struct.pack("<4f2I",h,0,dt,1000,len(water)//32,len(tank))+water+boxes)
        run_study()
        vz=[m[6] for m in struct.iter_unpack("<8f",dst.read_bytes()[4:])]
        assert len(vz)==len(water)//32
        if gap:
            assert sum(vz)/len(vz)<-.01
        else:
            assert max(map(abs,vz))<1.e-5

    # Pressure at the wetted face, including the two fractional cells
    # between it and the atmospheric boundary. Keep the draft fixed and
    # align the sides to isolate the vertical pressure quadrature.
    # At 112 divisions, offset the fixed-width box to put two side
    # planes through pressure centres. A false dry column there used
    # to remove nearly half of the supporting force.
    # Translate the whole 48-division tank by a quarter cell as well.
    # At that phase a raw half-hat under the hull can round below four
    # markers, leaving a false air pocket in a fully wetted cut cell.
    # Repeat at 80 divisions with the surface exactly on a pressure
    # centre. Clamping the last link alone adds h/4 of head.
    for divisions,offset,top in ((48,0,.5),(48,.25,.5),(64,0,.5),
                                 (80,0,.5),(112,0,.5),(80,0,0)):
        h,dt=4/divisions,1/48
        count=round(.6/h)
        side=(count+.5)*h
        radius=.4 if divisions==112 else (round(.3/h)+.5)*h
        shift=.2*h if divisions==112 else 0
        level=(round(.8/h)+top)*h
        bottom=level-.2
        tank=[(0,0,-.1,0,1,1,.1,0,0,0,0,0)]
        for sign in (-1,1):
            tank.extend([((side+.05)*sign,0,.5,0,.05,1,.5,0,0,0,0,0),
                         (0,(side+.05)*sign,.5,0,1,.05,.5,0,0,0,0,0)])
        tank.append((shift,shift,bottom+.25,0,radius,radius,.25,0,0,0,0,0))
        span=[(i+.5)*h/2 for i in range(-2*count-1,2*count+1)]
        dy=offset*h
        tank=[(b[0],b[1]+dy,*b[2:]) for b in tank]
        water=bytearray()
        for x in span:
            for y in span:
                end=bottom if max(abs(x-shift),abs(y-shift))<radius else level
                for k in range(round(2*end/h)):
                    water.extend(struct.pack("<8f",x,y+dy,(k+.5)*h/2,1,0,0,0,0))
        src.write_bytes(struct.pack("<4f2I",h,0,dt,1000,len(water)//32,len(tank))+water+
                        b"".join(struct.pack("<12f",*wall) for wall in tank))
        study=run_study()
        box=[line for line in study.splitlines() if line.startswith("TRACTION ")][-1]
        impulse=list(map(float,box.split()[2:]))
        expected=1000*9.81*(2*radius)**2*.2*dt
        # Use the physical area and centre even at 112 divisions.
        # Clipping resolves the 22.4-cell footprint and its first moment.
        assert math.isclose(impulse[2],expected,rel_tol=.001),(divisions,impulse,expected)
        assert math.hypot(*impulse[:2],*impulse[3:])<.001*expected,(divisions,impulse)

    # Hydrostatic roll on a fixed wall-sided box. The waterplane
    # moment gives BM and the submerged half puts B 10 cm below G.
    # Shift the hull without shifting the water samples or tank.
    h,dt=4/80,1/240
    level=19.5*h
    heel=math.radians(2)
    sine,cosine=math.sin(heel),math.cos(heel)
    weight=1000*9.81*.8*.8*.2
    bm=.8**2/(12*.2)
    moment=-weight*sine*(bm-.1+.5*bm*math.tan(heel)**2)
    tank=[(0,0,-.1,0,3,2,.1,0,0,0,0,0)]
    for sign in (-1,1):
        tank.extend([((39.5*h+.1)*sign,0,.75,0,.1,2,.75,0,0,0,0,0),
                     (0,(13.5*h+.1)*sign,.75,0,3,.1,.75,0,0,0,0,0)])
    torques=[]
    for shift in (0,.25*h,.5*h):
        hull=(0,shift,level,heel,.4,.4,.2,0,0,0,0,0)
        water=bytearray()
        for iy in range(-27,27):
            y=(iy+.5)*h/2
            for iz in range(39):
                z=(iz+.5)*h/2
                inside=(abs((y-shift)*cosine+(z-level)*sine)<=.4 and
                        abs((z-level)*cosine-(y-shift)*sine)<=.2)
                for ix in range(-79,79):
                    x=(ix+.5)*h/2
                    if not inside or abs(x)>.4:
                        water.extend(struct.pack("<8f",x,y,z,1,0,0,0,0))
        src.write_bytes(struct.pack("<4f2I",h,0,dt,1000,len(water)//32,len(tank)+1)+water+
                        b"".join(struct.pack("<12f",*wall) for wall in tank+[hull]))
        study=run_study()
        load=[line for line in study.splitlines() if line.startswith("TRACTION ")][-1]
        _,fy,fz,mx,_,_=[float(value)/dt for value in load.split()[2:]]
        assert abs(fy)<.001*weight and math.isclose(fz,weight,rel_tol=.001),load
        assert math.isclose(mx,moment,rel_tol=.02),(shift,mx,moment)
        torques.append(mx)
    assert max(torques)-min(torques)<.001*abs(moment),torques

    # A closing gap has no admissible normal push. Water must exit
    # at a free edge before the moving box meets the tank floor.
    # Also end the interval immediately after release. The departing
    # particle on the floor must not inherit the closing wall's speed.
    for speed in (1.44,.84):
        press=(0,0,.31,0,.25,.25,.25,0,0,0,-speed,0)
        src.write_bytes(struct.pack("<4f2I8f24f",.0625,0,1/24,1000,1,2,
                                    .08,.05,.025,.25,0,0,0,0,*floor,*press))
        run_study()
        n,*point=struct.unpack("<I8f",dst.read_bytes())
        assert n==1 and point[3]==.25 and point[2]>=0 and point[0]>.25,point
        assert point[6]>=-1e-5,point

    # The free edge can itself be a corner. Both the tank floor and
    # side must stop inward motion, independent of which is closest.
    side=(1.2725,0,0,0,1,5,5,0,0,0,0,0)
    src.write_bytes(struct.pack("<4f2I8f36f",.0625,0,1/24,1000,1,3,
                                .07,.05,.025,.25,.24,0,0,0,*floor,*press,*side))
    run_study()
    n,*point=struct.unpack("<I8f",dst.read_bytes())
    assert n==1 and abs(point[0]-.25875)<1e-5 and point[4]<=1e-5 and point[6]>=-1e-5,point

    # A sliding solid presses into two perpendicular internal planes.
    # Permute the moving axis and order. Every plane must retain both
    # clearance and nonnegative relative speed after the same impact.
    for moving in range(3):
        walls=[]
        for a in range(3):
            box=[0,0,0,0,5,5,5,0,0,0,0,0]
            box[a],box[4+a]=-1,1
            box[8+a]=.25 if a==moving else 0
            walls.append(box)
        src.write_bytes(struct.pack("<4f2I8f",.1,0,1/96,1000,1,3,
                                    .023,.023,.023,1,-1,-1,-1,0)
                        + b"".join(struct.pack("<12f",*w) for w in reversed(walls)))
        run_study()
        n,*point=struct.unpack("<I8f",dst.read_bytes())
        assert n==1 and point[3]==1
        for a in range(3):
            speed=walls[a][8+a]
            assert abs(point[a]-.022-speed/96)<1e-5 and abs(point[a+4]-speed)<1e-5,point

    # A free-slip wall blocks normal flow but does not absorb momentum
    # along it. Exercise both a buried stencil and a partially open face.
    for face in (0., -.0125):
        wall=(face-1,0,1,0,1,5,5,0,0,0,0,0)
        src.write_bytes(struct.pack("<4f2I20f",.1,0.,1/48,1000,1,1,
                                    face+.023,0,1,1,0,0,3,0,*wall))
        run_study()
        _,*drop=struct.unpack("<I8f",dst.read_bytes())
        vz=3-9.81/48
        assert abs(drop[6]-vz)<.001 and abs(drop[2]-1-(3+vz)/96)<.001,drop

    # A connected strip slides on an inclined plane. Unlike a lone
    # drop it stays in the liquid transfer throughout the contact.
    dt=1/240
    sine,cosine=math.sin(.6),math.cos(.6)
    wall=(0,0,.025,0.6,5,5,.5,0,0,0,0,0)
    strip=b"".join(struct.pack("<8f",j*.075,-.522*sine,.025+.522*cosine,1,0,cosine,sine,0)
                   for j in range(8))
    src.write_bytes(b"".join(struct.pack("<4f2I",.1,0,dt,1000,0 if k else 8,1)
                             +(b"" if k else strip)+struct.pack("<12f",*wall) for k in range(24)))
    run_study()
    with dst.open("rb") as frames:
        for k in range(24):
            assert struct.unpack("<I",frames.read(4))==(8,)
            for point in struct.iter_unpack("<8f",frames.read(8*32)):
                tangent=point[5]*cosine+point[6]*sine
                assert point[7]==0 and abs(tangent-(1-9.81*sine*(k+1)*dt))<1e-4,point

    # A stationary film and a four-cell-deep block on a 45 degree
    # free-slip ramp. The normal reaction does no downhill work.
    h,dt=.05,1/48
    c=math.sqrt(.5)
    ramp=struct.pack("<12f",0,.5*c,-.5*c,math.pi/4,5,5,.5,0,0,0,0,0)
    for layers,gap in ((1,.22),(8,.25)):
        water=bytearray()
        for x in range(-8,8):
            for y in range(-16,16):
                for z in range(layers):
                    d=(y+.5)*h/2
                    r=(gap+z/2)*h
                    water.extend(struct.pack("<8f",(x+.5)*h/2,(d-r)*c,(d+r)*c,1,0,0,0,0))
        n=len(water)//32
        src.write_bytes(struct.pack("<4f2I",h,0,dt,1000,n,1)+water+ramp)
        run_study()
        data=dst.read_bytes()
        assert struct.unpack_from("<I",data)==(n,)
        travel=-c*sum(p[1]+p[2] for p in struct.iter_unpack("<8f",data[4:]))/n
        assert math.isclose(travel,.5*9.81*c*dt*dt,rel_tol=.05),(layers,travel)

    # Move just the outer layers in by .08h. Each depleted wall hat
    # has a matching surplus one cell in. Water should move back into
    # that space instead of raising the surface as it settles.
    h=.01
    sides=[(0,0,-h,0,1,1,h,0,0,0,0,0)]
    for sign in (-1,1):
        sides.extend([(sign*4*h,0,.45,0,h,1,.5,0,0,0,0,0),
                      (0,sign*5*h,.45,0,1,h,.5,0,0,0,0,0)])
    shell=b"".join(struct.pack("<12f",*side) for side in sides)
    def wall_fill(columns,depth=8):
        return b"".join(struct.pack("<8f",h*(x-3),h*(y-7.5)/2,h*(z+.5)/2,1,0,0,0,0)
                        for x in columns for y in range(16) for z in range(depth))

    strata=[(x+.5)/2 for x in range(12)]
    compressed=strata.copy()
    compressed[0]+=.08
    compressed[-1]-=.08
    water=wall_fill(compressed)
    n=len(water)//32
    src.write_bytes(b"".join(struct.pack("<4f2I",h,1e-6,1/24,1000,0 if k else n,len(sides))
                             +(b"" if k else water)+shell for k in range(8)))
    run_study()
    # Check the entire transient. By one third of a second both
    # sides should have regained at least a quarter of the displacement.
    with dst.open("rb") as frames:
        for k in range(8):
            assert struct.unpack("<I",frames.read(4))==(n,)
            field=list(struct.iter_unpack("<8f",frames.read(32*n)))
            center=sum(p[2] for p in field)/n
            assert abs(center-2*h)<.015*h,(k,center)
    for side in (-1,1):
        layer=[side*p[0] for p in field if side*p[0]>2.5*h]
        assert len(layer)==128 and sum(layer)/128>2.69*h,(side,len(layer),sum(layer))

    # A smooth compression spanning the tank must also give an
    # outward first kick in both outermost layers.
    water=wall_fill(x+.08*math.sin(2*math.pi*x/6) for x in strata)
    src.write_bytes(struct.pack("<4f2I",h,1e-6,1/24,1000,n,len(sides))+water+shell)
    run_study()
    field=list(struct.iter_unpack("<8f",dst.read_bytes()[4:]))
    for side in (-1,1):
        speeds=[side*p[4] for p in field if side*p[0]>2.5*h]
        assert len(speeds)==128 and sum(speeds)>0,(side,len(speeds),sum(speeds))

    # Translate the full, flat fill by a quarter cell. The left wall
    # row has exactly a quarter hat. It must not pull from the interior.
    shell=b"".join(struct.pack("<12f",side[0]+h/4,*side[1:]) for side in sides)
    water=wall_fill(x+.25 for x in strata)
    src.write_bytes(struct.pack("<4f2I",h,1e-6,1/24,1000,n,len(sides))+water+shell)
    run_study()
    layer=[p[0] for p in struct.iter_unpack("<8f",dst.read_bytes()[4:])
           if p[0]<-2.25*h and abs(p[1])<h and h<p[2]<3*h]
    assert len(layer)==16 and abs(sum(layer)/16+2.5*h)<.005*h,layer

    # A 1 mm separator leaves the pressure node .2 mm onto the right
    # side. Deplete its first layer. The restoring kick there must not
    # depend on the level behind the separator.
    tank=[sides[i] for i in (0,2,4)]
    for x,width in ((6.98,1),(-7.12,1),(-.07,.05)):
        tank.append((x*h,0,.45,0,width*h,1,.5,0,0,0,0,0))
    shell=b"".join(struct.pack("<12f",*side) for side in tank)
    near=wall_fill(2.98+x+(.16 if i==0 else 0) for i,x in enumerate(strata))
    kicks=[]
    for depth in (0,4,8):
        far=wall_fill((2.88-x for x in strata),depth)
        src.write_bytes(struct.pack("<4f2I",h,1e-6,1/120,1000,(len(near)+len(far))//32,len(tank))
                        +near+far+shell)
        run_study()
        row=[p[4] for p in struct.iter_unpack("<8f",dst.read_bytes()[4:])
             if 0<p[0]<.5*h and abs(p[1])<h and h<p[2]<3*h]
        assert len(row)==16
        kicks.append(sum(row)/len(row))
    assert max(kicks)<0 and max(kicks)-min(kicks)<1.e-5,kicks

    # Sweep the separator through the lattice, including a slab that
    # contains no centre. Translate the wall and both streams together.
    for offset, speed_x in ((.05,0.), (0.,0.), (.025,.2), (-.047,-.3)):
        slab=(offset,0,1,0,.005,5,5,0,speed_x,0,0,0)
        src.write_bytes(struct.pack("<4f2I28f",.1,0.,1/48,1000,2,1,
                                    offset+.027,0,1,1,speed_x,0,2,0,
                                    offset-.027,0,1,1,speed_x,0,-2,0,*slab))
        run_study()
        streams=list(struct.iter_unpack("<8f",dst.read_bytes()[4:]))
        assert len(streams)==2
        for speed,drop in zip((2,-2),streams):
            vz=speed-9.81/48
            assert abs(drop[6]-vz)<.001 and abs(drop[2]-1-(speed+vz)/96)<.001,(offset,drop)

    # Change collider layout and marker count across published frames.
    # Retired pages can shift in the allocation order. Unused
    # tails must never contribute stale markers or wall motion.
    def flight(extra):
        stream=bytearray()
        for tick in range(5):
            walls=[floor]
            if extra and tick in (1,3):
                walls.append((8,0,0,0,.1,.1,.1,0,0,0,0,0))
            stream.extend(struct.pack("<4f2I8f",.1,0.,1/24,1000,1,len(walls),
                                      -.3+tick*.6,0,2,1,0,0,0,0))
            for wall in walls:
                stream.extend(struct.pack("<12f",*wall))
        src.write_bytes(stream)
        run_study()
        with dst.open("rb") as f:
            for n in range(1,6):
                assert struct.unpack("<I",f.read(4))==(n,)
                markers=list(struct.iter_unpack("<8f",f.read(n*32)))
                assert len(markers)==n and all(m[3]==1 and m[6]<0 for m in markers)
            assert not f.read()
        return dst.read_bytes()
    assert flight(True)==flight(False)

    # A fast drop crosses more than one voxel in a projection interval.
    # Contact sampling must stop it on the upper side of a thin plate.
    plate = (0,0,-.025,0,1,1,.025,0,0,0,0,0)
    src.write_bytes(struct.pack("<4f2I20f",.1,0.,1/24,1000,1,1,
                                0,0,.119,1,0,0,-4,0,*plate))
    run_study()
    _,*drop=struct.unpack("<I8f",dst.read_bytes())
    assert drop[2]>=.021 and drop[6]>=-.01,drop

    # A two-millimetre plate moving nearly a cell in one tick must
    # carry a slow marker on its original side, even between grid sites.
    moving = (0,0,.011,0,1,1,.001,0,0,0,2.3,0)
    src.write_bytes(struct.pack("<4f2I20f",.1,0.,1/24,1000,1,1,
                                .2,.2,.052,1,0,0,0,0,*moving))
    run_study()
    _,*drop=struct.unpack("<I8f",dst.read_bytes())
    assert drop[2]>=.012+2.3/24+.021 and drop[6]>=2.29,drop

    # A deep initial overlap projects out of the seed tile.
    box = (0,.42,.42,0,.85,1,1,0,0,0,0,0)
    src.write_bytes(struct.pack("<4f2I20f",.1,.06,1/24,1000,1,1,
                                .42,.42,.42,1,0,0,0,0,*box))
    run_study()
    _,*drop=struct.unpack("<I8f",dst.read_bytes())
    assert drop[0]>=.871,drop

    previous = dst.read_bytes()
    # Six co-located high-speed samples exceed one signed face accumulator.
    src.write_bytes(struct.pack("<4f2I",1.,0.,.0001,1000,6,1)
                    + struct.pack("<8f",.5,0,2,1,100000,0,0,0)*6
                    + struct.pack("<12f",*floor))
    run = subprocess.run([sys.argv[1],src,dst],capture_output=True,text=True)
    assert run.returncode and "liquid.transfer" in run.stderr and "transfer overflow" in run.stderr,run.stderr
    assert dst.read_bytes() == previous

    # Isolated drops at fractional lattice positions. FLIP velocity alone
    # can hide a vanished deposit, so also check PIC displacement directly.
    for mass, offset in ((2.8/4096,0.),(.4/4096,.021),(1e-6,.047),(1e-9,-.013)):
        start=(offset,.31*offset,1-.79*offset)
        velocity=(.4,-.73,5.17)
        src.write_bytes(struct.pack("<4f2I20f",.1,0.,1/48,1000,1,1,
                                    *start,mass,*velocity,0,*floor))
        run_study()
        _,*drop=struct.unpack("<I8f",dst.read_bytes())
        assert math.isclose(drop[3],mass,rel_tol=1e-7)
        for a,speed in enumerate(velocity):
            expected=speed-(9.81/48 if a==2 else 0.)
            assert abs(drop[4+a]-expected)<.001,drop
            assert abs(48*(drop[a]-start[a])-(speed+expected)/2)<.001,drop

    # A nearly empty corner must not drag an isolated fast drop even when
    # the face mass rounds to zero but the remaining corners participate.
    src.write_bytes(struct.pack("<4f2I20f",.1,0.,.001,1000,1,1,
                                -.049988,0,1,4001*2**-44,20,0,0,0,*floor))
    run_study()
    _,*drop=struct.unpack("<I8f",dst.read_bytes())
    assert abs((drop[0]+.049988)*1000-20)<.001,drop

    # Nonzero mass alone is insufficient: two mass quanta per x face
    # would round away all of a 0.2 m/s translation.
    src.write_bytes(struct.pack("<4f2I20f",.1,0.,1/48,1000,1,1,
                                0,0,1,4*2**-44,.2,0,0,0,*floor))
    run=subprocess.run([sys.argv[1],src,dst],capture_output=True,text=True)
    assert run.returncode and "momentum resolution" in run.stderr,run.stderr

    # A 41 cm tap delivers one 9 cm layer per tick. Include tiny
    # rejoined spray in the peak check: a mass average hides runaway drops.
    def pour(along_wall):
        h, dt, speed = .12, 1/24, 2.16
        walls = [(0,0,-.1,0,3,2,.1,0,0,0,0,0)]
        for side in (-1,1):
            walls.extend([(side*.43,0,.42,0,.05,.48,.42,0,0,0,0,0),
                          (0,side*.43,.42,0,.38,.05,.42,0,0,0,0,0)])
        if along_wall:
            walls.append((.26,0,1.5,0,.05,.48,.85,0,0,0,0,0))
        weight = .41**2*speed*dt/(98*(h/2)**3)
        packet = struct.pack("<4f2I",h,1e-6,dt,1000,98,len(walls))
        for x in range(7):
            for y in range(7):
                for z in range(2):
                    packet += struct.pack("<8f",(x-3)*.41/7,(y-3)*.41/7,2.05+(z-.5)*.045,
                                          weight,0,0,-speed,dt/2)
        packet += b"".join(struct.pack("<12f",*wall) for wall in walls)
        src.write_bytes(packet*64)
        run_study()
        head = 9.81*2.05 + .5*speed**2
        with dst.open("rb") as f:
            for tick in range(1,65):
                n, = struct.unpack("<I",f.read(4))
                energy = peak = mass = 0.
                for x,y,z,m,vx,vy,vz,age in struct.iter_unpack("<8f",f.read(n*32)):
                    if m<0:
                        continue
                    specific = 9.81*z + .5*(vx*vx+vy*vy+vz*vz)
                    energy += m*specific
                    mass += m
                    if age==0:
                        peak = max(peak,specific)
                assert math.isclose(mass,98*tick*weight,rel_tol=1e-5), (tick,mass)
                # Allow discretization error and local focusing at impact.
                assert energy <= 1.05*mass*head and peak < 4*head, (along_wall,tick,energy/mass,peak)
            assert not f.read()
    pour(False)
    pour(True)

    # A slow fountain near the ballistic turning point cannot use a
    # steady falling-jet contraction. Keep initial lateral motion zero.
    for speed in (.205,-.205):
        src.write_bytes(struct.pack("<4f2I",.05,1e-6,1/24,1000,100,1)
                        + b"".join(struct.pack("<8f",x*.025,y*.025,1,.34,0,0,speed,1/24)
                                   for x in range(10) for y in range(10))
                        + struct.pack("<12f",*floor))
        run_study()
        assert max(abs(p[a]) for p in struct.iter_unpack("<8f",dst.read_bytes()[4:])
                   for a in (4,5))<.01

    # Identical geometry under translation and alternating counterflow.
    # The latter spends relative kinetic energy on both spray and air.
    # Four detached parcels in still air. The smaller sphere has
    # more cross-section per unit water mass and slows faster.
    src.write_bytes(struct.pack("<4f2I52f",.1,0,1/48,1000,5,1,
                                0,0,.2,1,0,0,0,0,
                                -.2,0,1,.0001,3,0,0,.1,
                                .2,0,1,.0004,3,0,0,.1,
                                -.4,0,1,.001,3,0,0,.1,
                                .4,0,1,.008,3,0,0,.1,*floor))
    run_study()
    _,small,large,pair,cloud = struct.iter_unpack("<8f",dst.read_bytes()[4:])
    assert 0 < small[4] < large[4] < 3
    # A cell-long ligament has a smaller neck at lower volume.
    # Check the fastest-growing wavelength and volume split via drag.
    assert large[4] < pair[4] < cloud[4] < 3
    def daughters(weight,h):
        max_volume = 4*math.pi/3*(.072/(1000*9.81))**1.5
        n = round(1/(9.02*math.sqrt(weight/(8*math.pi))))
        return min(512,max(1,n,math.ceil(weight*(h/2)**3/max_volume)))
    assert daughters(cloud[3],.1)==13
    def drag_ratio(radius,speed):
        # Schiller-Naumann, air at room temperature. Compare to force
        # on the cross section divided by the mass of a sphere.
        re=2*radius*1.225*speed/1.81e-5
        cd=24*(1+.15*re**.687)/re if re<1000 else .44
        force=.5*1.225*speed**2*cd*math.pi*radius**2
        kg=4*math.pi*radius**3*1000/3
        return math.exp(-force/(48*kg*speed))
    for r in (small,large,pair,cloud):
        pieces=daughters(r[3],.1)
        radius=.1*(3*r[3]/(32*math.pi*pieces))**(1/3)
        speed=(9+(9.81/48)**2)**.5
        expected=3*drag_ratio(radius,speed)
        assert abs(r[4]-expected)<.002,(r,expected)

    # The still-air limit must arrest even a tiny drop within a
    # single stiff step. Check the integral of velocity, not just v1.
    src.write_bytes(struct.pack("<4f2I28f",.1,0,1/48,1000,2,1,
                                0,0,.2,1,0,0,0,0,
                                0,0,1,1.e-7,4,0,0,.1,*floor))
    run_study()
    _,tiny=struct.iter_unpack("<8f",dst.read_bytes()[4:])
    radius=.1*(3*tiny[3]/(32*math.pi*daughters(tiny[3],.1)))**(1/3)
    decay=drag_ratio(radius,math.hypot(4,9.81/48))
    travel=4*(1-decay)/(-48*math.log(decay))
    assert 0<tiny[0]<.01 and abs(tiny[0]-travel)<1.e-6, tiny

    # Two stretching neighbours, no wall or wind impulse at release.
    # Each donor keeps one lobe. Its sibling carries the opposite
    # impulse, with a shared birth time within the accepted interval.
    dt=1/240
    src.write_bytes(struct.pack("<4f2I28f",.01,0,dt,1000,2,1,
                                -.002,0,1,1,-.1,0,0,0,
                                 .002,0,1,1, .1,0,0,0,0,0,-1,0,1,1,1,0,0,0,0,0))
    run_study()
    lobes=list(struct.iter_unpack("<8f",dst.read_bytes()[4:]))
    assert len(lobes)==4 and lobes[0][7]!=lobes[1][7], lobes
    for head,tail in zip(lobes[:2],lobes[2:]):
        assert -dt<=head[7]==tail[7]<0 and .33<tail[3]<.67
        assert abs(head[3]+tail[3]-1)<1.e-6
        for a in range(3):
            assert abs(head[a]-tail[a]+(head[a+4]-tail[a+4])*head[7])<1.e-6
    for axis in range(3):
        total=sum(p[3]*p[4+axis] for p in lobes)
        assert abs(total+(2*9.81*dt if axis==2 else 0))<1.e-6, lobes

    # Mirror a compressing sphere while preserving birth order. Across
    # the exposed rim, one of the two axial neighbours is dry. The
    # facing MAC samples must still give the same breakup on both sides.
    def compressed(sign,profile):
        seed=[(sign*.024*x,.024*y,1+.024*z,1,-sign*profile(x),0,2,0)
              for x in range(-4,5) for y in range(-5,6) for z in range(-5,6)
              if x*x+y*y+z*z<30]
        src.write_bytes(struct.pack("<4f2I",.05,0,1/240,1000,len(seed),1)
                        + b"".join(struct.pack("<8f",*p) for p in seed)
                        + struct.pack("<12f",*floor))
        run_study()
        wet=[p for p in struct.iter_unpack("<8f",dst.read_bytes()[4:]) if p[3]>0]
        assert math.isclose(sum(p[3] for p in wet),len(seed),rel_tol=1e-6)
        # Include every daughter and the recoiling donor. During this
        # single step gravity is the only net external impulse.
        for a in range(3):
            speed=sum(p[3]*p[4+a] for p in wet)/len(seed)
            assert abs(speed-(2-9.81/240 if a==2 else 0))<1.e-4, (a,speed)
        spray=[p for p in wet if p[7]]
        assert len({p[:3] for p in spray})==len(spray)
        donors=sum(p[3]<1 and not p[7] for p in wet)
        return [p[3] for p in spray],donors
    (left,_),(right,_)=[compressed(sign,lambda x:x/2) for sign in (1,-1)]
    assert left and len(left)==len(right) and all(
        math.isclose(a,b,rel_tol=1e-4) for a,b in zip(left,right)), (left,right)

    # Opposing streams put a velocity jump across one cell. Unlike
    # the smooth profile above, this forces unresolved mixing at the
    # rim even when the transfer preserves resolved compression.
    def split_stream(speed):
        masses,donors=compressed(1,lambda x:speed*((x>0)-(x<0)))
        # One substep, all seeds of unit mass. A detached whole tip
        # retains that mass. Count only newly split children here.
        return [m for m in masses if m<1],donors
    (coarse,_),(fine,donors)=map(split_stream,(2,6))
    assert len(fine)>donors>0, (len(fine),donors)
    assert coarse and len(fine)>len(coarse) and sum(fine)/len(fine)<sum(coarse)/len(coarse)

    # Sibling strands used to carry identical weights. Their thin ends
    # must now span distinct drag radii, including submillimetre drops.
    def pinch_radius(m):
        n=daughters(m,.05)
        return .05*(3*m/(32*math.pi*n))**(1/3)
    radii=list(map(pinch_radius,fine))
    assert len(set(fine))>donors and min(radii)<.0001 and max(radii)>10*min(radii)

    # A fast unsupported tip can have zero gradient at its own
    # centre. The entire water packet must leave the surface raster.
    # Transfer changes ownership only. Drag acts from the next
    # step, so the instant of release still carries the full impulse.
    src.write_bytes(struct.pack("<4f2I20f",.05,0,1/240,1000,1,1,
                                0,0,1,1,5,0,0,0,*floor))
    run_study()
    n,*tip=struct.unpack("<I8f",dst.read_bytes())
    assert n==1 and tip[3]==1 and tip[7]>0 and abs(tip[4]-5)<1e-5,tip
    assert abs(tip[6]+9.81/240)<1e-5,tip
    src.write_bytes(struct.pack("<4f2I20f",.05,0,1/24,1000,1,1,
                                0,0,1,1,5,0,0,0,*floor))
    run_study()
    n,*tip=struct.unpack("<I8f",dst.read_bytes())
    assert n==1 and tip[3]==1 and tip[7]>0 and 0<tip[4]<5,tip

    # Expired spray remains detached until it touches liquid. Splitting
    # the interval cannot restart its clock or change the water weight.
    for parts in (1,2,4):
        with src.open("wb") as f:
            for k in range(parts):
                f.write(struct.pack("<4f2I",.1,0,1/(48*parts),1000,0 if k else 2,1))
                if not k:
                    f.write(struct.pack("<16f",0,0,.2,8,0,0,0,0, .4,0,1,1,1,0,0,10))
                f.write(struct.pack("<12f",*floor))
        run_study()
        for k in range(parts):
            drop=struct.unpack_from("<8f",dst.read_bytes(),68*k+36)
            assert drop[3]==1 and abs(drop[7]+10+(k+1)/(48*parts))<3e-6,drop

    # Dry catch basin. Six descending layers carry 108 ml in all.
    # Both active spray and expired fragments land on the same dry bed.
    rain=[((x-5.5)*.005,(y-5.5)*.005,.012+.005*z,1,0,0,-.45,.05 if z%2 else -1.)
          for z in range(6) for y in range(12) for x in range(12)]
    bowl=[(0,0,-.02,0,.08,.08,.02,0,0,0,0,0)]
    for axis in (0,1):
        for side in (-1,1):
            wall=[0,0,.06,0,.08,.08,.08,0,0,0,0,0]
            wall[axis]=.05*side
            wall[4+axis]=.02
            bowl.append(wall)
    with src.open("wb") as f:
        for k in range(12):
            f.write(struct.pack("<4f2I",.01,1.e-6,1/120,1000,0 if k else len(rain),len(bowl)))
            if not k:
                for p in rain:
                    f.write(struct.pack("<8f",*p))
            for wall in bowl:
                f.write(struct.pack("<12f",*wall))
    run_study()
    data=dst.read_bytes()
    offset=0
    for k in range(12):
        n,=struct.unpack_from("<I",data,offset)
        offset+=4
        caught=list(struct.iter_unpack("<8f",data[offset:offset+32*n]))
        offset+=32*n
        mass=sum(max(0,p[3]) for p in caught)
        fluid=sum(p[3] for p in caught if p[3]>0 and p[7]==0)
        assert abs(mass-len(rain))<.001,(k,mass)
        if k==0:
            assert fluid==0,fluid
    assert fluid>.75*len(rain),fluid
    # Nominally three cells of water. Reclassifying only after every
    # layer has hit the bed leaves a compressed film below one cell.
    assert max(p[2] for p in caught if p[3]>0 and p[7]==0)>.02

    # A one-marker tip is less than a voxel from the pool. Slide a
    # 1 mm divider into the gap without touching either side.
    pool=[(-.016-.025*x,.025*y,1+.025*z,1,0,0,0,0)
          for x in range(3) for y in range(-2,3) for z in range(-2,3)]
    for divider in (False,True):
        barrier=(0,0,1,0,.0005,1,1,0,0,0,0,0) if divider else floor
        src.write_bytes(struct.pack("<4f2I",.05,0,1/240,1000,len(pool)+1,1)
                        + b"".join(struct.pack("<8f",*p) for p in pool)
                        + struct.pack("<8f12f",.016,0,1,1,0,0,0,0,*barrier))
        run_study()
        data=list(struct.iter_unpack("<8f",dst.read_bytes()[4:]))
        assert len(data)==len(pool)+1 and (data[-1][7]!=0)==divider, data[-1]

    # One pressure cell is still too small to resolve a falling drop.
    # At 34 units the equivalent diameter exceeds 2h. Check both sides
    # of the transition, as well as the old underfilled cases.
    chunks = [(x%4*.025,y*.3+(x//4%3)*.025,1+x//12*.025,1,0,0,0,0)
              for y,n in enumerate((7,8,33,34)) for x in range(n)]
    src.write_bytes(struct.pack("<4f2I",.05,0,1/60,1000,len(chunks),1)
                    + b"".join(struct.pack("<8f",*p) for p in chunks)
                    + struct.pack("<12f",*floor))
    run_study()
    split=list(struct.iter_unpack("<8f",dst.read_bytes()[4:]))
    assert len(split)==82 and all(p[3]==1 and (p[7]<0)==(i<48)
                                  for i,p in enumerate(split))
    assert abs(sum(p[6] for p in split)+82*9.81/60)<1.e-4

    # A film below half fill still has tangential support. A fast
    # translation in still air must not atomize the interior wholesale.
    film = [(x*.05,y*.05,1,3.5,5,0,0,0) for x in range(-6,7) for y in range(-6,7)]
    src.write_bytes(struct.pack("<4f2I",.05,0,1/60,1000,len(film),1)
                    + b"".join(struct.pack("<8f",*p) for p in film)
                    + struct.pack("<12f",*floor))
    run_study()
    markers_out=list(struct.iter_unpack("<8f",dst.read_bytes()[4:]))
    assert all(markers_out[i][7]==0 for i,p in enumerate(film) if max(abs(p[0]),abs(p[1]))<.2)

    # A returning drop must join a thin sheet even when its smoothed
    # fill peaks below the upper edge of the launch band.
    layer = b"".join(struct.pack("<8f",x*.1,y*.1,1,.7,0,0,0,0)*8
                     for x in range(-1,2) for y in range(-1,2))
    src.write_bytes(struct.pack("<4f2I",.1,0,1/48,1000,73,1) + layer +
                    struct.pack("<8f12f",0,0,1,.005,0,0,-1,.2,*floor))
    run_study()
    landed=struct.unpack_from("<8f",dst.read_bytes(),4+72*32)
    assert landed[7]==0 and math.isclose(landed[3],.005,rel_tol=1.e-6)
    # Re-entry changes ownership. Keep the incident momentum including
    # gravity and the last drag impulse, even in a stationary sheet.
    pieces=daughters(.005,.1)
    radius=.1*(3*.005/(32*math.pi*pieces))**(1/3)
    free=1+9.81/48
    decay=drag_ratio(radius,free)
    expected=-decay+(9.81/48)*(1-decay)/math.log(decay)
    assert abs(landed[6]-expected)<.002,landed

    # Freely falling water admits no new air. Existing foam ages
    # faster than a submerged patch, even after subdivision.
    water=[(.05*x,.05*y,1+.05*z,1,0,0,0,0)
           for x in range(-4,5) for y in range(-4,5) for z in range(-4,1)]
    for parts in (1,2):
        seed=water+[(0,0,.9,-.0001,0,0,0,-.1),(0,0,1.04,-.0001,0,0,0,.1)]
        with src.open("wb") as f:
            for k in range(parts):
                f.write(struct.pack("<4f2I",.1,0,1/(120*parts),1000,0 if k else len(seed),1))
                if not k:
                    for r in seed:
                        f.write(struct.pack("<8f",*r))
                f.write(struct.pack("<12f",*floor))
        run_study()
        # Midpoint gravity still applies to an entire freely falling
        # column, even where the pressure stencil has full support.
        frame = dst.read_bytes()[-32*len(seed):]
        middle = struct.unpack_from("<8f",frame,32*(len(water)//2))
        assert abs(middle[2]-(.9-.5*9.81/120**2)) < 1.e-6, middle
        bubble,film=struct.iter_unpack("<8f",frame[-64:])
        assert bubble[7]<0<film[7]
        assert math.isclose(bubble[6],-9.81/120,abs_tol=1.e-5),bubble
        for p,life in ((bubble,2.39),(film,.32)):
            assert math.isclose(p[3],-.0001*2**(-1/(120*life)),rel_tol=1.e-6),p

    # Both bubbles enter still, freely falling water with the same
    # horizontal slip. The smaller one should slow down more quickly.
    radii=(.001,.0025)
    seed=water+[(0,0,.9,-math.pi*r*r,2,0,0,-.1) for r in radii]
    src.write_bytes(struct.pack("<4f2I",.1,0,1/120,1000,len(seed),1) +
                    b"".join(struct.pack("<8f",*p) for p in seed)+struct.pack("<12f",*floor))
    run_study()
    for p,r in zip(struct.iter_unpack("<8f",dst.read_bytes()[-64:]),radii):
        expected=4/(1+math.sqrt(1+4*.75*.6*2/(120*r)))
        assert p[7]<0 and math.isclose(p[4],expected,rel_tol=1.e-4),p

    # A block on the floor has pressure support. Both bubbles now
    # rise as water spreads outward. The larger one rises faster.
    seed=[(.05*x,.05*y,.05*(z+.5),1,0,0,0,0)
          for x in range(-8,9) for y in range(-8,9) for z in range(8)]
    seed.extend((0,0,.15,-math.pi*r*r,0,0,0,-.1) for r in radii)
    src.write_bytes(struct.pack("<4f2I",.1,0,1/120,1000,len(seed),1) +
                    b"".join(struct.pack("<8f",*p) for p in seed)+struct.pack("<12f",*floor))
    run_study()
    small,large=struct.iter_unpack("<8f",dst.read_bytes()[-64:])
    assert small[7]<0 and large[7]<0 and 0<small[6]<large[6],(small,large)

    # Compare births on the same wet stencil, before transport or
    # subsequent wind drag can change the problem. Translate along y.
    def births(case, boost):
        seed=[]
        for x in range(-7,7):
            for y in range(-8,8):
                for z in range(-3,3):
                    a,b,c=(x+.5)*.025,(y+.5)*.025,(z+.5)*.025
                    u,v,w={"fall":(0,0,-3), "turn":(-8*b,8*a,0),
                           "slide":(0,0,3 if x<0 else 0),
                           "close":(2 if x<0 else 0,0,0)}[case]
                    seed.append((a,b,1+c,1,u,v+boost,w,0))
        src.write_bytes(struct.pack("<4f2I",.05,0,1/240,1000,len(seed),1)
                        + b"".join(struct.pack("<8f",*p) for p in seed)
                        + struct.pack("<12f",*floor))
        run_study()
        out=list(struct.iter_unpack("<8f",dst.read_bytes()[4:]))
        return [p[3] for p in out if p[7] and p[3]>0],[-p[3] for p in out if p[3]<0]

    for case in ("fall","turn","slide","close"):
        base=births(case,0)
        for name,values in zip(("spray","air"),base):
            assert bool(values)==(case in ("slide","close")), (case,name,len(values))
        for boost in (1,5):
            for name,expected,actual in zip(("spray","air"),base,births(case,boost)):
                assert len(actual)==len(expected), (case,boost,name,len(expected),len(actual))
                for a,b in zip(expected,actual):
                    assert math.isclose(a,b,rel_tol=1.e-4), (case,boost,name,a,b)

    # A bore moving uphill on a 1:10 bed. The gradient spans eight
    # cells. Compare births on the first step, before transport can
    # move the boosted stencil. The smooth chute runs down the same bed.
    def bore(boost, chute=False, flat=False, floor_speed=0., deep=False, nu=0., spreading=False):
        h=.125
        grade=0. if flat or deep else .1
        boost/=math.hypot(1,grade)
        seed=[]
        for x in range(-18,18):
            for y in range(-20,20):
                s=.5*(y+.5)
                front=max(0.,min(1.,.5-s/8))
                depth=3 if chute else 3+7*front
                v=-6 if chute else 6*front
                if spreading: v=7*(1.-front)
                if flat:
                    v-=3
                for z in range(-28 if deep else 1,27):
                    height=.5*z-2-grade*s
                    if height<depth and (deep or height>0):
                        u=v*max(0.,min(1.,height/4)) if deep else v
                        seed.append((.5*(x+.5)*h,s*h,.5*z*h,1.,0,u+boost,grade*(u+boost),0))
        level=1.125-floor_speed/(64*h) if flat else 2.
        if deep: level=-24
        bed=(0,0,level*h-math.hypot(1,grade),math.atan(grade),10,10,1,0,0,boost,grade*boost+floor_speed,0)
        src.write_bytes(struct.pack("<4f2I",h,nu,1/64,1000,len(seed),1)
                        + b"".join(struct.pack("<8f",*p) for p in seed)
                        + struct.pack("<12f",*bed))
        run_study()
        air=[p for p in struct.iter_unpack("<8f",dst.read_bytes()[4:]) if p[3]<0]
        return len(air),sum(-p[3] for p in air if p[7]>0)

    still=bore(0)
    moving=bore(5)
    # At the pocket scale viscous stress exceeds the ram pressure.
    for nu in (.007,.025):
        assert bore(0,nu=nu)==(0,0),nu
    smooth=bore(0,True)
    # be445209a produced 300 air parcels and 0.08994 m² of foam.
    assert still[0]>=150 and still[1]>=.045,still
    for a,b in zip(still,moving):
        assert math.isclose(a,b,rel_tol=.01),(still,moving)
    assert smooth==(0,0),smooth
    # The leading tongue accelerates as the water gets thinner.
    edge=bore(0,spreading=True)
    assert edge[0]>0 and edge[1]>0,edge
    for a,b in zip(edge,bore(5,spreading=True)):
        assert math.isclose(a,b,rel_tol=.01),edge
    # The same front over slower water, clear of the bed.
    wave=bore(0,deep=True)
    assert wave[0]>=150 and wave[1]>=.045,wave
    for a,b in zip(wave,bore(5,deep=True)):
        assert math.isclose(a,b,rel_tol=.01),wave
    # A receding floor contributes no speed along the bed. Both ends
    # of this interval see exactly the same incident liquid.
    fixed=bore(0,flat=True)
    receding=bore(0,flat=True,floor_speed=-4.)
    assert fixed==receding,(fixed,receding)

    # A 25 cm deep stream at 3 m/s with 0.6 m/s of vertical shear
    # per cell. Water slips along a fast surface without piling up.
    # Include uneven sampling so tiny spurious closing speeds cannot
    # unlock the full kinetic head of the stream.
    import random
    # Rotate the flow by 45 degrees and add horizontal shear. There
    # is still zero net convergence away from the open ends.
    for jitter,diagonal in ((0.,False),(.1,False),(0.,True)):
        rng=random.Random(1234)
        seed=[]
        for x in range(-20,20):
            for y in range(-12,12):
                for z in range(10):
                    a,b,c=[(i+.5+jitter*(rng.random()-.5))*.025 for i in (x,y,z)]
                    u=3+.6*(c/.05-2.5)
                    if diagonal: u=(u+6*(a-b))/math.sqrt(2)
                    seed.append((a,b,c,1,u,u if diagonal else 0,0,0))
        src.write_bytes(struct.pack("<4f2I",.05,0,1/128,1000,len(seed),1)
                        +b"".join(struct.pack("<8f",*p) for p in seed)
                        +struct.pack("<12f",0,0,-1,0,5,5,1,0,0,0,0,0))
        run_study()
        intake=sum(p[3]<0 and (not diagonal or (abs(p[0])<.4 and abs(p[1])<.2))
                   for p in struct.iter_unpack("<8f",dst.read_bytes()[4:]))
        assert intake==0,(jitter,diagonal,intake)

    # A steady sheared current follows a 1:5 ramp. In the other two
    # cases, a weak horizontal squeeze should gain no head from a
    # vertical surge or from the normal recession of a 30 degree hull.
    def wash(grade,depth,shear=0.,lift=0.,recession=0.):
        h,dt=.05,1/160
        seed=[]
        for x in range(-12,12):
            for y in range(-24,24):
                a=.5*(y+.5)
                for z in range(-16,2*depth+20):
                    height=.5*z-a*grade
                    if not 0<height<depth: continue
                    v=3+shear*(height-depth/2) if shear else 1.25*max(-1.,min(1.,-a/2))
                    w=v*grade+lift*height/depth
                    seed.append(((x+.5)*.5*h,a*h,.5*z*h,1.,0,v,w,0))
        # All hulls finish at the same plane.
        normal=math.hypot(1,grade)
        bed=(0,0,-normal*(1-recession*dt),math.atan(grade),5,5,1,0,
             0,grade*recession/normal,-recession/normal,0)
        src.write_bytes(struct.pack("<4f2I",h,0,dt,1000,len(seed),1)
                        +b"".join(struct.pack("<8f",*p) for p in seed)
                        +struct.pack("<12f",*bed))
        run_study()
        return sum(p[3]<0 for p in struct.iter_unpack("<8f",dst.read_bytes()[4:]))

    assert wash(.2,5,shear=.6)==0
    assert wash(0,24,lift=3)==wash(0,24)==0
    incline=math.tan(math.pi/6)
    assert wash(incline,5,recession=5)==wash(incline,5)==0

    # Fully submerged shear can deform existing bubbles. It cannot
    # create new air in the middle of a solid block of water. Use a
    # single step so interface bubbles cannot advect into the core.
    shear=[(x*.05,y*.05,1+z*.05,1,0,0,4 if x>=0 else -4,0)
           for x in range(-8,9) for y in range(-8,9) for z in range(-8,9)]
    src.write_bytes(struct.pack("<4f2I",.1,0.,1/96,1000,len(shear),1) +
                    b"".join(struct.pack("<8f",*p) for p in shear)+struct.pack("<12f",*floor))
    run_study()
    air=[p for p in struct.iter_unpack("<8f",dst.read_bytes()[4:]) if p[3]<0]
    assert air and all(max(abs(p[0]),abs(p[1]),abs(p[2]-1))>=.2 for p in air)

    def sheet(speed, air=0):
        seed = [(x*.05,y*.05,.6+z*.05,1,1,0,speed*(3 if (x+y)%2 else -3),0)
                for x in range(-5,6) for y in range(-5,6) for z in range(6)]
        if air:
            # The second marker expires in just one of the two takes.
            # Subsequent donors move rows without changing birth IDs.
            seed.insert(1,(0,0,.73,-air,0,0,0,-.1))
        with src.open("wb") as f:
            for k in range(6):
                f.write(struct.pack("<4f2I",.1,0,1/48,1000,0 if k else len(seed),1))
                if not k:
                    for row in seed:
                        f.write(struct.pack("<8f",*row))
                f.write(struct.pack("<12f",*floor))
        run_study()
        with dst.open("rb") as f:
            for k in range(6):
                n, = struct.unpack("<I",f.read(4))
                rows = list(struct.iter_unpack("<8f",f.read(32*n)))
                assert abs(sum(max(0,r[3]) for r in rows)-len(seed)+bool(air))<1.e-4
                if speed:
                    # No moving walls or inflow. Include recoil and the
                    # change in potential energy of all water parcels.
                    def mechanical(points):
                        return sum(r[3]*(.5*sum(v*v for v in r[4:7])+9.81*r[2])
                                   for r in points if r[3]>0)
                    assert mechanical(rows) <= mechanical(seed)
                if speed==1 and not air and k==0:
                    # The rim sits on half-cell ties. Each tip still has wet
                    # support. Only fragments should leave the sheet here.
                    spray=[r[3] for r in rows if r[3]>0 and r[7]>0]
                    assert .9 < sum(spray) < 1.1 and max(spray)<.5, (sum(spray),max(spray,default=0))
                    assert any(r[3]<0 and r[7]>0 for r in rows)
                if air and k==0:
                    assert (rows[1][3]<0)==(air>1.e-6)
                if air and k==1:
                    return [r for r in rows if r[3]>0]
                if not speed:
                    assert n==len(seed) and all(r[7]==0 for r in rows)
            if speed:
                assert any(r[3]>0 and r[7]>1/48 for r in rows)
                assert any(r[3]<0 and r[7]<0 for r in rows)
                assert any(r[3]<0 and r[7]>0 for r in rows)
                drops = [r for r in rows if r[3]>0 and r[7]>0]
                assert len({r[:3] for r in drops}) == len(drops)
                assert len({r[3] for r in drops}) > 1
                return dst.read_bytes(), sum(r[3] for r in drops), sum(
                    r[3]*sum(v*v for v in r[4:7]) for r in drops)
    sheet(0)
    strong = sheet(1)
    assert strong == sheet(1)
    weak = sheet(.5)
    assert strong[1]>weak[1] and strong[2]>weak[2]
    assert sheet(1,1e-8)==sheet(1,.001)

    # World tick 2 has no physical duration. The inlet must neither emit
    # nor integrate. Restart in a new process from that paused boundary.
    scene = Path(directory)/"scene"
    resumed = Path(directory)/"resumed"
    shutil.copytree(Path(__file__).with_name("break.vsim"),scene)
    manifest = scene/"manifest.json"
    spec = json.loads(manifest.read_text())
    spec["clock"]["spans"] = [dict(ticks=1,dt=d) for d in ("1/24","0","1/24")]
    spec["intent"] = [dict(kind="liquid",name="Feed",material="water",targets=["A"],
                           voxel=.1,profile=dict(density=1000,viscosity=1e-6),
                           x=1,y=0,z=2,sx=.2,sy=.2,sz=.1,vx=0,vy=0,vz=-2,inflow=1)]
    spec["schemas"]["liquid.0"] = [dict(name=k,type=t,roles=3,unit=u) for k,t,u in
                                    (("P","f32x3","m"),("v","f32x3","m/s"),("liquid.weight","f32",""),
                                     ("liquid.area","f32","m2"),("liquid.gas_volume","f32","m3"),("liquid.age","f32","s"),("liquid.phase","u32",""),
                                     ("liquid.id","u64",""))]

    def markers(k):
        index = json.loads((live/"ticks"/f"{k:06}.json").read_text())
        return index["tables"]["liquid.0"]

    def column(name,fmt):
        for block in markers(k)["columns"][name]:
            with (live/"packs"/(block["pack"]+".pack")).open("rb") as f:
                f.seek(block["offset"])
                yield from struct.iter_unpack(fmt,f.read(block["bytes"]))

    # A 0.2 mm drain through an initially stationary fill intersects
    # only 8 g, even when centred exactly on a 50 mm marker layer.
    for shift in (0,.01,-.000001,.000001):
        live=Path(directory)/f"layer-{shift}"
        fill=dict(center=[1,0,2],size=[.2]*3,behavior="GEOMETRY",velocity=[0]*3)
        cut=dict(center=[1.025+shift,0,2],size=[.0002,.5,.5],behavior="OUTFLOW",velocity=[0]*3)
        layer=dict(spec,gravity=[0]*3,clock=dict(spec["clock"],spans=[dict(ticks=1,dt="1/120")]),
                   intent=[dict(kind="liquid",name="Pool",material="water",targets=["A"],
                                voxel=.1,profile=spec["intent"][0]["profile"],
                                bounds=[[-5]*3,[5]*3],boxes=[fill,cut])])
        manifest.write_text(json.dumps(layer))
        request(b"bake",scene,live)
        k=0
        weights=[m for m, in column("liquid.weight","<f")]
        kg=sum(weights)*1000*.05**3
        assert math.isclose(kg,7.992,abs_tol=1e-5),(shift,kg)
        cx=sum(v[0]*w for v,w in zip(column("P","<3f"),weights))/sum(weights)
        assert math.isclose(cx,(8-.008*cut["center"][0])/7.992,abs_tol=1.e-6),(shift,cx)
        # A local drain must not resample the other three layers.
        xs=[x for x,y,z in column("P","<3f")]
        for x in (.925,.975,1.075):
            assert xs.count(struct.unpack("<f",struct.pack("<f",x))[0])==16,(x,sorted(set(xs)))
        report=json.loads((live/"report.json").read_text())
        assert math.isclose(report["liquid_drained_kg"],.008,abs_tol=1e-5),report

    # A second cut visits the undrained siblings of the first cut.
    # The intersection must be counted exactly once in either order.
    cross=dict(cut,center=[1,.025,2],size=[.5,.0002,.5])
    for order,pair in enumerate(([cut,cross],[cross,cut])):
        live=Path(directory)/f"cross-{order}"
        layer["intent"][0]["boxes"]=[fill,*pair]
        manifest.write_text(json.dumps(layer))
        request(b"bake",scene,live)
        k=0
        kg=sum(m for m, in column("liquid.weight","<f"))*1000*.05**3
        assert math.isclose(kg,8*.999**2,abs_tol=1.e-5),(order,kg)
        report=json.loads((live/"report.json").read_text())
        assert math.isclose(report["liquid_drained_kg"],8-kg,abs_tol=1.e-5),report

    # One wet tile in a 512-cell tank. At 3 m/s the transfer halo
    # crosses the next tile edge during the first two ticks.
    sparse = dict(spec, gravity=[0,0,0], clock=dict(spec["clock"],spans=[dict(ticks=2,dt="1/24")]),
                  intent=[dict(kind="liquid",name="Feed",material="water",targets=["A"],
                               voxel=.0625,profile=dict(density=1000,viscosity=1e-6),
                               bounds=[[-16]*3,[16]*3],
                               boxes=[dict(center=[1.25,.25,2.25],size=[.0625]*3,
                                           behavior="GEOMETRY",velocity=[3,0,0])])])
    live, k = Path(directory)/"sparse", 2
    manifest.write_text(json.dumps(sparse))
    request(b"bake",scene,live)
    assert markers(k)["count"]==8
    assert min(x for x,y,z in column("P","<3f"))>1.4

    live = Path(directory)/"live"
    # A weak wet shear cannot pay for a closed pocket. Removing gravity
    # must not give it an infinite pocket radius and zero Laplace pressure.
    slow = dict(spec, gravity=[0,0,0], clock=dict(spec["clock"],spans=[dict(ticks=2,dt="1/96")]),
                intent=[dict(kind="liquid",name="Feed",material="water",targets=["A"],
                             voxel=.01,profile=dict(density=1000,viscosity=1e-6),
                             bounds=[[-.25,-.25,.75],[.25,.25,1.25]],
                             boxes=[dict(center=[.02*i,0,1],size=[.04,.16,.08],
                                         behavior="GEOMETRY",velocity=[0,.2+i*.05,0])
                                    for i in (-1,1)])])
    still = Path(directory)/"low-gravity"
    manifest.write_text(json.dumps(slow))
    request(b"bake",scene,still)
    assert json.loads((still/"ticks/000002.json").read_text())["tables"]["liquid.0"]["count"]==8192

    # A CFL edit or a higher Max must never undercut automatic motion.
    def travel(label, speed, cfl=None, low=1, high=4, inlet=False):
        dest = Path(directory)/("travel-"+label)
        box = dict(center=[-.1,0,1],size=[.02]*3,behavior="GEOMETRY",velocity=[speed,0,0])
        row = dict(slow["intent"][0], boxes=[box])
        if inlet:
            row = dict(spec["intent"][0], voxel=.0625, sx=.03125, sy=.125, sz=.125, vx=speed, vz=0)
        if cfl is not None:
            row["timesteps"] = dict(cfl=cfl,min=low,max=high)
        clock = dict(slow["clock"],spans=[dict(ticks=1,dt="1/32" if inlet else "1/40")])
        manifest.write_text(json.dumps(dict(slow,intent=[row],clock=clock)))
        request(b"bake",scene,dest)
        result = json.loads((dest/"report.json").read_bytes())
        return result["liquid_projections"],any("CFL" in w for w in result["warnings"])
    assert travel("auto",8)==(10,False)
    assert travel("raised",8,2,1,5)==(10,False)
    assert travel("limited",8,1)==(10,True)
    assert travel("raised-limited",8,1,1,5)==(10,True)
    assert travel("faster",8,1,1,20)==(20,False)
    assert travel("coarser",8,3)==(10,False)
    # The first of eight steps fills an empty tank without a projection.
    assert travel("fresh",2,.125,1,100,inlet=True)==(7,False)
    assert travel("equal",.4,.125,4,4)==(4,True)
    # The inlet pitch forces six steps despite Max 4. It meets a
    # five-step CFL target but must still report an eight-step miss.
    assert travel("covered",6,.6,4,4,inlet=True)==(5,False)
    assert travel("missed",6,.375,4,4,inlet=True)==(5,True)

    # A free 32 by 32 cell inlet crosses two marker pitches per frame.
    # Eight pressure intervals should deliver the same particles,
    # mass, centre of mass and momentum as two.
    jet = dict(spec["intent"][0], voxel=.0625, x=4, z=3, sx=.03125, sy=2, sz=2, vx=2, vz=0)
    for name, timing in (("auto",{}),("fine",dict(timesteps=dict(cfl=.125,min=1,max=100)))):
        live, k = Path(directory)/("jet-"+name), 1
        row = dict(jet, **timing)
        clock = dict(slow["clock"],spans=[dict(ticks=k,dt="1/32")])
        manifest.write_text(json.dumps(dict(slow,intent=[row],clock=clock)))
        request(b"bake",scene,live)
        result = json.loads((live/"report.json").read_bytes())
        assert markers(k)["count"]==8192, (name,markers(k)["count"])
        assert math.isclose(result["liquid_admitted_kg"],250,rel_tol=1e-5)
        mass = [m for m, in column("liquid.weight","<f")]
        assert math.isclose(sum(mass),8192,rel_tol=1e-5)
        for key, expected in (("P",4+.015625),("v",2)):
            mean = sum(m*v[0] for m,v in zip(mass,column(key,"<3f")))/sum(mass)
            assert math.isclose(mean,expected,abs_tol=1e-5), (key,mean)
    # A half-cell sheet runs along the closed Y plane. The centres
    # stay .25 cells off the wall while filling two pitches per frame.
    sheet = dict(center=[4,.015625,3],size=[.03125,.03125,.25],
                 behavior="FLUX",velocity=[2,0,0])
    for name, timing in (("auto",{}),("fine",dict(timesteps=dict(cfl=.125,min=1,max=100)))):
        live, k = Path(directory)/("sheet-"+name), 1
        row = dict(slow["intent"][0],voxel=.0625,boxes=[sheet],closed=4,
                   bounds=[[3,0,2],[5,1,4]],**timing)
        clock = dict(slow["clock"],spans=[dict(ticks=k,dt="1/32")])
        manifest.write_text(json.dumps(dict(slow,intent=[row],clock=clock)))
        request(b"bake",scene,live)
        assert markers(0)["count"]==8
        assert markers(k)["count"]-markers(0)["count"]==16, (name,markers(k)["count"])
        assert all(math.isclose(m,1,abs_tol=1e-5) for m, in column("liquid.weight","<f"))
        assert all(math.isclose(y,.015625,abs_tol=1e-6) for x,y,z in column("P","<3f"))
    # With gravity the jet has two quadrature points per pitch.
    # Five intervals straddle pitch boundaries. Keep the flow running
    # across frames so that each refill sees the previous layer.
    live, k = Path(directory)/"jet-odd", 3
    row = dict(jet,sy=.125,sz=.125,timesteps=dict(cfl=2,min=5,max=5))
    clock = dict(slow["clock"],spans=[dict(ticks=k,dt="1/32")])
    manifest.write_text(json.dumps(dict(slow,intent=[row],clock=clock,gravity=[0,0,-9.81],
                                        rigid=dict(slow["rigid"],substeps=1))))
    request(b"bake",scene,live)
    assert markers(k)["count"]==192, markers(k)["count"]
    mass = sum(m for m, in column("liquid.weight","<f"))
    assert math.isclose(mass,96,rel_tol=5e-5), mass
    live = Path(directory)/"live"

    # Travel starts at .2604 cells. With the two rigid boundaries a
    # target of .08 requires four steps, the same as a forced minimum.
    def timed(label, cfl, low, high):
        dest = Path(directory)/label
        row = dict(slow["intent"][0], timesteps=dict(cfl=cfl,min=low,max=high))
        manifest.write_text(json.dumps(dict(slow,intent=[row])))
        subprocess.run([sys.argv[2],scene,dest,"--checkpoint-every","1"],check=True)
        return dest
    def first_liquid(dest):
        return json.loads((dest/"ticks/000001.json").read_bytes())["tables"]["liquid.0"]["hash"]
    short = timed("adaptive",.08,1,100)
    assert first_liquid(short)!=first_liquid(still)
    assert first_liquid(short)==first_liquid(timed("minimum",2,4,100))
    capped = timed("capped",1e-20,2,4)
    assert first_liquid(short)==first_liquid(capped)
    assert any("CFL" in line for line in json.loads((capped/"report.json").read_bytes())["warnings"])
    saved = Path(directory)/"restart-capped"
    subprocess.run([sys.argv[2],capped,saved,"--resume","1"],check=True)
    assert (json.loads((saved/"report.json").read_bytes())["warnings"] ==
            json.loads((capped/"report.json").read_bytes())["warnings"])
    limited = timed("one-step",2,1,1)
    assert first_liquid(limited)==first_liquid(still)
    assert any("Max Steps" in line for line in json.loads((limited/"report.json").read_bytes())["warnings"])
    again = timed("repeat-short",.08,1,100)
    restart = Path(directory)/"restart-short"
    subprocess.run([sys.argv[2],short,restart,"--resume","1"],check=True)
    for file in ("ticks/000002.json","packs/000002.pack"):
        assert (short/file).read_bytes()==(again/file).read_bytes()==(restart/file).read_bytes()

    # Check initial seeding at the lower bound. Pause the break fixture so
    # its metre-scale rigid motion cannot exceed the fine sweep budget.
    tiny = Path(directory)/"fine"
    feed = spec["intent"][0]
    fine = dict(spec, intent=[dict(feed, inflow=0, vz=0, voxel=.0001, sx=.001, sy=.001, sz=.001)])
    fine["clock"] = dict(spec["clock"],spans=[dict(ticks=1,dt="0")])
    manifest.write_text(json.dumps(fine))
    subprocess.run([sys.argv[2],scene,tiny],check=True)
    live, k = tiny, 0
    assert markers(k)["count"]==8000
    # A resting fill samples its six planes uniformly. Horizontal
    # jitter alone would wrinkle the reconstructed top surface.
    for axis in zip(*column("P","<3f")):
        assert len(set(axis))==20
    live = Path(directory)/"live"

    # Rigid boundaries can refine a valid water clock beyond 128.
    many = dict(spec, rigid=dict(spec["rigid"],substeps=129),
                intent=[dict(feed, inflow=0, vz=0)],
                clock=dict(spec["clock"],spans=[dict(ticks=1,dt="1/240")]))
    manifest.write_text(json.dumps(many))
    subprocess.run([sys.argv[2],scene,Path(directory)/"many-steps"],check=True)

    # Reject an oversized 5 mm source before allocating quadrature or
    # publishing tick zero. The error must survive engine routing.
    failed = Path(directory)/"too-large"
    spec["intent"][0].update(inflow=0,voxel=.005,sx=2,sy=2,sz=2)
    manifest.write_text(json.dumps(spec))
    run = subprocess.run([sys.argv[2],scene,failed],capture_output=True)
    assert run.returncode and not list((failed/"ticks").glob("*.json"))
    # Admission fails before the output take (and its report) exists.
    error = json.loads(run.stderr.split(b"ERROR ")[-1])
    assert error["code"]=="liquid.capacity" and "voxel" in error["fix"],error
    spec["intent"][0].update(voxel=.1,sx=.2,sy=.2,sz=.1)
    # A valid but too-fast liquid interval must survive engine routing.
    failed = Path(directory)/"too-fast"
    spec["intent"][0].update(inflow=0,vz=-1000)
    manifest.write_text(json.dumps(spec))
    run = subprocess.run([sys.argv[2],scene,failed],capture_output=True)
    assert run.returncode
    error = json.loads((failed/"report.json").read_text())["error"]
    assert error["module"]=="liquid" and error["code"]=="liquid.interval", error
    assert "frame interval" in error["fix"] and "voxel" in error["fix"], error
    spec["intent"][0].update(inflow=1,vz=-2)
    manifest.write_text(json.dumps(spec))
    subprocess.run([sys.argv[2],scene,live,"--checkpoint-every","1"],check=True)
    subprocess.run([sys.argv[2],live,resumed,"--resume","2"],check=True)
    if os.name == "posix":
        # A stop during a submission can only resume from a completed save.
        # Wait for tick 2 so the requested save at tick 1 is on disk.
        partial = Path(directory)/"partial"
        continued = Path(directory)/"continued"
        spec["clock"]["spans"] = [dict(ticks=8,dt="1/24")]
        manifest.write_text(json.dumps(spec))
        with subprocess.Popen([sys.argv[2],scene,partial,"--checkpoint-every","1"],stdout=subprocess.PIPE) as process:
            for done in (1,2,3):
                assert process.stdout.readline() == f"PROGRESS {done} 9\n".encode()
            process.send_signal(signal.SIGINT)
            process.communicate(timeout=30)
            assert process.returncode == 2
        report = json.loads((partial/"report.json").read_text())
        tick = report["resume_tick"]
        assert report["cancelled"] and report["resumable"] and 1 <= tick <= report["last_tick"] < 8, report
        subprocess.run([sys.argv[2],partial,continued,"--resume",str(tick)],check=True)
        fresh = Path(directory)/"fresh"
        request(b"bake",scene,fresh)
        for k in range(9):
            for file in (f"ticks/{k:06}.json", f"packs/{k:06}.pack"):
                assert (fresh/file).read_bytes() == (continued/file).read_bytes(), file
        spec["clock"]["spans"] = [dict(ticks=1,dt=d) for d in ("1/24","0","1/24")]
        manifest.write_text(json.dumps(spec))
    # Overlapped Blender export must produce the identical take, including
    # the paused tick. A path is published only after export succeeds.
    exported = Path(directory)/"from export"
    path = str(scene).encode("utf8") if os.name == "nt" else os.fsencode(scene)
    subprocess.run([sys.argv[2],"export","liquid",exported,"--checkpoint-every","1"],
                   input=path+b"\0",check=True)
    for file in ("ticks/000003.json","packs/checkpoint-000003.pack","checkpoints/000003.json"):
        assert (live/file).read_bytes()==(exported/file).read_bytes(),file
    # The second request reuses both pipelines and dirty buffers. Compare
    # output and checkpoint bytes to the standalone process.
    repeated = [Path(directory)/name for name in ("worker1", "worker2")]
    requests = b"warm\0ready\0" + b"".join(b"export\0liquid\0" + str(out).encode("utf8") + b"\0" + path + b"\0"
                        for out in repeated)
    worker = subprocess.run([sys.argv[2],"--worker-v1"], input=requests, capture_output=True)
    assert not worker.returncode and worker.stdout.splitlines().count(b"END")==2, worker
    for out in repeated:
        for file in ("ticks/000003.json","packs/000003.pack"):
            assert (live/file).read_bytes()==(out/file).read_bytes(),file
        # Blender deletes the take of its worker, so nobody could go on from its end.
        assert not list(out.glob("*/checkpoint*")) and not json.loads((out/"report.json").read_text())["resumable"]
    aborted = subprocess.run([sys.argv[2],"export","liquid",Path(directory)/"aborted"],
                             input=b"",capture_output=True)
    assert aborted.returncode and b"cli.export" in aborted.stdout+aborted.stderr

    assert markers(0)["count"]==0 and markers(1)["count"]==64
    assert markers(2)["hash"]==markers(1)["hash"] and markers(3)["count"]==128
    for file in ("ticks/000003.json","packs/checkpoint-000003.pack","checkpoints/000003.json"):
        assert (live/file).read_bytes()==(resumed/file).read_bytes(),file

    # A submerged port has no initial vacancies, but the surface can rise.
    # A separate study covers the longer, walled channel and the restart.
    live, k = Path(directory)/"submerged", 2
    feed = dict(center=[1,0,2], size=[.1]*3, behavior="FLUX", velocity=[1,0,0])
    above = dict(feed, center=[1,0,2.1], behavior="GEOMETRY", velocity=[0]*3)
    below = dict(above, center=[1,0,1.9])
    sides = [dict(above, center=[1+dx,dy,2], size=[.1,.3 if dx else .1,.3])
             for dx,dy in ((-.1,0),(.1,0),(0,-.1),(0,.1))]
    row = dict(sparse["intent"][0], voxel=.05, boxes=[feed,above,below,*sides])
    clock = dict(spec["clock"], spans=[dict(ticks=k,dt="1/40")])
    manifest.write_text(json.dumps(dict(sparse,clock=clock,intent=[row])))
    request(b"bake",scene,live)
    report=json.loads((live/"report.json").read_text())
    assert report["liquid_rejected_kg"]==0 and not report["warnings"],report
    kg=sum(w for w, in column("liquid.weight","<f"))*1000*.025**3
    assert math.isclose(kg,27.5,abs_tol=1e-4),kg
    assert math.isclose(report["liquid_admitted_kg"],kg,abs_tol=1e-4)

    # A translating refill exactly vacates a stratum per 1/40 second.
    # Check the source momentum and volume on two frame schedules, and
    # intercept a parcel between contact samples with a 0.2 mm sink.
    original=spec["intent"][0]
    source=dict(center=[1.023,0,2],size=[.05]*3,behavior="REFILL",velocity=[2,0,0])
    sink=dict(center=[1.055,0,2],size=[.0002,.5,.5],behavior="OUTFLOW",velocity=[0]*3)
    for k,dt,drain in ((1,"1/20",False),(2,"1/40",False),(1,"1/20",True)):
        live=Path(directory)/f"budget-{k}-{drain}"
        spec["clock"]["spans"]=[dict(ticks=k,dt=dt)]
        spec["intent"]=[dict(kind="liquid",name="Feed",material="water",targets=["A"],
                             voxel=.1,profile=original["profile"],bounds=[[-5]*3,[5]*3],
                             boxes=[source,sink] if drain else [source])]
        manifest.write_text(json.dumps(spec))
        request(b"bake",scene,live)
        assert markers(0)["count"]==1
        assert markers(k)["count"]==(2 if drain else 4*k+1),markers(k)
        if not drain:
            mass=[m for m, in column("liquid.weight","<f")]
            momentum=sum(m*v[0] for m,v in zip(mass,column("v","<3f")))
            # Each contact sample rounds the world position to float32.
            assert math.isclose(sum(mass),3,rel_tol=1e-5),mass
            assert math.isclose(momentum,6,rel_tol=1e-5),momentum
        balance=json.loads((live/"report.json").read_text())
        assert balance["liquid_escaped_kg"]==0
        assert math.isclose(balance["liquid_drained_kg"],.25 if drain else 0,abs_tol=1e-6)
        assert math.isclose(balance["liquid_admitted_kg"],.375,abs_tol=1e-6)
    # A standalone closed plane participates without a box collider.
    # The opposite face stays open with the same mask.
    for closed in (1, 2):
        live=Path(directory)/f"border-{closed}"
        spec["intent"][0].update(closed=closed,bounds=[[-5]*3,[1.06,5,5]],
                                 boxes=[dict(source,behavior="GEOMETRY")])
        manifest.write_text(json.dumps(spec))
        request(b"bake",scene,live)
        balance=json.loads((live/"report.json").read_text())
        assert markers(1)["count"]==int(closed==2)
        assert math.isclose(balance["liquid_escaped_kg"],.125 if closed==1 else 0,abs_tol=1e-6)
        if closed==2:
            assert next(column("P","<3f"))[0]<=1.060001
            assert next(column("v","<3f"))[0]==0
    spec["intent"][0].pop("closed")
    spec["intent"][0]["bounds"]=[[-5]*3,[5]*3]
    # Tangential displacement matters on each inward face. An internal
    # seam has no area, even either side of a float32 velocity tie.
    spec["clock"]["spans"]=[dict(ticks=1,dt="1/40")]
    k=1
    for vy in (2-2**-22,2+2**-22):
        for tiles in (1,2):
            live=Path(directory)/f"oblique-{vy}-{tiles}"
            boxes=[dict(source,center=[1.023,(i+.5)*.1/tiles,2],
                        size=[.05,.1/tiles,.05],velocity=[2,vy,0]) for i in range(tiles)]
            spec["intent"][0]["boxes"]=boxes
            manifest.write_text(json.dumps(spec))
            request(b"bake",scene,live)
            balance=json.loads((live/"report.json").read_text())
            q=1000*(.1*.05*2+.05*.05*vy)
            assert math.isclose(balance["liquid_admitted_kg"],.25+q/40,rel_tol=1e-5),balance
            weights=[w for w, in column("liquid.weight","<f")]
            assert math.isclose(sum(weights)*.125,.25+q/40,rel_tol=1e-5)
            # x-face births originate on x=.998 at y=.025 or .075.
            births=list(column("P","<3f"))[2:]
            assert any(.998<x<1.023 and abs((y-.025)-(x-.998))<1e-5 for x,y,z in births),births
    # A narrow tile adjacent to a long one across a near-zero seam
    # must not contribute another upstream face after float rounding.
    live=Path(directory)/"unequal"
    spec["intent"][0]["boxes"]=[dict(source,center=[x+1e-7,2,2],size=[w,.05,.05])
                                for x,w in ((-.5,1),(.005,.01))]
    manifest.write_text(json.dumps(spec))
    request(b"bake",scene,live)
    balance=json.loads((live/"report.json").read_text())
    assert math.isclose(balance["liquid_admitted_kg"],2.5*(1.01+2/40),rel_tol=1e-5),balance
    # Reservoir and initial fill must both respect the fixture at tick 0.
    live=Path(directory)/"buried"
    spec["intent"][0]["boxes"]=[dict(source,behavior="RESERVOIR",center=[0,0,2],velocity=[0]*3)]
    manifest.write_text(json.dumps(spec))
    request(b"bake",scene,live)
    assert markers(0)["count"]==markers(1)["count"]==0
    assert json.loads((live/"report.json").read_text())["liquid_rejected_kg"]>0
    # The initial box overlaps the solid too. The warning counts just
    # this interval's prescribed supply, in litres at the inlet.
    live=Path(directory)/"blocked"
    spec["intent"][0]["boxes"]=[dict(source,behavior="FLUX",center=[0,0,2])]
    manifest.write_text(json.dumps(spec))
    messages=request(b"bake",scene,live)
    report=json.loads((live/"report.json").read_text())
    assert report["liquid_admitted_kg"]==0 and len(report["warnings"])==1,report
    assert "0.125 L" in report["warnings"][0] and "solid" in report["warnings"][0]
    assert "WARNING " in messages and "0.125 L" in messages,messages
    # A four-layer vertical source accelerates under gravity. Neither
    # its length nor its downstream vacancies multiply the inlet rate.
    live=Path(directory)/"nozzle"
    source.update(size=[.05,.05,.2],velocity=[0,0,-2])
    spec["intent"][0]["boxes"]=[source]
    spec["clock"]["spans"]=[dict(ticks=4,dt="1/30")]
    manifest.write_text(json.dumps(spec))
    request(b"bake",scene,live)
    for k in range(5):
        mass=sum(m for m, in column("liquid.weight","<f"))
        assert math.isclose(mass,4+4*k/3,rel_tol=1e-5),(k,mass)
    # The last half-step has two centroids with distinct flight
    # times. Their velocities must resolve the acceleration gradient.
    tips=sorted((p[2],v[2]) for p,v in zip(column("P","<3f"),column("v","<3f")))[-2:]
    assert tips[0][1]<tips[1][1]<-2, tips
    # The distal centroid crosses a thin drain during its birth step.
    # The original four markers are downstream and the last proximal
    # sample has yet to reach the drain. No new water can pass it.
    live=Path(directory)/"birth-drain"
    spec["intent"][0]["boxes"].append(dict(sink,center=[1.023,0,2.084],size=[.5,.5,.0002]))
    spec["clock"]["spans"]=[dict(ticks=1,dt="1/40")]
    manifest.write_text(json.dumps(spec))
    request(b"bake",scene,live)
    k=1
    mass=sum(m for m, in column("liquid.weight","<f"))
    heights=sorted(p[2] for p in column("P","<3f"))
    assert 4<mass<=4.5 and len(heights)==5 and heights[-1]>2.084,(mass,heights)
    spec["intent"]=[original]

    # Strike the fixture, pause with live spray and air, then resume
    # at a different clock rate through compaction and re-entry.
    spec["clock"]["spans"] = [dict(ticks=6,dt="1/24"),dict(ticks=1,dt="0"),dict(ticks=2,dt="1/48")]
    spec["intent"][0].update(voxel=.08,x=.25,z=3.25,sx=.8,sy=.8,sz=.55,vz=-4,inflow=0)
    manifest.write_text(json.dumps(spec))
    live,resumed = Path(directory)/"impact",Path(directory)/"impact-resumed"
    subprocess.run([sys.argv[2],scene,live,"--checkpoint-every","1"],check=True)
    phases = set()
    for block in markers(6)["columns"]["liquid.phase"]:
        with (live/"packs"/(block["pack"]+".pack")).open("rb") as f:
            f.seek(block["offset"])
            phases.update(p for p, in struct.iter_unpack("<I",f.read(block["bytes"])))
    # Spray also enables classification of detached bulk water (phase 4).
    # This impact can separate components lighter than eight marker units,
    # including a group of eight light samples. The controlled drop below
    # tests detachment independently of the wall response.
    assert phases-{4}=={0,1,2,3},phases
    # Area and volume shrink together. A split or a compaction must
    # preserve each surviving parcel's breakup radius, including at pause.
    radii = {}
    decayed = False
    for k in range(1,10):
        for (key,), (area,), (volume,) in zip(column("liquid.id","<Q"),
                column("liquid.area","<f"),column("liquid.gas_volume","<f")):
            assert math.isfinite(volume) and volume>=0 and (area>0)==(volume>0)
            if not area: continue
            radius=.75*volume/area
            if key in radii:
                old,initial=radii[key]
                assert math.isclose(old,radius,rel_tol=2e-5),(key,old,radius)
                decayed |= area<initial
            else:
                radii[key]=radius,area
    assert decayed and min(r for r,_ in radii.values())<.0025
    assert markers(6)["hash"]==markers(7)["hash"]
    subprocess.run([sys.argv[2],live,resumed,"--resume","7"],check=True)
    for file in ("ticks/000009.json","packs/checkpoint-000009.pack","checkpoints/000009.json"):
        assert (live/file).read_bytes()==(resumed/file).read_bytes(),file

    # Exercise the same impact through the importer's opt-in profile.
    def impact(label, **settings):
        spec["intent"][0]["whitewater"] = dict(
            dict(types=7,trappedair=[5,20],wavecrest=[2,8],energy=[1,5],
                 sampling=[40,200],lifetime=[4,10],buoyancy=.5,drag=.6), **settings)
        manifest.write_text(json.dumps(spec))
        take = Path(directory)/label
        request(b"bake",scene,take)
        table = json.loads((take/"ticks/000006.json").read_text())["tables"]["liquid.0"]
        phases = set()
        for block in table["columns"]["liquid.phase"]:
            with (take/"packs"/(block["pack"]+".pack")).open("rb") as f:
                f.seek(block["offset"])
                phases.update(p for p, in struct.iter_unpack("<I",f.read(block["bytes"])))
        return phases, table["hash"]

    assert impact("defaults")==(phases,markers(6)["hash"])
    disabled = impact("disabled",types=0)
    assert disabled[0]=={0}
    # Generation controls disable shedding, not the phase assignment
    # of existing detached water. Keep the same impact but supply
    # a separate half-cell drop. Separation of the bulk itself at
    # exactly tick six depends on the pressure response of the wall.
    # Keep this open, mostly empty spray fixture within 4096 tiles,
    # including its transfer halo, on 128 MiB storage bindings.
    spec["intent"]=[dict(kind="liquid",name="Feed",material="water",targets=["A"],
                         voxel=.08,profile=original["profile"],bounds=[[-4.5]*3,[4.5]*3],
                         boxes=[dict(center=[.25,0,3.25],size=[.8,.8,.55],
                                     behavior="GEOMETRY",velocity=[0,0,-4]),
                                dict(center=[2,0,4],size=[.04]*3,
                                     behavior="GEOMETRY",velocity=[0,0,0])])]
    detached=impact("below_threshold",energy=[999,1000])
    assert detached[0]=={0,4},detached
    assert impact("zero_rate",sampling=[0,0])==detached
    spec["intent"]=[original]
    assert impact("expired",lifetime=[0,.01])==disabled
    for phase in (1,2,3):
        actual=impact(f"only-{phase}",types=1<<(phase-1))[0]
        optional={4} if phase==1 else set()
        assert actual-optional=={0,phase},actual
    assert impact("no_lift",buoyancy=0,drag=0)[1]!=markers(6)["hash"]

    # Crush the same spray-producing impact against a closed plane.
    # Spray and its recoiling donor are placed *after* contact projection.
    spec["intent"]=[dict(kind="liquid",name="Feed",material="water",targets=["A"],
                         voxel=.08,profile=original["profile"],closed=63,
                         bounds=[[-5,-5,2.75],[5,5,5]],
                         boxes=[dict(center=[.25,0,3.25],size=[.8,.8,.55],
                                     behavior="GEOMETRY",velocity=[0,0,-4])])]
    live=Path(directory)/"spray-border"
    manifest.write_text(json.dumps(spec))
    subprocess.run([sys.argv[2],scene,live],check=True,stdout=subprocess.DEVNULL)
    assert json.loads((live/"report.json").read_text())["liquid_escaped_kg"]==0
    phases=set()
    for k in range(1,7):
        phases.update(phase for phase, in column("liquid.phase","<I"))
        assert all(z>=2.75 for x,y,z in column("P","<3f"))
    assert 1 in phases
    spec["intent"]=[original]

    # APIC keeps all three affine rows through a paused checkpoint,
    # including the donor permutation after drains and compaction.
    spec["intent"][0]["transfer"]="APIC"
    spec["schemas"]["liquid.0"].extend(
        dict(name="liquid.C"+a,type="f32x3",roles=2,unit="") for a in "xyz")
    manifest.write_text(json.dumps(spec))
    live,resumed = Path(directory)/"affine",Path(directory)/"affine-resumed"
    subprocess.run([sys.argv[2],scene,live,"--checkpoint-every","1"],check=True)
    assert markers(6)["hash"]==markers(7)["hash"]
    subprocess.run([sys.argv[2],live,resumed,"--resume","7"],check=True)
    for file in ("ticks/000009.json","packs/checkpoint-000009.pack","checkpoints/000009.json"):
        assert (live/file).read_bytes()==(resumed/file).read_bytes(),file

    runner.stdin.close()
    assert runner.wait()==0
