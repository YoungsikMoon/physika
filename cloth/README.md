# Physika's cloth

Cloth for any program: a C library with one header, [include/physika_cloth.h](include/physika_cloth.h), and the same
for Python with numpy arrays, [python/physika_cloth.py](python/physika_cloth.py). It knows no Blender, no file format
and no rest of Physika. Arrays in, positions out, in metres, seconds and kilograms.

```sh
cmake -S cloth -B cloth/build && cmake --build cloth/build --parallel && ctest --test-dir cloth/build
```

Needs a C++20 compiler (GCC or Clang), no other library. On x86 the processor needs AVX2 (`-DCLOTH_HERE=ON`: whatever this one has).
Built and tested on Linux with GCC so far.

With an NVIDIA card (Turing or later) it runs there, several times to some twenty times faster. For that the build on Linux
and Windows fetches NVIDIA's compiler library (nvrtc 11.8, 23 MB, checked). Whoever uses the
library needs the driver, 520 or later, and nothing else, and without a card the processor does the work. `cloth_devices` lists what
there is. What the card doesn't know yet, or an error there, is an error of the call. Name the device `cpu` to have it done there.

```python
from physika_cloth import Library
from physika_fabrics import FABRICS

cloth = Library('cloth/build/libphysika_cloth.so').cloth(rest=points, triangle=triangles, fabric=FABRICS['denim'], hold=hold)
for frame in range(100):
    report = cloth.step(seconds=1 / 24, gravity=(0, 0, -9.81), target=where_it_is_held(frame))
    x, v = cloth.read()
```

`hold` is -1 for a point that is carried along, 0 for a free one, or the stiffness of a spring to its target in N/m.
The fabrics are measured ones, each with its source in [python/physika_fabrics.py](python/physika_fabrics.py).

What it holds to: cloth that starts free of crossings doesn't cross itself or the body it is given. Where a body presses
cloth between two of its own parts harder than anything could hold, the skin gives way there and not the cloth. With
`count` every step's crossings are counted, apart from all that solves. On the processor the result has the same bits for any number of
threads on one machine, and on a card two runs of the same have given the same bits in all our tests. A step that it can't solve is an error with a reason, and the
cloth is then as it was before.

MIT or Apache-2.0, as you like. No code of others is in it.
