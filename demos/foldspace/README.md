# Foldspace

Fly through a recursive 3D structure, then switch to Orbit to see the shape
that generates it. A local Python server compiles geometry changes with
Spark. The browser renders with WebGL 2 on your own machine.

```sh
make foldspace
```

Run from the repository root with Python 3, Make and a C++17 compiler.
If the browser doesn't open, visit [localhost:8777](http://127.0.0.1:8777/).
Stop the server with Ctrl+C. For another port, run `make lib` followed by
`python3 -m demos.foldspace --port 8888 --open`.

![Orchid in fly-through mode](orchid.jpg)

| Control | Action |
| --- | --- |
| Drag / scroll | Steer or rotate / zoom |
| Left and right arrows | Switch between Citadel, Orchid, Reef and Vault |
| D | Switch between fly-through and orbit |
| M | Generate a new shape and palette |
| Remix | Adjust fold parameters, change colors and inspect the compiled kernel |
| Double-click or R | Reset the camera |
| Space | Pause or resume |
| H / Escape | Toggle controls / restore controls and close Remix |
| S | Save a PNG without the interface |

## From kernel to image

Each fold takes a point, rotates it, reflects its coordinates into a common
ordering, scales the result and shifts it. Applying the same fold repeatedly
creates detail at successively smaller scales. In flight mode the renderer
mirrors the shape around a central passage and repeats it along the flight path.

On a geometry edit, Spark emits an SM89 cubin for a single fold. The server
decodes its instructions, checks register timing and compares the recovered
expressions with the source IR. It translates those expressions into a GLSL
function. The browser compiles that function together with the ray marcher,
lighting and camera code. Camera and palette edits reuse the current shader.

Open **Remix → Inside the compiler** to inspect the IR, decoded instructions
and GLSL. The optional cubin export takes input pointers in first-use order
(`x`, `z`, `y`), output pointers in `x`, `y`, `z` order, then a uint32 count.
Only the fold is in this binary. WebGL executes the translated arithmetic,
which can round FP32 expressions differently from CUDA.

The Spark timer measures Python expression lowering and native compilation.
It excludes decoding, network latency, WebGL shader linking and rendering.
The instruction count covers the kernel through EXIT. The frame counter
measures browser animation callbacks and resolution adapts to frame rate.
