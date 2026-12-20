# PythonStormSeaTerminal Repository Instructions

## Scope

PythonStormSeaTerminal is a single Python 3 script, `stormsea.py`, that draws a sailing ship in a storm on an FFT ocean in the terminal with 24-bit ANSI colour half blocks. It uses the standard library only and has no build step. `checks/js-twin.mjs` is a Node script that compares it with its three.js twin. Do not add third-party packages (numpy included), a `requirements.txt`, a framework, a curses dependency, a backend or analytics unless the project owner explicitly asks.

## Behavior contracts

- Standard library only. `termios` and `tty` are optional: without them (non-POSIX) the scene plays without keyboard or mouse controls.
- The scene logic (the `SIM` section, from `G = 9.81` down to `sky_step`) is a line-for-line port of the `SIM-START` ... `SIM-END` block in the three.js page (`ThreeJSWebGPUStormSea/index.html`): same constants and tables (`CASCADES`, `WEATHERS`, `SHIP`, `SPRING`, `SHOTS`, `BOLT`), same function order and names in snake_case, same order of rng calls and the same floating-point operation order, so the same seed gives the same numbers in both. Keep the two in step, and never change the page to make the port pass.
- Do not use `sum()` on floats inside the port: since Python 3.12 it uses compensated summation and stops matching the page's plain `+=` loops.
- `make_buoy` keeps per-mode `kx`, `kz`, `w` and `j` lists that the page recomputes in its loops; they are the same values, kept only for speed.
- The renderer does not call the ported `ocean_fields` per frame (about 55 ms per cascade). `FastOcean` computes the same fields (h, slopes, Jacobian terms) with complex lists and precomputed FFT gathers; `--selftest` checks it against `ocean_fields` to 1e-9. Any change to the spectrum must land in both.
- Each terminal cell is an upper half block `▀`: foreground = top pixel, background = bottom pixel. The camera has a 42° vertical field of view and no roll. Sea pixels cast a ray to y = 0 (plus one parallax step within 400 m), sample both cascades bilinearly, and shade with Schlick Fresnel (F0 0.02), the sky reflection, a sun glint, foam `clamp((0.5 - J) * 1.6, 0, 1)` decaying by `exp(-dt / 1.6)`, and exponential-squared fog to the weather's horizon colour. The sky mixes toward grey by `1 - sky` and is scaled by `sky`, as on the page.
- The ship is a procedural stand-in for the page's glTF model in its metres (hull x -10.3 to 11.6, beam ±2.6, main mast top 22.6 in model coordinates, draft 1.3), posed with the sim's yaw, pitch and roll in that order.
- Weather: `calm`, `rough`, `storm`; `W` blends to the next over `BLEND_TIME` = 4 s. Camera: `auto` plus the five `SHOT_ORDER` shots; `C` cycles them. Lightning strikes on its own only in a storm; `L` strikes 600 m ahead and a left click strikes the sea point under the pointer.
- Everything that depends only on the terminal size is built once in `View`. In the live view, below 12 fps the sea and sky are drawn at half width; above 22 fps it goes back. A frame must stay under 100 ms at 120 × 40.
- Two status lines sit at the top: `storm sea · storm · Hs 6.0 m · heave -0.7 m · pitch -3° · roll +0° · strikes 2 · shot side (auto)`, then the time, frame rate and keys.
- `--at T` runs the scene from 0 to T seconds in 1/30 s steps and prints one plain-text frame (no escape codes, one letter per cell from ` .,:-~=+*vxo%#&W@`) with the two status lines on top, sized to the terminal (`COLUMNS` and `LINES` win), and exits 0. It never touches terminal modes.
- The live view needs at least 40 × 16; below that it shows "Make the terminal at least 40x16." instead of drawing. A resize rebuilds the size tables and keeps the scene running.
- On every exit (`Q`, `Esc`, Ctrl+C or an error) the terminal is restored: input mode, mouse reporting off, cursor shown, alternate screen left.
- Change the look only when the project owner asks, one part at a time.

## Verification

Byte-compile the script, run the self-checks and the twin check, and print snapshots before committing:

```sh
PYTHONPYCACHEPREFIX="$TMPDIR/pycache" python3 -m py_compile stormsea.py         # no __pycache__ in the repo
python3 -B stormsea.py --selftest                                              # exit 0, 8 PASS lines
python3 -B stormsea.py --selftest-control                                      # exit 1: FFT twiddle sign flipped
node checks/js-twin.mjs                                                        # exit 0: --dump 600 and --dump-ocean match the page to 1e-9
node checks/js-twin.mjs --control                                              # exit 1: the page's storm wind nudged by 1e-6
COLUMNS=120 LINES=40 python3 -B stormsea.py --at 12 --weather storm            # exit 0: 2 status lines, then 38 rows of 120 characters
COLUMNS=30 LINES=10 python3 -B stormsea.py --at 1                              # exit 0: "Make the terminal at least 40x16."
COLUMNS=120 LINES=40 python3 -B stormsea.py --bench 30                         # frame rate at full and half width
```

`checks/js-twin.mjs` cuts the SIM block out of `../../ThreeJS/ThreeJSWebGPUStormSea/index.html` (relative to this repository) and stops with exit 2 if it is missing. If the page's SIM block changes, port the change here and run the twin check again.

The live view, colours, keys and mouse only show in a real terminal, so ask the owner to run `python3 stormsea.py` and confirm. Do not use screenshots or recordings unless the project owner explicitly authorizes that exact action in the current request.

## Repository safety

- Use `SUDARSHANCHAUDHARI <sunny.sudarshan@gmail.com>` for Git operations.
- Stage files explicitly; do not use `git add .`.
- Never commit `.env*`, credentials, private keys, host-local state, or generated caches.
- Visibility is not decided yet. Treat everything committed here as if it will be world-readable.
- Do not add GitHub Actions workflows.
