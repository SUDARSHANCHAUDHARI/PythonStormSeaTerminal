# PythonStormSeaTerminal

**Web version:** https://stormsea-three.sudarshantechlabs.com

**Project page:** https://stormsea-py.sudarshantechlabs.com

![License: MIT](https://img.shields.io/badge/license-MIT-green) ![Python 3](https://img.shields.io/badge/python-3-blue) ![Terminal](https://img.shields.io/badge/platform-terminal-lightgrey)

> A three-masted sailing ship pitching through a storm on a real FFT ocean, painted in 24-bit colour half blocks in your terminal, with rain, bow spray and lightning that lights up the sea.

PythonStormSeaTerminal is the terminal version of the WebGPU storm sea. A Dutch-style sailing ship heads into the swell, heaving, pitching and rolling on the long waves while whitecaps break around it; the camera cuts between five shots, and in a storm lightning strikes in front of it. It is a single Python file with no dependencies, for anyone who wants a moving sea picture in a terminal window.

## Screenshots

Frames drawn by `stormsea.py` for a 200 × 56 terminal, shown cell for cell.

![PythonStormSeaTerminal screenshot 1: storm, chase camera](screenshots/screenshot-1.jpg)
![PythonStormSeaTerminal screenshot 2: storm with lightning](screenshots/screenshot-2.jpg)
![PythonStormSeaTerminal screenshot 3: rough sea, side camera](screenshots/screenshot-3.jpg)
![PythonStormSeaTerminal screenshot 4: calm sea, orbit camera](screenshots/screenshot-4.jpg)

## Overview

`stormsea.py` runs the same scene logic as the three.js page, ported line for line from its twin, [ThreeJSWebGPUStormSea](https://github.com/SUDARSHANCHAUDHARI/ThreeJSWebGPUStormSea): the wave spectrum, the two FFT cascades, the ship's buoyancy and springs, the camera shots and the lightning give the same numbers from the same seed, to about 1e-13. Each terminal cell is an upper half block `▀` with its own top and bottom colour, so every cell holds two square pixels and the frame reads as a small picture rather than letters. Every frame the ocean is solved again on two 64 × 64 grids, a ray from the camera meets the sea for every pixel, and the ship is drawn on top as flat-shaded polygons.

## Features

- A real ocean: Phillips-spectrum waves on a 512 m swell tile and a 40 m chop tile, solved with a 2D inverse FFT every frame, with Fresnel reflections of the sky, sun glint, whitecaps where the surface folds, and fog toward the horizon.
- Three weathers that blend over four seconds: calm (0.9 m seas), rough (2.4 m seas, rain) and storm (6 m seas, heavy rain, lightning).
- A three-masted ship with its hull, sails, yards and rigging, sized from the page's ship model, riding the long waves with spring-damped heave, pitch and roll, and throwing spray off the bow when it slams into a sea.
- Five camera shots (chase, side, bow, orbit, high), drifting slowly; the auto camera blends from one to the next every 11 seconds.
- Lightning: in a storm, branching bolts strike every 2.5 to 7.5 s in front of the camera and flash the whole scene. `L` calls one ahead and a click calls one onto the sea under the pointer.
- Two status lines at the top: weather, wave height, the ship's heave, pitch and roll, strikes, camera shot, time and frame rate.
- Follows the terminal size and rebuilds its tables on resize, down to a 40 × 16 minimum. Below 12 fps it draws the sea at half width, like the page's automatic render scale.
- A snapshot mode (`--at`) that prints one plain-text frame and exits, with the size settable through `COLUMNS` and `LINES`.

## Usage

```sh
git clone https://github.com/SUDARSHANCHAUDHARI/PythonStormSeaTerminal.git
cd PythonStormSeaTerminal
python3 stormsea.py
```

The picture fills the terminal and follows it when you resize the window. Quit with `Q`, `Esc` or `Ctrl-C`; the terminal is restored on the way out. Tip: shrink the terminal font (`Cmd -`) for more detail.

## Keys

- Mouse click on the sea: lightning strikes there
- `W` next weather (calm, rough, storm)
- `C` next camera (auto, chase, side, bow, orbit, high)
- `L` lightning straight ahead
- `Space` pause and resume
- `R` restart
- `Q` or `Esc` quit

## Options

- `--weather {calm,rough,storm}`: start weather (default `storm`)
- `--shot {auto,chase,side,bow,orbit,high}`: start camera (default `auto`)
- `--at T` prints one plain-text frame (no colour codes) at `T` seconds and exits. Each cell becomes a letter from ` .,:-~=+*vxo%#&W@` by brightness. Handy for a quick look or a test:

  ```sh
  python3 stormsea.py --weather storm --at 12
  ```

- The frame size follows the terminal. Set `COLUMNS` and `LINES` to pick a size, for example `COLUMNS=120 LINES=40 python3 stormsea.py --at 12`. The smallest size is 40 × 16.
- `--selftest` runs the self-checks, `--dump STEPS` and `--dump-ocean` print the numbers the twin check compares (see Checks).

## Requirements

- Python 3, standard library only. Nothing to install.
- A terminal with truecolor (24-bit) support, such as iTerm2, Kitty, WezTerm, Ghostty or Windows Terminal.
- The keys and mouse need a POSIX terminal (macOS or Linux). Elsewhere the scene runs without them.

## How It Works

- **Scene logic.** The section between `SIM` and `END SIM` is the page's SIM block in Python: mulberry32, Box-Muller noise, the Phillips spectrum per cascade, the radix-2 Stockham inverse FFT, the ship's buoyancy from the long waves summed directly, the camera shots and the lightning paths. `checks/js-twin.mjs` runs the page's own code next to it and compares them.
- **Ocean per frame.** The renderer uses a faster form of the same ocean: each wave mode is `P cos(wt) + Q sin(wt)`, three packed complex transforms per cascade (height and slope, slope and Jacobian, Jacobian), and every FFT stage as one gather over a precomputed index list. `--selftest` checks it against the ported `ocean_fields` to 1e-9. Foam builds up where the Jacobian folds below 0.5 and fades with a 1.6 s time constant, as on the page.
- **Sea and sky.** The camera has no roll, so each pixel row is all sky or all sea, and a sea row meets the water at one distance. Each sea pixel samples both cascades bilinearly (one parallax step near the camera), shades with Schlick Fresnel, a sky reflection, a sun glint and subsurface green, then fog. Detail a pixel cannot hold fades out with distance, standing in for mipmaps. The sky is an overcast gradient taken from the page's sky photo with value-noise clouds and a sun glow, greyed and darkened by the weather the way the page does it.
- **Ship, spray, rain and lightning.** The ship is 246 triangles and 16 lines in the model's metres, posed with the sim's yaw, pitch and roll, depth-tested, and hidden where the sea is higher than the hull. Spray, rain streaks and bolt paths are projected through the same camera. Light goes through three.js's ACES filmic curve and a vignette, then into the half blocks.
- **Speed.** About 15 to 19 fps at 120 × 40 on an M4 Pro at full width (ocean about 23 ms, picture about 25 ms per frame), and about 21 fps at half width.

## Checks

```sh
python3 stormsea.py --selftest            # exit 0: FFT vs direct DFT, one cosine, Hs per weather, bolt ends, rng, fast ocean
python3 stormsea.py --selftest-control    # exit 1: the same checks with the FFT twiddle sign flipped
node checks/js-twin.mjs                   # exit 0: 600 sim steps and the ocean probes match the page to 1e-9
node checks/js-twin.mjs --control         # exit 1: the page's storm wind nudged by 1e-6
```

`checks/js-twin.mjs` needs the twin checked out at `../../ThreeJS/ThreeJSWebGPUStormSea` and Node 18 or newer.

## Tech Stack

- **Language**: Python 3, standard library only — no `pip install`, no `requirements.txt`
- **Rendering**: 24-bit ANSI escape codes, one upper half block `▀` per cell with separate top and bottom colours
- **Input**: `termios` and `tty` for cbreak-mode keys and SGR mouse reports, both optional — without them (Windows) the scene runs without keys
- **Maths**: mulberry32, Box-Muller, the Phillips spectrum, a Stockham radix-2 FFT, ray casting and ACES tone mapping, ported or matched to the three.js twin
- **Build**: none

## License

MIT © 2026 Sudarshan Kishor Chaudhari (SudarshanTechLabs) — see [LICENSE](LICENSE).

---

## About

I'm Sudarshan Kishor Chaudhari, a Senior Quality Engineer, Test Automation specialist, and AI systems builder based in Bangkok, Thailand.

I have 13+ years of experience in software quality engineering, working across SaaS, fintech, gaming, web, mobile, cloud, and digital signage platforms. My background combines hands-on test automation with QA leadership, test strategy, CI/CD, release quality, production investigation, and cross-platform validation.

Alongside my professional QA career, I run [SudarshanTechLabs](https://sudarshantechlabs.com/), my independent engineering and product lab where I design, build, test, and ship software across Android, web, AI, cybersecurity, developer tooling, and cross-platform applications.

### What I work on

- ⚙️ **Quality Engineering & Test Automation** — Playwright, Selenium, Cypress, Appium, API testing, automation frameworks, end-to-end testing, CI/CD, release gates, GitHub Actions, risk-based testing, and production validation
- 🤖 **AI Systems & Automation** — AI agents, multi-agent orchestration, MCP servers, AI-assisted QA, prompt tooling, developer workflows, automation systems, and Claude Code plugins
- 📱 **Mobile & Cross-Platform Applications** — Android applications built with Kotlin and Jetpack Compose, Google Play releases, automated build and publishing pipelines, and cross-platform development spanning iOS, web, Windows, and macOS
- 🌐 **Web Applications & Platforms** — Full-stack applications using Next.js, TypeScript, Firebase, Cloudflare, REST APIs, and modern web infrastructure
- 🛠️ **Developer Tooling & CLI Engineering** — Rust, Python, TypeScript, CLI utilities, multi-repository tooling, build automation, release tooling, and engineering productivity systems
- 🛡️ **Cybersecurity & Observability** — Threat detection, log analysis, security auditing, vulnerability assessment, monitoring, and security-focused developer tools
- 📺 **Digital Signage & Device Platforms** — Content validation, playback testing, device compatibility, production investigation, monitoring, and QA across diverse hardware and operating-system environments

My work sits at the intersection of quality engineering, automation, AI, and software development. I approach products with a QA mindset from the beginning: understanding failure modes, designing for testability, automating repetitive work, and building release confidence into the engineering process.

Through SudarshanTechLabs, I also build products and tools from idea to production, covering architecture, development, testing, CI/CD, release automation, monitoring, and ongoing maintenance.

🌐 [sudarshantechlabs.com](https://sudarshantechlabs.com/) · 💼 [LinkedIn](https://linkedin.com/in/sudarshan-chaudhari) · 🐙 [GitHub](https://github.com/SUDARSHANCHAUDHARI) · ✉️ [sunny.sudarshan@gmail.com](mailto:sunny.sudarshan@gmail.com)
