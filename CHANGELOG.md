# Changelog

## 0.3.0 (prepared, not released)

### Changed

- Durchblick 0.6 (`xblick>=0.6,<0.7`): every topic is in the format of ROS 2 Lyrical on `rmw_zenoh`, and a node of
  0.6 exchanges no data with programs of 0.5. The status goes to ROS's `/diagnostics` with the camera as its
  `hardware_id` (was `<camera>/diagnostics`). Options and stream names stay.
- The camera's pose comes from ROS's global `/tf_static` and `/tf` (were `<camera>/tf_static`, `<camera>/tf`).

## 0.2.8 (2026-11-19)

An installation that a beginner can follow from the README alone.

### Changed

- `tools/setup.sh --help` describes the script and its options and ends. Before, it ran the setup.
- `tools/setup.sh` says when it finds no NVIDIA GPU with driver 580 or newer, which the node needs to start, and
  goes on (`--download-only` needs no GPU).
- `tools/setup.sh` refuses an unknown option. Before, it ignored every option.
- `tools/setup.sh` checks its prerequisites first. Without git or uv it stops and prints the command that installs
  them. On a PC other than Linux on x86-64, for which the core has no wheels, it stops at once.
- Before its downloads, `tools/setup.sh` lists what it downloads, with the sizes and the licences.
- The README's installation is a numbered path from the prerequisites to a first result without a camera.

## 0.2.7 (2026-11-18)

The Durchblick core 0.5.14.

### Changed

- The node needs `xblick>=0.5.14,<0.6`; uv.lock fixes xblick 0.5.14 (was 0.5.11). No other package changed.
- A parameter set whose deadline has passed when the node comes to act on it is refused, and the caller raises
  `Expired`. A set meant for another node on the same key is refused (core 0.5.13).
- The rings the node publishes record their creator, so `xblick clean --remove` removes them after the node was
  killed (core 0.5.12).

### Fixed

- Closing no longer raises "Already mutably borrowed" in the thread of the program's declaration (core 0.5.13).

Compatible with earlier clients: nothing on the wire changed.

## 0.2.6 (2026-11-15)

A fixed camera's pose.

### Changed

- The node looks the camera's pose up with the core's `poses.TransformBuffer`, on `<camera>/tf_static` and
  `<camera>/tf`, for the frame id of the colour image. A fixed camera with `xblick cam --pose` (its pose on
  `tf_static`, valid at every stamp) now works as a moving one does. A frame without a pose is skipped and counted, as
  before. The status `boxer` names the reason of the last missing pose.
- The pose on `tf` must be that of the image's frame, or of a frame that `tf_static` links to it. Before, the node took
  any pose in `world` on `tf`, whatever its child frame.
- `--max-offset-ms` takes its default, 20 ms, from the core (`history.PAIR_MAX_OFFSET_NS`).
- The node needs `xblick>=0.5.11,<0.6`.

Compatible with earlier clients: nothing on the wire changed.

## 0.2.5 (2026-11-15)

A fixed pairing offset and a fixed GPU.

### Changed

- Changed default: `--max-offset-ms` is a fixed 20 ms, no longer half the depth stream's measured frame period. It pairs
  the colour and depth of one capture of the Azure Kinect (up to 17 ms apart) and of the rc_visard (equal stamps). A
  colour frame without a depth frame that close is skipped and counted, as before.
- `--device cuda` is GPU 0, `cuda:N` GPU N. Another value, or a GPU that cannot be used, ends the node with one line.
- The start line says where the model computes (`model on cuda:0`).
- README: how to cite Boxer.

Compatible with earlier clients: nothing on the wire changed.

## 0.2.4 (2026-11-14)

- The weights moved out of the checkout into the node's cache directory, `~/.cache/xblick/boxer/`. `XBLICK_HOME` and
  `XDG_CACHE_HOME` move it, and `--weights-dir DIR` names another directory. Weights at the former place, the
  checkout's `third_party/boxer/ckpts/`, are not used. The node prints the command that moves them. In the checkout it is
  `mkdir -p ~/.cache/xblick && mv third_party/boxer/ckpts ~/.cache/xblick/boxer`.
- `--weights-dir DIR` is a new start option and a read-only parameter.
- The message about a missing file names the full download command.
- The node needs `xblick>=0.5.5,<0.6`.
- Boxer's own code reads OWLv2 and DINOv3 from module globals that name its `ckpts/`. The node sets them to its
  cache directory after importing Boxer (`boxer.use_checkpoints`), without a change of Boxer's files. OWLv2's
  text-embedding caches now go there too. A test on a GPU confirmed that Boxer reads all three checkpoints from the
  cache directory and never creates `ckpts/`.
- `Boxer` takes the weights' directory (`weights=`, default `weights.STORE.root`).

## 0.2.3 (2026-11-14)

- The download of the weights is the core's `xblick.weights` (xblick 0.5.3). The node's own copy of that code is
  gone. `weights.py` keeps the node's files, its terms notice and its `STORE`. The options, the messages, and the
  files and their places stay as they were.
- The node needs `xblick>=0.5.3,<0.6`.
- `tests/test_weights.py` keeps the node's own checks. The core's tests cover the download itself.

## 0.2.2 (2026-11-14)

- The node downloads missing checkpoints at its start, before the models load. It prints Boxer's terms, the files
  and their size first. With all checkpoints there it uses no network and writes no file.
- `--download-only` downloads and checks the checkpoints, then exits 0. It needs no camera, Zenoh router or GPU, and
  `--camera` and `--labels` may be left out. `tools/setup.sh` calls it after the submodule and `uv sync`, and no
  longer needs curl.
- `--no-download` ends a start at once when a checkpoint is missing and names it. It is a read-only parameter.
- `weights.py` is the one list of the checkpoints (names, SHA-256 and the terms moved from `tools/setup.sh`, the
  terms unchanged). `tools/setup.sh` now prints them only when a checkpoint is downloaded, after it has fetched
  Boxer's source.
- Without Boxer's source (the submodule) the node downloads nothing and names `tools/setup.sh`.
- A download goes to `<name>.part` under the lock `ckpts/.download.lock` and gets its final name after the SHA-256
  check.
- The download takes the checkpoints from a fixed commit of `facebook/boxer` (bfba912, where `main` was on
  2026-11-14), no longer from `main`. Hugging Face states the same SHA-256 values for the files there. A download is
  also checked against the exact size.

## 0.2.1 (2026-11-14)

`tools/setup.sh` prints Boxer's terms (CC BY-NC 4.0) before it downloads Boxer's code and checkpoints.

## 0.2.0 (2026-11-13)

Every name in code, on the wire and on disk is `xblick` now. Only the prose name of the project stays Durchblick.
The node needs the core `xblick` 0.5 and does not work with programs of Durchblick 0.4 (`blick`) or older: run every
program of a setup at 0.5.

| What | 0.1.0 | 0.2.0 |
| --- | --- | --- |
| Repository | github.com/xblick/durchblick-boxer | github.com/xblick/xblick-boxer |
| Distribution | `durchblick-boxer` | `xblick-boxer` |
| Python package | `durchblick_boxer` | `xblick_boxer` |
| Commands | `durchblick-boxer` | `xblick-boxer` |
| Program name in log lines, the logger and reports | `durchblick-boxer` | `xblick-boxer` |
| Core dependency | `blick>=0.4,<0.5`, git main of github.com/xblick/durchblick | `xblick>=0.5.0,<0.6`, github.com/xblick/xblick at 45908e6 |
| Core imports and command | `import blick`, `blick rerun`, `blick play`, `blick param` | `import xblick`, `xblick rerun`, `xblick play`, `xblick param` |
| Links to the core's docs | github.com/xblick/durchblick/blob/main/docs/... | github.com/xblick/xblick/blob/main/docs/... |
| Other nodes named in the docs | `durchblick-fast-foundationstereo`, `durchblick-mapping`, `durchblick-nvblox` | `xblick-fast-foundationstereo`, `xblick-mapping`, `xblick-nvblox` |

## 0.1.0

The node as `durchblick-boxer` (Python package `durchblick_boxer`) on the core `blick` 0.4.
