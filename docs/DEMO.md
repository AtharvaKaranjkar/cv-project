# Demo: commands for presentation day

## Main demo (`scripts/demo.py`, SB-CF, any image size)

Run in PowerShell from the repository folder. No network, no training, no download.

    nvidia-smi
    .venv\Scripts\python scripts\demo.py data\inria\imagesustin1.tif --gt data\inria\gtustin1.tif
    .venv\Scripts\python scripts\demo.py data\inria\imagesienna1.tif --show
    .venv\Scripts\python scripts\demo.py <any.jpg or any.png> --show

If the GPU is busy add `--device cpu` (about 11 s for a 5000 px image). The default budget is
0.31 (the frozen operating point). Output: `demo_out\<name>_sbcf.png`. Say if asked: SB-CF is a
second freeze designed after the first test run; it beats dense models at equal GFLOPs but is not
faster in wall-clock time than the dense 2x model.

---

# Earlier demo (`demo.py`, kept for reference; includes the rejected RnP method)

The timings below are for `--budget 0.2`.

Run everything in PowerShell from the repository folder (`C:\work\gainnet` on the lab PC).
The demo needs no network, no training and no download.

## Before the talk (5 minutes)

1. Check the GPU is free enough (about 3 GiB is needed): `nvidia-smi`
2. Check the files exist:

       Get-Item checkpoints\inria_dense2x_coarse\best.pt, checkpoints\inria_gate0_refiner_nocontext\best.pt
       Get-Item results\final_configs\inria_sbcf_allocator.npz

3. Dry run without a window (about 20 s):

       .venv\Scripts\python demo.py --image data\inria\images\austin1.tif --gt data\inria\gt\austin1.tif --no-show

## Live commands

One unseen-city image, SB-CF, 20 % of tiles:

    .venv\Scripts\python demo.py --image data\inria\images\vienna1.tif --budget 0.2 --method sbcf

With building IoU against the ground truth:

    .venv\Scripts\python demo.py --image data\inria\images\vienna1.tif --gt data\inria\gt\vienna1.tif --budget 0.2

Several images, one key press each (q quits). The budget controller runs as a stream, so
the number of refined tiles differs from image to image:

    New-Item -ItemType Directory -Force demo_images
    Copy-Item data\inria\images\vienna1.tif, data\inria\images\tyrol-w1.tif demo_images
    .venv\Scripts\python demo.py --folder demo_images --gt data\inria\gt --budget 0.2

CPU only (if the GPU is busy):

    .venv\Scripts\python demo.py --image data\inria\images\vienna1.tif --device cpu

RnP (adapts the decoder on the image; **it failed Gate 4**). Use a validation image:
RnP was never evaluated on test images.

    .venv\Scripts\python demo.py --image data\inria\images\austin1.tif --gt data\inria\gt\austin1.tif --method rnp

## Expected timings (rehearsed 2026-11-30, GPU idle)

- Start-up: a few seconds to import PyTorch, then "models loaded once in about 1.2 s".
- Per image on the GPU: about 0.4 to 0.55 s (SB-CF), about 0.85 s (RnP).
- Per image on the CPU: about 9 s (SB-CF, 41 tiles).
- At `--budget 0.2` one image may get 13 tiles and another 50: the budget is an average
  over a stream, and the controller spends more on hard images.

## What to say about what is on screen

- Window: input, 2x dense prediction, final map with the refined tiles outlined in red,
  final map.
- Printed: GFLOPs, time per stage, number of tiles refined, and with `--gt` the building
  IoU of the 2x map and of the final map.
- SB-CF is a **second freeze, designed after the first test run**.
- SB-CF beats the dense models at the same GFLOPs. It is **not** faster than the dense 2x
  model in wall-clock time, and the older 1024-thumbnail context-free pipeline with a
  fixed threshold scores higher than SB-CF at the same cost. Say so if asked.
- RnP changes almost nothing: it matches the refiner on the refined tiles but does not
  carry over to the other pixels.

## If something goes wrong

| Symptom | Do |
|---|---|
| `checkpoint ... not found` | Copy `weights\*` into `checkpoints\` (`demo.py` looks there) |
| CUDA out of memory | Someone else is using the GPU: add `--device cpu` |
| No window appears (remote session) | Add `--save demo_out --no-show` and open the PNG |
| Image refused | The demo needs a square image with sides a multiple of 500 px (Inria: 5000) |

Backup: saved windows from the rehearsal are in `results\figures\demo\`.
