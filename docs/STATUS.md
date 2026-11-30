# STATUS (second freeze, designed after the first test run): FINAL

- Time: 2026-11-30T10:58
- Current step: all steps done (0-6)
- Finished: Gate 3 (SB-CF) PASSED and tested once; Gate 4 (RnP) FAILED, no test run; figures,
  timing; README, requirements.txt, reproduce script (val: zero difference; test path
  rehearsed on val images), release zip + checksums, demo.py, docs/DEMO.md;
  RESULTS_SUMMARY.md has the second-freeze section
- Running: nothing
- ETA: done
- Problems / not done: optional DeepGlobe study not possible (no context-free refiner);
  reproduce --splits test not executed; install steps not tried on a clean machine

## Needs the team
1. Upload release/gainnet_checkpoints.zip (this PC only) and replace the download-link
   placeholder in README.md.
2. Rehearse the demo once with the window on the presentation machine (docs/DEMO.md).
3. Shared PC: C:/Users/<user>/Downloads/kaggle.json was still there on 2026-11-30: delete
   it, expire the token, and sign the PC out of GitHub when finished.
4. Back up checkpoints/ if not done.
