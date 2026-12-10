# How the current training loop behaves

Measured or derived from the code as of commit `4014069` (2026-12-10). Bugs are tracked as GitHub issues #1–#18; this
page records the **behavioural consequences** that matter when interpreting results.

- **Training is very sparse:** one gradient step per 1,024 decisions (`BATCH_STEP`), and only once the replay memory
  holds ≥1,024 transitions. The first step is therefore at decision 2,048: about 18 steps per 20,000 decisions. The
  owner's long-running checkpoint had 245 steps (~250k decisions). Issue #4.
- **Future rewards are off for the first 50 training steps** (`gamma_activation_epoch`), so short runs only learn
  immediate reward.
- **Temperature is constant at 1.0** on `main`, because `EPS_START == EPS_END`. The approved plan for #3 changes the
  end temperature to 0.1, with the existing 1,000,000-step decay. Even then, over 20,000 decisions it only falls to
  ~0.98.
- **Consequence:** until #4 is fixed, short benchmarks mostly reflect the network's random initialisation and
  sampling noise, so correctness fixes are unlikely to show a measurable learning improvement in 20,000 decisions.
- **Resuming with `python pokered.py`:** loading `memory.pkl` (~700 MB) and the checkpoints took **~110 s** before
  "Reloaded past state!" and the first decision (measured 2026-12-10, machine otherwise idle). After that it plays at
  ~2 decisions/s. Under heavy load it made no decisions within 150 s, so allow a few minutes.
