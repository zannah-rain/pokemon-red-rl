# Pokémon Red: RAM and game behaviour

ROM: `roms/Pokemon - Red Version (USA, Europe) (SGB Enhanced).gb` (gitignored, owner-supplied).

## RAM addresses (verified against screenshots, 2026-12-10)

| Address | Meaning | Notes |
|---|---|---|
| `0xD35E` | Current map ID | 0 Pallet Town, 12 Route 1, 37 player's house 1F, 38 player's bedroom (2F), 39 rival's house, 40 Oak's lab |
| `0xD361` | Player Y (tiles) | |
| `0xD362` | Player X (tiles) | |
| `0xD163` | Party count | |

Verified by saving screenshots at known decisions with the readings in the filename, and checking them visually: in
Oak's lab next to the Poké Ball table (map 40, party 1); Pallet Town north edge (map 0); the bedroom PC item menu
(map 38); the house ground floor with Mom (map 37). Addresses are from the pokered disassembly.

## Intro behaviour (verified 2026-12-10, 3 seeds)

- On the title screen the map/position bytes read **(0, 0, 0)**, which looks like Pallet Town (0, 0) but isn't.
- At about decision 23 (30 frames/decision) the game sets the map to **38 (bedroom), position (3, 6)** while Oak's
  intro is still on screen. The position stays at (3, 6) until the player gains control.
- The first real movement happened at decisions 196–264 for a random agent.
- So counting from "first time map == 38" only counts the start tile early, which is harmless. This is what the
  benchmark's `ProgressTracker` does.

## The save file is loaded automatically

PyBoy 1.6.7 automatically loads `<rom path>.ram` (the in-game save, i.e. cartridge RAM) at startup and writes it
back on `stop(save=True)`. To start a **fresh game**, run a copy of the ROM in a folder with no `.ram` file, and stop
with `save=False`. This is how the benchmark does it. The owner's real save is
`roms/Pokemon - Red Version (USA, Europe) (SGB Enhanced).gb.ram`.

A random agent named the player "A" in one seed and "ASH" (the default) in another, so naming varies by seed.
