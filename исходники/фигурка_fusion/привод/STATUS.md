# Drive integration status (v7 = v6 magnetic figure + accepted drive mech v5)

Run everything from /home/claude/mech with `source /home/claude/drive/env.sh` (v5sim loads relative files).

Pipeline:
1. route7b.py  -> route7.pkl: drive plates (torsoB, armLB, fistLB/RB, bar, car, rod) + extensions of nakl/braids/lens routed inside
   the region always hidden by the v6 figure; foreign pin sweeps are cut out where the plate stays whole ('cleared').
2. layout7.py  -> layout7_data.pkl: plates (23 incl. gear/crank2/crank3/cam on the main shaft, panel strip), joints (world paths),
   crossings (hits), touching pairs, visibility clauses.
3. classify7.py -> classify7.pkl: crossings that a relief cut can fix (CUT) vs hard.
4. solve7c.py N -> levels7.pkl: CP-SAT order with soft violations listed.

Facts:
- Approved motion == v5sim(v5q_motion_ok2) output exactly (0.000 mm). Bodies: torso, head, armL, armR, fistL, fistR, braidL, braidR (v5 frames), gear, bar, car, rod.
- Fist levers: user chose the narrow lever (2 mm web, replaceable, PETG, D-pin d2 elbow, groove open at one end).
- Magnet polarity key done in v6 (right parts of look-alike pairs flipped). v6 Fusion doc saved.

Remaining violations (last solve, 16 levels):
- shaft crank2 x rod  -> plan: smaller rod ring boss + arc relief slot for the shaft
- aRQ x braidR        -> plan: bar front plate (barF) between braidR and nakl carrying the aRQ groove, posts to bar
- post torso 1 x braidR, x panel -> plan: new torso post positions (search free region)
- fistRB visible where only head covers -> plan: trim fistRB to cover of fistR+collar or reroute
Then: final shapes, Y positions, checks, Fusion build (gear 40z m1 + N20 pinion, cam profile, pins), animate, interference.

## Update: layering solved with 0 violations (15 levels)
Changes that got there: bar front plate barF (right-arm groove), new torso posts (posts7.json), right fist lever pin fRG (posts7.json)
between dress and head with 4 mm web, left lever 2 mm web, braid rod on an eccentric (RE3) coplanar with its disc, shaft split into
gear / crank2 / crank3(eccentric) / cam, panel = visible strip + leg pads. Levels in levels7.pkl.
Next: visible-area check with these levels, trim, apply relief cuts (classify7 CUT), export geometry + Fusion.

## v7 built (Fusion doc "Evernight kachalka v7 - privod", project Evernight v01, saved at frame 16)
- geom7.py -> out7/fig7.json (+ geom7.pkl). Then levers7.py (opens lever grooves) -> levers7.pkl, rerun geom7.py.
- Fixes during build: carrier pieces joined by nearest-point webs; lens post moved to (31.366, -10.037) lens frame (was on a magnet);
  carriage cleared of the cam sweep below the follower face (YF); torsoB post holes d2.9; rear wall from y -62 (floor);
  involute gears 40z + 10z (shift 0.4), centre distance 25.4, pinion phase 0; main shaft belongs to the gear comp.
- Checks: Fusion interference 54 frames: only planned pin fits + motor shaft in motor box; cam/car touch (0).
  2D: pincheck7 (only constant planned fits), platecheck7 (no overlaps), check7 (rod up to 15 mm2 at right waist, car 2 mm2).
- Device folder: fusion_фигурка_v7_привод (README, scripts, json, decals, images, исходники).
