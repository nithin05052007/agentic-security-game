# PerceptGuard Wildlife Studio

Launch **START_YOLO_DEMO.bat** and open **http://127.0.0.1:8765**. The existing GPU
environment, local checkpoints and thermal frames enable the complete workspace.
There is no new training or download.

## Forest sandbox

Choose a brush and click/paint the reserve. Place animals, simulated poachers,
drones, ground rangers, CCTV and obstacles. Water is blocked for BFS routes.
Erase removes a cell's object; Inspect explains it. Repaint an animal using the
value slider to change its value. Place up to four mobile patrol units, thirty
animal targets and sixteen CCTV cameras. These are synthetic classroom objects.

**Compute patrol plan** compares three allocations on the same static game:

- **Stackelberg (SSE):** the existing exact multi-LP solver. One rational attacker
  best-responds to committed coverage; ties favour the defender.
- **Greedy:** fully covers the highest value-times-threat targets first.
- **Uniform:** spreads the resource budget equally across target cells.

Utilities are expectations in this configured synthetic static game, not measured
protection outcomes. Rings show probabilities; Resample chooses another actual
patrol realization. BFS connects sampled destinations to the unit starts.
Travel paths do not inherit the static game's optimality or coverage guarantees.

**Run interception / Step / Reset** starts a closed-loop synthetic response:

1. CCTV, drone and ranger radius sensors report sightings with the source name.
2. Drones track the last-known cell and report updates; they cannot arrest.
3. Ground rangers are assigned to distinct alerts using exhaustive matching: serve
   as many reachable alerts as possible, then minimize total BFS response cost.
4. Rangers replace their patrol route with a BFS response route. Only a ground
   ranger in the same cell or crossing the actor's edge can catch that actor.
5. Undetected actors do not enter the dispatcher. A sighting retains a last-known
   cell; searching an empty last-known cell clears the report and resumes search.
6. The poacher ranks surviving reachable animal targets by attacker utility using
   the committed coverage, animal value and capture penalty, with defender-favouring
   utility ties. BFS supplies movement toward that target.

Use **Preset** to load the updated interception example. Existing saved maps are
preserved. The command panel shows each unit's current mission; map routes update
as sightings change. The event log reports detection, dispatch, arrest and wildlife
loss. The simulation continues after wildlife loss to allow interception, ending
when all actors are caught or after 150 ticks. A scene with no ground ranger can
observe but cannot catch anyone; the planner explicitly warns about this.

### Drones and CCTV

Drones have a synthetic radius of two Manhattan grid steps; rangers have one.
CCTV uses the adjustable range. Sensors ignore occlusion and are perfect in this
classroom scene. They do not run YOLO on rendered sprites. Vision Studio remains
an independent actual-model demonstration. Sensor reports drive response routes
in both knowledge modes. Editor truth affects only static game inputs.

**Threat knowledge** defaults to sensor reports. Game inputs use current sightings
or last-known cells, never a permanently detected actor's hidden current position.
The exact SSE game's resource budget counts **ground rangers only**; drones are
surveillance support. The game is a single-rational-attacker static allocation;
its coverage realization seeds the patrol, and the moving response is a heuristic
extension without an equilibrium guarantee. Utilities are not capture rates.

**Poacher movement** selects one move every 1–5 ticks (default 3); rangers and
drones move one passable edge each tick. This deliberate toy assumption makes
response latency visible, and can be changed to make pursuit harder. Success is
not guaranteed. Water and tree cells block all grid routes, including the drone's
illustrative route; physical flight and batteries are not modelled.

Recompute after edits. Save/Load imports/exports scenes; browser local storage
remembers edits. Preset restores the demo; Clear map gives a blank reserve.

## Vision studio

### Laptop webcam

Select **Laptop webcam**, keep **Everyday camera · YOLO26n COCO**, and press
**Start camera**. The default local OpenCV mode uses the camera only after that
action. Browser camera is an alternative with a browser permission prompt.
Stop, source/tab change, hiding the page or closing it releases capture.
Close other camera apps if the device is busy.

The actual laptop camera was opened, processed on CUDA, and released during local
verification. Camera images were not saved. Frames go only to localhost and stay
in memory. A detected **person is not automatically a poacher**. Use Stop when done.

### Thermal replay

Uses the trained wildlife checkpoint and sampled local BIRDSAI frames. Actual
boxes/raw scores and an illustrative image-grid BFS route overlay are displayed.
This is recorded-frame replay, not a live camera or original video frame rate.
The thermal model can misclassify objects and is unsuitable for ordinary webcam
images. No detection accuracy claim is made from this qualitative replay.

### Local video and image

Choose a local file, then press Play/Run. The browser decodes and scales preview
frames, then sends them to the local YOLO backend. Nothing is externally uploaded.
Use a browser-supported MP4/H.264 or WebM video. Next frame seeks forward before
processing. Both the local COCO and thermal checkpoints are selectable for files;
choose one appropriate to the input. The detection inspector displays actual raw
scores, bounding-box coordinates and measured request inference time.

## Algorithm lab and dependencies

The original editable heap/BFS grid remains in **Algorithm lab**. Manual heap/BFS
and greedy/uniform forest planning need only Python's standard library. Exact SSE
requires NumPy/SciPy (`requirements/semester-demo.txt`). Real vision needs the
existing detector environment and local weights/data; these large assets are not
in the small submission ZIP. Research training and publication work remain deferred.

## Advanced command tools

- **Coordinated team** loads a two-ranger/two-drone example with three actors.
- **Predict ahead** bounds the observed-heading projection. Zero disables it;
  predicted lead routes are identified in the live command panel.
- **Track memory** limits how long an unseen last-known report remains actionable.
- **Show editor truth** switches between operator sightings and synthetic ground
  truth during a run. A question mark marks a retained last-known location.
- The dark mission scoreboard shows actual episode counts, total travelled edges
  and mean first-detection-to-arrest ticks. An empty latency means no eligible
  arrest has happened yet.
- **Mission report** downloads a JSON replay with initial scene, logged plan,
  per-step states/events and episode outcomes. Reset begins a new timeline.

These features do not imply a dynamic equilibrium or validated capture improvement.
See [advanced walkthrough](walkthroughs/advanced-response.md) for test evidence.
