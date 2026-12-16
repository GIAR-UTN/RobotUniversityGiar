# Neuro lab: seeing what the policy's brain does

> 2026-12-15: the page described below was simplified. Its current layout is in
> [training_tab.md](training_tab.md); modules and limb shaking are off the page until redesigned.

José, 2026-12-12. The goal is to understand the modules inside a policy's network:
1. Shake one limb and see which neurons answer.
2. Group the neurons that answer together and name them.
3. Later, train each module separately and mix modules so that one never makes the
   other forget.

This document fixes the rules of the panel and the plan by steps. Steps 1 and 2 are
built now. Steps 3 to 5 are only a plan.

## The page

Layout (José, 2026-12-12, second pass): **the robot is always visible on the left**; on the
right, a side panel of about half the screen with **two tabs, Operation and Training**.
Operation is the old sidebar (the controls). Training is the lab. A splitter sets the
width; it is applied on release, because resizing a live WebGL view on every mouse move
stalls it. The policy info dock (config, rename) is one button away.

The Training tab always shows **the policy that drives the robot**. Picking another policy
switches the robot to it, and **every chart keeps its place and height**, so two policies
can be compared: a dashed line in the real-time charts marks the switch.

Top to bottom:

| Part | What it shows |
|---|---|
| Training picker | Every curriculum stage is an experiment of kind `training` (`experiments/<id>/experiment.json`: explanation, rules, status, the stages whose policies it owns); limb shaking is one of kind `investigation`. The explanation (rules, reward terms) floats over the page and never moves a chart. |
| Policy stepper | The policies of that training, newest first (◀ older, newer ▶); live cuts of a run being made (`<run>_it<N>`) are marked ⏺. "Being trained" lists the runs in progress; a click watches their newest cut. |
| Experiment box (fixed height) | For a training: summary, rules, status. For an investigation: run/stop, the body diagram, the current trial and the schedule. |
| Command map | The zones, sticks and points the trainings are built on (moved here from Operation). Operation keeps the joystick and a big "Who controls the robot" switch: this page, or an agent over MCP (then the page's keys stay silent). |
| WATCH | One big button next to the training picker: it plays the selected training's scene (`watch.start`/`watch.stop` in its experiment.json, e.g. random points up to 1 m for point_volume) or the selected experiment's protocol. |
| Real time | Per instance by default: time starts at 0 with each order, experiment trial or episode (a *pulse*, what one training env lives through) and the charts clear when the next begins; "rolling" shows the last seconds instead. Everything real-time is one contiguous strip on one time axis: this order's expected settle time (orange) and the moment both hands reached (green) are drawn across every chart. Each chart has a ✛ at its bottom right: drag down for vertical detail (that chart), sideways to zoom in time (all charts, the left edge stays at 0); dragging across a chart shows that portion; a double-click resets. Stimulus, rewards per term and every layer on one time axis, one cursor bar. |
| Neural network, real time | Neurons lit by activation, strongest messages. Order: as stored, by activity of the last window, or by modules (limb shaking). The output layer keeps its order, so each joint's two muscles sit side by side. Click an output neuron: its joint is picked, both muscles light up, a can on the joint in the 3D view, cut like an extruded pie chart with a white ribbon on the cuts, shows the agonist's share as a green wedge and the antagonist's as a red one (one-motor joints: the position in the range). |
| Modules (fixed height) | The limb-shaking result for the driving policy: labels per layer, selectivity heatmaps, clustered by activity in time. |
| Training | The run that made the policy: curves, reward terms, weight fingerprint, histograms. |
| Reward terms | Every term of the running task, its weight, its live value and what it pays for, read from the reward function's docstring. |

**No stimuli by hand.** José, same day: "no quiero que se pueda seleccionar clicks al
azar, como si fuera una opción separada; lo que estamos visualizando es un experimento, y
ese experimento tiene una orquestación". Every force comes from the experiment's
protocol. The page shows the protocol and each trial as it happens; it has no force pads,
no shake button and no protocol fields. The server has no RPC that sets a force either.

### Rules of the panel (premises)

1. **Charts never move.** Every section has a fixed place and a fixed height. Data
   arriving, a legend growing or a policy switch never shifts a chart. A section with
   nothing to show keeps its frame and says why.
2. **Clear scales.** Every axis has a unit and ticks. A colour scale always has its
   legend with the numbers at both ends. Time is in **seconds of simulation** (steps ×
   0.02 s), not wall time, so a duration means the same thing whatever the speed of
   the Mac.
3. **Same start.** All time charts share the same left margin and the same time
   window, so one instant sits at the same x in every chart.
4. **Zoom and reset.** Drag across a chart to zoom into that time span; all time
   charts follow. A "Reset" button goes back to the live window. Freezing the strip
   ("Pause charts") keeps recording underneath, so nothing is lost while studying.
5. **One cursor bar.** One vertical bar, moved with the mouse, crosses every time chart.
   Its readout shows:
   - its time;
   - the time since the episode started;
   - the time since the last stimulus started.

   With that, the length of a phenomenon reads directly. The network section shows the
   instant under the bar. A second bar for "from-to" measurements comes later if needed.
6. **Harmony with the control layer.** The robot is always visible on the left; the
   control panel is one click away and keeps its own order per family.

### Panels by family

Each family has a profile with three lists of panel sections:
- `drive`: on top, what is needed to drive it;
- `below`: under the drive panels;
- `hidden`: not shown.

| Family | Drive | Hidden |
|---|---|---|
| Hands (twist + height + grips) | Keyboard, Command, Pause & Restart | Motion |
| Antagonist (two hand targets) | Hand points / sticks, Pause & Restart | Motion |
| Mimic | Motion, Pause & Restart | Command |

Velocity families follow Hands without grips. A profile is a default: a drag of the
user's own still wins, and it is remembered per family.

## Step 1: live activations and the lab page (built now)

- **Where the activations come from.** Every policy we train with mjlab is a plain MLP
  (for example 675 → 512 → 256 → 128 → 41, ELU). Its weights are in
  `train_checkpoint.pt`. The server runs a shadow forward pass of the same weights on
  the same observation, every control step, for env 0.

  It is exact: the shadow output is checked against the action the backend returned.
  The check is shown in the network section.

  It costs nothing when nobody looks: it only runs while a lab page is open (a lease
  renewed by the page's polling).
- **What is recorded per control step (a "frame").**
  - sim time and episode time;
  - every reward term (weighted, as the RewardManager computes it);
  - the command;
  - the current stimulus;
  - the observation (the sensors, layer 0);
  - every hidden layer's activation after ELU;
  - the output.

  Each layer is quantized to 8 bits with its own scale. A ring buffer keeps the last
  60 s.
- **Transport.** The page polls `lab_poll(since)` about 10 times a second over the same
  WebSocket and receives the new frames (50 per second of simulation). The weights come
  once, with `lab_weights(name)`, as float16. The page computes the messages
  (weight × activation) for whatever instant the cursor is on.
- **Messages between neurons.** For two consecutive layers, the message from neuron i to
  neuron j at time t is `w_ji · a_i(t)`. The page draws the strongest K messages per
  layer pair:
  - the line's thickness is |message|;
  - its colour is the sign;
  - a pulse runs along the line while it is live.
- **Stimuli come from the experiment only.** A trial's shake is a force (N) on one body
  (left hand, right hand, left foot, right foot, pelvis) through `xfrc_applied`, the
  physical equivalent of grabbing it: a sinusoid of the protocol's amplitude, frequency
  and axis, generated by the server step by step, so its timing is exact. The force is
  drawn as an orange arrow on the robot in the 3D view (1 m = 50 N) and on the lab's
  body diagram.

## Step 2: the shaking experiment (built now)

- **Protocol.** A run is a sequence of trials. Each trial is:
  1. rest (baseline);
  2. a shake of one body part along one axis;
  3. recovery.

  The default list goes through each hand, each foot and the pelvis, each along x, y
  and z, repeated N times in shuffled order. A trial where the robot falls is marked
  invalid and the episode restarts.
- **Where it runs: locally, in the live simulator.**
  - Shaking is inference only, and the network is tiny.
  - One run of 5 parts × 3 axes × 3 repetitions × ~4 s takes about 3 minutes.
  - No Kaggle and no GPU are needed. Kaggle comes back in step 3, when modules are
    trained.
  - A headless version of the same protocol on many envs at once gives more
    statistics. It can come later if the live runs prove too noisy.
- **What is saved.** `experiments/<id>/runs/<run_id>.npz` holds:
  - the frames at full rate (float16);
  - the trial table: label, start, end, valid.
- **Analysis.**
  1. Each neuron's response to each label is the mean absolute change from its own
     baseline during the stimulus, divided by the spread of that baseline (a z-score).
  2. A neuron is selective for a label when that z-score stands out over the others.
     Otherwise it is "integration".
  3. Inside each label, neurons are ordered by hierarchical clustering on the
     correlation of their time series. This is temporal co-activation, which is what
     José asked for.

  The result per layer is:
  - a label per neuron;
  - a selectivity matrix (neurons × labels);
  - an order.
- **Reordering the network.** Permuting the neurons of a hidden layer does NOT change
  what the network computes, as long as the rows of the matrix into the layer and the
  columns of the matrix out of it are permuted the same way. So the order found by
  clustering can be:
  - shown in the drawing, with the "Order by modules" toggle;
  - written into a real checkpoint that behaves identically (`permute_mlp()`, tested).

  Here the visualization and the architecture can be in harmony at no cost.
- **Labels.** Clusters get default names (`left_hand`, `right_foot`, `pelvis_push`,
  `integration`…). They can be renamed in the lab. The names are saved in the
  experiment.

## The experiment entity

A family has policies. What was missing is the reason a policy or a measurement exists:
the experiment. Proposed vocabulary, for an academic community:

- **Experiment**: one question asked of one family, with a protocol, its runs and its
  results. A `kind` says what sort it is:
  - `investigation`: measure and understand. Example: shaking the limbs.
  - `training`: teach a skill. Examples: the ellipse zones, the joystick, the targets.
- **Lesson**: kept for step 4, as an experiment of kind `training` that belongs to a
  curriculum, so that a course is a sequence of lessons.

It lives as `experiments/<id>/experiment.json`:
- id, title, kind, family, question;
- protocol: body parts, axes, amplitude per part, rest/shake/recovery seconds,
  frequency, repeats and the seed that fixes the trial order. The page draws the
  schedule from it before the run (`lab_experiment_definition`) and the run follows it
  exactly (`lab_experiment_start(experiment_id)`). To change a protocol, edit this
  file: a changed protocol is a new experiment, not a UI setting;
- policies involved;
- runs;
- results;
- author;
- dates.

The lab lists the experiments of the current family. Existing work maps to it:

| Experiment | Kind |
|---|---|
| "Ellipse zones" (Antagonist, walk_point) | training |
| "Limb shaking" (Antagonist or Hands) | investigation |
| "Agility course" | training (evaluation) |

## Step 3 (plan only): modular training

With the modules known:
1. Train a hand specialist and a leg specialist. In each one, only the weights of its
   own module, plus a shared integration zone, are free; the rest is frozen or
   regularised towards the parent.
2. Mix them with `rugiar fuse` per module instead of per whole tensor.
3. The measure of success is that each skill table stays where it was after the mix:
   no forgetting. This step uses Kaggle and the local GPU chain.

## Step 4 (plan only): teachers, lessons and a community

- Users are the UTN teachers and trainers, with Google sign-in.
- Lessons are organised by many teachers at once: in parallel, in series, with
  prerequisites (correlatives), and as careers.
- Models are stored on Hugging Face under an authorised RUgiar organisation, with links
  back to the repository and their experiment.

## Step 5 (plan only): RUgiar online

A hosted RUgiar where anyone can:
- drive and learn;
- send a training to a cloud;
- watch the result;
- share the policy with the community or keep it private.

The community's improvements feed back into the families.

## Pinch and shake a hand (experiments/hand-pinch)

José, 2026-12-12: pin one hand and shake it, with the robot still, to see how the signal travels
through the whole network. Protocol `stimulus: "pin"`: when the shake phase starts the hand is
held where it is by a spring-damper (400 N/m, 30 N·s/m) to a point that then moves ±8 cm along
one axis at 1.5 Hz; afterwards the hand is let go. `still: true` turns off random points, hand
orders and velocity for the whole run. Left and right hand × x, y, z × 2 repeats, seed 2.
Seen live first; the next step is the same pinch as a perturbation in training.
