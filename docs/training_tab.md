# The Training tab: one standard for every training

José, 2026-12-15: each training is a class. Someone comes in as a teacher, takes a brain
and improves it in one direction with a chosen lesson: a craft of robot education. Every
class is given in the same room, so the page is the same for all of them.

- **Operation** is for using the robot: drive it, free tests.
- **Training** is for teaching: pick a lesson, pick a brain, watch, set the rewards, train.

## The order of the page

General first, particular last. A new training changes only the last block.

| # | Block | Same for every training? | What it shows |
|---|---|---|---|
| 1 | Run banner | yes | Whether something is training now, how far along |
| 2 | Training | yes | The lesson, WATCH (its scene), TRAIN (a new child of the selected policy) |
| 3 | Selected policy | yes | The brain being taught, and the tree of its family |
| 4 | Its brain, live | yes | The body puppet wired to the network. Click a part of the robot: all its input lines; click one line, its name or a message between neurons: that one (Shift adds). The picked ones light up, the rest go dark. "line intensity" or "particles". "small" leaves only the layers |
| 5 | Picked lines over time | yes | One lane per picked line, on the time axis of the rewards. One wire alone opens into everything it carries |
| 6 | Rewards now | yes | One chart, live. No list of its own: the lines carry their names, hovering gives the numbers. Folded with it: every neuron over time, one line each, to look for neurons that follow the rhythm of a stimulus |
| 7 | Rewards along its training | yes | The same terms and colours over the iterations of the run that made the policy |
| 8 | Rewards for the training | yes (terms differ) | **The only list of rewards.** Click a reward: show or hide it in both charts; double click: only that one. Next to it, whether the next run trains with it and its weight, sent with TRAIN |
| 9 | Orchestration | **no** | The lesson's card, and what it asks of the robot, **to look at only**: while WATCH plays, the sticks (walking lessons) and the points on the figure around the robot; stopped, just its rules. Nothing to switch on or tune: that is the lesson's own (`watch.start`). Driving by hand, random points and order lengths are in Operation, panel Command; the gamepad and the keyboard do nothing in this tab, except P (stop / play) |

Not on this page, on purpose: weight histograms and module maps. They did not
help anybody decide how to train. Limb shaking and pinching (`experiments/limb-shaking`,
`experiments/hand-pinch`) keep their files and server code, and will be redesigned before
they come back.

## Rules

1. Nothing changes by itself: the lesson on screen is the one the reader chose. If another page or the
   MCP plays a different one, a line says so. Only a page that loads opens on what is playing.
2. Changing the lesson, or leaving the tab, stops whatever is playing, also random points switched on
   in Operation. E-STOP or a fall takes every pull, push and order off the robot.
3. One list of rewards (block 8) chooses for every chart. The charts share units (per second, weight included) and colours.
4. Anything that only one lesson needs goes in block 9.
5. Every panel folds to its title line with the button at its top right, here and in Operation
   (`web/fold.js`, remembered per panel in the browser). A new panel gets it by having its title
   first; do not write another fold button.
6. Three different stops, each where it belongs:
   - **STOP ROBOT / PLAY ROBOT**, beside the tabs, always visible: freezes the robot and the whole
     loop (`service.pause()`, `hold_while_stopped` in `rugiar_driver_mjlab.py`): no physics, no
     network, about 2 % of a core instead of 160 %. PLAY goes on from the same instant. The server
     keeps its memory and keeps answering. WATCH and Restart wake it.
   - **STOP TRAINING**, in the run banner (and in its lesson): ends the training and everything it
     launched, whatever lesson is on screen. It does not touch the robot.
   - **STOP** in WATCH: ends the scene and leaves the robot still, as STOP ROBOT. WATCH starts it again.

## The colours and the light of the lines

Each part of the body has its colour (`web/puppet.js`, `COLORS`): the left hand blue, the right hand
orange. A pressure sensor has the light version of its own hand's colour, never a colour of its own.

In "line intensity" a line shines with the one quantity that stands for it (`lineSpec` in `web/lab.js`):
the joint's angle, the sensor's pressure, the order (agonist minus antagonist), and for an IMU how fast
it turns. Full light is its largest of the last 10 s, and at least a quarter of the largest of its kind,
so a joint standing still does not shine with its own noise. Within that it follows the swing of
the last 3 s: a finger oscillating around a bent position blinks, a constant value shines steadily. The same quantity is its lane in the chart.

## Adding a training

Create `experiments/<id>/experiment.json` with `kind: "training"`:

| Field | For |
|---|---|
| `title`, `order`, `family`, `stages` | The picker, the tree, and which reward terms are listed (those of the first stage) |
| `question`, `rules`, `status`, or a `card.html` beside it | The card of block 9 |
| `watch.start` / `watch.stop` | The scene WATCH plays |
| `train.argv` | The command TRAIN launches; `{base}` is the selected policy's folder |
| `{rewards}` inside `train.argv` | Where the changed weights go, as `--reward_scale TERM WEIGHT`. Without it the weights are shown but cannot be edited (a tutor's lesson does not train on rewards) |
| `orchestration: "control"` | Draws the control in block 9: the sticks as they are held, and what the training asks, in lines read from the stage's own config (`control/training_orders.py`) |

From a terminal the same run is `rugiar chapter train ID --base POLICY --reward TERM WEIGHT`.

WATCH of a walking lesson calls `set_random_orders` (`stage`, `pushes`): the live robot gets orders
with the ranges, shares and lengths of that stage, and the control moves by itself.
Somebody driving it from Operation, a gamepad there or the MCP ends it.

A lesson without a recipe of its own uses the default one, `legged_gym/scripts/lesson_train.py`: one
run from the selected policy, 200 iterations (on a Mac, native MuJoCo and the Apple GPU), and the result hangs from it in the tree as
`<prefix>_<lesson>_t<k>`. It has **no exam**; only a run that ends falling much more than it began is
not installed. A lesson that matters should get its own exam, as `portions.py` has.
