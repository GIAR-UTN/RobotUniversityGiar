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
| 4 | Its brain, live | yes | The body puppet wired to the network. Folds to a small version |
| 5 | Rewards now | yes | One chart with every reward term of the robot on screen; the chooser below it. Folded with it: every neuron over time, one line each, to look for neurons that follow the rhythm of a stimulus |
| 6 | Rewards along its training | yes | The same terms, colours and chooser over the iterations of the run that made the policy |
| 7 | Rewards for the training | yes (terms differ) | Which terms count and how much in the next run; sent with TRAIN |
| 8 | Orchestration | **no** | The lesson's card, and how its orders are drawn: the ellipse of points for the hands, a joystick for a velocity command |

Not on this page, on purpose: weight histograms and module maps. They did not
help anybody decide how to train. Limb shaking and pinching (`experiments/limb-shaking`,
`experiments/hand-pinch`) keep their files and server code, and will be redesigned before
they come back.

## Rules

1. Nothing changes by itself: the lesson on screen is the one the reader chose.
2. Changing the lesson, or leaving the tab, stops whatever is playing.
3. The two reward charts share units (per second, weight included), colours and chooser.
4. Anything that only one lesson needs goes in block 8.

## Adding a training

Create `experiments/<id>/experiment.json` with `kind: "training"`:

| Field | For |
|---|---|
| `title`, `order`, `family`, `stages` | The picker, the tree, and which reward terms are listed (those of the first stage) |
| `question`, `rules`, `status`, or a `card.html` beside it | The card of block 8 |
| `watch.start` / `watch.stop` | The scene WATCH plays |
| `train.argv` | The command TRAIN launches; `{base}` is the selected policy's folder |
| `{rewards}` inside `train.argv` | Where the changed weights go, as `--reward_scale TERM WEIGHT`. Without it the weights are shown but cannot be edited (a tutor's lesson does not train on rewards) |

From a terminal the same run is `rugiar chapter train ID --base POLICY --reward TERM WEIGHT`.
