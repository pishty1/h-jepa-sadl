# H-JEPA + SADL for FourRoom

Can a dot learn to find its way through four connected rooms from pictures and examples of movement? H-JEPA imagines routes at two levels. The upper level chooses a scene to aim for. The lower level chooses movements to get there. Our SADL variant adds a training penalty that encourages different images to produce more varied features inside the visual encoder.

This repository accompanies the seven-epoch model trained for 50,050 updates. The checkpoint and its action normalizer are in a private Hugging Face repository. To run inference, use a Hugging Face account that the owner has granted access to. [Model on Hugging Face](https://huggingface.co/pishty/fourroom-h-jepa-sadl)

## Watch a run

On official task 4, the dot starts in the lower-right room. The green ring marks the goal. The animation replays the SADL model’s recorded movements until it reaches the goal at move 184. The original model missed this particular goal within the 210-move budget.

![Replay of the dot navigating FourRoom on official task 4](example/task-4.gif)

## Try a prediction on CPU

Take the starting image and the first five movement commands from that run. The example asks the trained lower-level predictor what the scene will look like after those commands, then compares its 192 predicted features with the features of the observed scene. The replay above and the results below are available to everyone.

With Python 3.11, run these commands from a clone of this repository. The checkpoint uses the original H-JEPA model classes, so the example loads them from a pinned checkout.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
git clone https://github.com/kevinghst/H-JEPA.git H-JEPA
git -C H-JEPA checkout 97054ecaff83e13839195ec4b92d74c08a0127c5
hf auth login
hf download pishty/fourroom-h-jepa-sadl fourroom_hjepa_l2_object.ckpt normalizer.pt --revision 0a8423728ec131fca4a38c3c192a81080fb83ae8 --local-dir weights
python example/predict.py --upstream H-JEPA --weights weights
```

The example checks the SHA-256 of both artifacts before loading them. In our CPU test it predicted 192 features with a mean squared difference of about 0.0071. The full navigation evaluation uses both levels and tests whether the dot physically reaches the goal.

## Navigation results

| Test | Original H-JEPA | H-JEPA + SADL |
| --- | ---: | ---: |
| Official FourRoom tasks, matched NVIDIA A40 runs | 48/50 (96%) | 48/50 (96%) |
| Selected three-door detours, Apple MPS | 3/22 | 12/22 |

On the official test, both models reached 47 goals in common. SADL gained task 4 and lost task 17. Both missed task 9. We used the same starting states, goal images, planner settings and seed schedule, with 210 moves per task. The CSV records the first move within 16 pixels of the goal. A blank means the model missed. [All 50 task results](results/official-50.csv)

The 22 detours were selected from cases where an earlier baseline struggled. They show where the training change helped in this investigation. The H-JEPA paper reports 81.3% ± 6.7% on the comparable two-level FourRoom test across three independently trained models. Our comparison uses one checkpoint per method. [Paper, Table 9](https://arxiv.org/abs/2610.06805)

## Original work

H-JEPA was developed by Wancong Zhang, Basile Terver, Mike Rabbat, Yann LeCun and Randall Balestriero. Their repository provides the training code, FourRoom task download instructions and full planning evaluator. For navigation evaluation with this checkpoint, use their two-level FourRoom configuration, point the policy at the downloaded checkpoint, and keep normalizer.pt alongside it. [Upstream implementation and evaluation guide](https://github.com/kevinghst/H-JEPA/tree/97054ecaff83e13839195ec4b92d74c08a0127c5)
