# Portfolio brief: perception and decision-making under uncertainty

A Python research package with sequence-level data separation, detector evaluation/calibration utilities, spatial belief updates, security-game solvers, patrol sampling and a seeded coverage simulator. A separate classroom application demonstrates BFS and heaps.

## Current evidence

The [new benchmark](../evidence/planning-20261207/README.md) includes five planners, two attacker models, two sensor conditions and 20 paired seeds: 400 episodes. The reactive baseline has the highest mean protection in every condition. Historical sensor/calibration assumptions constrain interpretation; this is not evaluation of a newly trained detector.

The historical detector recovery reports 11.52% mAP50 and 4.92% human AP50; its raw artifacts are not redistributed. Do not present older protection gains, calibration improvements or FPS claims as current evidence.

## Resume wording — only for work you can explain and attribute

- Developed a perception-to-planning research package with sequence-leakage checks, spatial belief tracking and Stackelberg security-game solvers.
- Evaluated five patrol policies over 400 synthetic episodes using paired seeds, bootstrap intervals and Holm-adjusted comparisons; identified conditions where a reactive baseline outperformed the belief-aware planner.

Describe what you personally designed, implemented, reviewed and tested. Do not imply independent authorship of inherited or AI-assisted work.

## Interview preparation

1. Why split video data by sequence rather than frame?
2. Why is detector confidence not automatically a calibrated probability?
3. Why must the attacker respond to committed marginals rather than sampled patrols?
4. Why can a reactive policy beat a more complex planner?
5. Why do coverage simulations not establish flight feasibility or field effectiveness?
6. How would you obtain an untouched test set after repeated model-development experiments?

Recovered 2,483 official frames and labels and completed a bounded human-only pilot: pretrained AP50 0.19%, fine-tuned AP50 1.73%. These weak results are documented in the [pilot evidence](../evidence/human-pilot-20261207/README.md). Next: diagnose small-target and class-support failures and obtain independent sequence evaluation. Do not target an arbitrary accuracy percentage.
