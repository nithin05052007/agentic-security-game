# Future Work & Research Roadmap

This document catalogs research ideas, theoretical extensions, and operational enhancements that were placed out of scope during the final freeze of the ASG project.

---

## 1. Multi-Spectral & Multi-Sensor Fusion
* **Optical + Thermal Fusion:** Integrating visible-light RGB with thermal infrared (TIR) to overcome thermal blooming during high midday ground temperatures.
* **Acoustic Drone Detection:** Equipping UAVs with directional microphone arrays to detect poacher gunfire, vehicles, or chainsaw noise.

---

## 2. Dynamic Adversarial Evasion & Multi-Poacher Coordination
* **Dynamic Poacher Evasion:** Modeling poachers that reactively change transit paths upon hearing or seeing the UAV.
* **Coordinated Poacher Gangs:** Formulating security games against multiple coordinated adversaries attacking different reserve sectors simultaneously.
* **Thermal Decoys & Countermeasures:** Game-theoretic defense against adversaries deploying smoke flares or thermal heat decoys to inject false positives.

---

## 3. Large-Scale Hierarchical Reserve Decomposition
* **Scale Bottleneck:** ORIGAMI requires 6.47 seconds on 1,600 targets ($40 \times 40$ grids).
* **Hierarchical Sector Partitioning:** Partitioning park-scale reserves ($> 1,000\text{ km}^2$) into coarse macro-sectors solved by master LPs, with micro-patrols solved locally in sub-seconds.

---

## 4. Hardware Flight Testing & Aerodynamic Simulation
* **Onboard Edge Compute:** Packaging the ONNX pipeline onto an NVIDIA Jetson Orin Nano companion computer mounted on a physical fixed-wing UAV.
* **Fixed-Wing Flight Dynamics:** Simulating minimum turn radius constraints, wind drift compensation, and altitude-dependent field-of-view scaling.
