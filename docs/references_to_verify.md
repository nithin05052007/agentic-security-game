# References to Verify

> [!IMPORTANT]
> The human researcher must independently verify every citation before it is cited in the paper, slides, or documentation. Never cite from memory or treat an unverified candidate as verified fact.

| Key | Candidate Citation | Status | Notes |
|---|---|---|---|
| `bondi2020birdsai` | Bondi et al., "BIRDSAI: A Dataset for Detection and Tracking in Aerial Thermal Infrared Videos", WACV 2020 | Pending Verification | BIRDSAI thermal dataset benchmark |
| `fang2015paws` | Fang, Stone, Tambe, "When Security Games Go Green: Designing Defender Strategies to Protect Wildlife and Fish", IJCAI 2015 | Pending Verification | Security games for anti-poaching (PAWS foundation) |
| `conitzer2006computing` | Conitzer & Sandholm, "Computing the optimal strategy to commit to", EC 2006 | Pending Verification | Foundations of Stackelberg equilibria computation |
| `paruchuri2008dobss` | Paruchuri et al., "Playing games for security: An efficient approach for solving Bayesian Stackelberg games", AAMAS 2008 | Pending Verification | DOBSS formulation |
| `kiekintveld2009origami` | Kiekintveld et al., "Computing optimal randomized resource allocations for massive security games", AAMAS 2009 | Pending Verification | ORIGAMI algorithm for fast exact SSE |
| `nguyen2013suqr` | Nguyen, Yang, Azaria, Kraus, Tambe, "Analyzing the Effectiveness of SUQR in Security Games", AAAI 2013 | Pending Verification | Subjective Utility Quantal Response |
| `guo2017calibration` | Guo et al., "On Calibration of Modern Neural Networks", ICML 2017 | Pending Verification | Temperature / Platt scaling & ECE metrics |
| `angelopoulos2021conformal` | Angelopoulos & Bates, "A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification" | Pending Verification | Conformal prediction |
| `kiekintveld2013interval` | Kiekintveld et al., "Security games with interval uncertainty" | Pending Verification | Robust game formulation |
| `guardss` | Bondi et al., "To Signal or Not To Signal: Exploiting Uncertain Real-Time Information in Signaling Games for Security and Sustainability", AAAI 2020 | Primary source located and checked 2026-10-26; human review pending | DOI 10.1609/aaai.v34i02.5493; final paper §3.1 distinguishes detection miss rate gamma from signaling-observation matrix Pi; the repository binary proxy is not the original solver |
| `ultralytics_yolo` | Ultralytics YOLO Documentation | Pending Verification | Software library documentation |


## PPT source checks on 2026-10-26

Primary sources consulted for docs/PPT_CONTENT.md. Human bibliography review remains pending.

- Bondi et al., BIRDSAI, WACV 2020: CVF paper listing and dataset documentation.
  https://openaccess.thecvf.com/content_WACV_2020/html/Bondi_BIRDSAI_A_Dataset_for_Detection_and_Tracking_in_Aerial_Thermal_WACV_2020_paper.html
- Conitzer and Sandholm, Computing the Optimal Strategy to Commit to, EC 2006:
  https://scholars.duke.edu/publication/766184 and https://users.cs.duke.edu/~conitzer/commitEC06.pdf
- Fang et al., Deploying PAWS, IAAI 2016, primary author-hosted PDF:
  https://www.cais.usc.edu/wp-content/uploads/2017/07/Fang-et-al-IAAI16_PAWS-1.pdf
- Ultralytics YOLO26 model documentation: https://docs.ultralytics.com/models/yolo26/
  Family capabilities are distinguished from this project's actual configuration.

## Detailed research presentation source checks — 2026-10-26

See `docs/PPT_RESEARCH_CONTENT.md`. Primary texts were read; this does not imply
human bibliography approval or a completed reproduction of any method.

- **Paper 1 / GUARDSS:** Bondi, Oh, Xu, Fang, Dilkina and Tambe (2020),
  AAAI 34(02), 1369–1377. Publisher record:
  https://ojs.aaai.org/index.php/AAAI/article/view/5493
  Final paper: https://ojs.aaai.org/index.php/AAAI/article/view/5493/5349
  Section 3.1 defines the false-negative rate and separate signaling-observation
  uncertainty. Raw emitted-box confidence cannot simply replace the miss rate.
- **Paper 6:** Perrault, Fang, Sinha and Tambe (2020),
  *AI for Social Impact: Learning and Planning in the Data-to-Deployment Pipeline*,
  AI Magazine 41(4), 3–16, DOI 10.1609/aimag.v41i4.5296.
  https://crcs.seas.harvard.edu/sites/g/files/omnuum6171/files/crcs/files/2001.00088.pdf
  The SPOT section's perfect-detection assumption describes its SEG planning
  model, not the measured performance of the SPOT detector. It is historical
  motivation, not proof that later work does not address imperfect sensing.
- **Paper 5:** Xu et al., *Stay Ahead of Poachers: Illegal Wildlife Poaching
  Prediction and Patrol Planning Under Uncertainty with Field Test Evaluations*,
  full preprint arXiv:1903.06669 (2019): https://arxiv.org/pdf/1903.06669
  Section VI.C, Equation (4), uses predictive-model uncertainty in historical
  patrol planning. Its variance is not live visual detector confidence. The full
  version and the shorter ICDE 2020 publication must not be conflated.
- **Paper 3 / PAWS:** the existing Fang et al. IAAI 2016 primary source above is
  used provisionally. The human's exact numbered-paper identity remains pending.
  Do not equate a static-prior baseline with a full PAWS reproduction.
