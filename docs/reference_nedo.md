# Reference: NeDO (Neural Deformable Optimizer)

Saved 2026-12-08 at José's request (sent by the Monkey agent). Not tried here; the claims below are the authors', unverified by us.

- What: an iterative neural solver for cloth and soft bodies. Dalian University of Technology + NVIDIA, Apache 2.0.
- Code: https://github.com/zhojyu/nedo. Page: https://zhoujingyu.com/nedo/. Paper: https://zhoujingyu.com/nedo.pdf
- Newton integration in progress (`SolverNeDO`, experimental rigid bodies and joints): https://github.com/newton-physics/newton-neural/pull/8
- Claims: ~110 k parameters; unsupervised training with the physical energy (implicit Euler incremental potential) as the loss;
  48 min on an RTX 4090, 9-10 GB of VRAM; generalises without retraining to several layers, soft volumes and a Franka arm folding a T-shirt; no interpenetration.
- Limits: the official code is tested only on Linux + NVIDIA (CUDA 12), so not on our Macs; Kaggle would be the place to try it.

Why it may matter to RUgiar: simulating soft objects for manipulation, after the G1 can pick up rigid ones. Nothing in the current work (walk and point) needs it.
If someone tries it: one thing at a time, and write the result here.
