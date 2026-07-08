# SteleSR
Bridging the Semantic-Visual Gap: A Universal Super-Resolution Framework for Ancient Stele Inscriptions

Ancient stele inscriptions face irreversible information loss due to millennia of environmental degradation. This paper presents the first systematic effort to address the task of Stele Inscription Text Image Super-Resolution. General-purpose models often suffer from a "semantic-visual imbalance" in this domain, where a lack of structural priors leads to spurious topological connections that render restored text illegible. To resolve this, we propose SISTR, the first systematic benchmark and progressive paradigm that bridges the gap between synthetic noise and real-world damage via LLM-driven structural decoupling and LVM-guided style injection. Furthermore, we introduce SteleSR, a universal restoration framework that integrates Edge-aware and Text Prior losses into diverse super-resolution backbones to ensure both visual authenticity and semantic legibility. Extensive evaluations across semantic and structural metrics demonstrate that SteleSR consistently enhances various models, establishing a pioneering standard for the high-fidelity digital preservation of historical artifacts.

<img width="966" height="600" alt="image" src="https://github.com/user-attachments/assets/1013726f-55f8-4bf1-9712-63780e374b69" />

# Overview
<img width="980" height="191" alt="image" src="https://github.com/user-attachments/assets/bd8b2b61-3d77-4c0f-91fd-94b50010b502" />
<img width="975" height="226" alt="image" src="https://github.com/user-attachments/assets/6f155ba6-129c-4886-9e0d-7354d13b4bf8" />

# Real-World SR Results
<img width="975" height="324" alt="image" src="https://github.com/user-attachments/assets/21307e4e-eb71-4325-9e8e-16e76cbccc8f" />
<img width="976" height="426" alt="image" src="https://github.com/user-attachments/assets/97eb879b-c994-4c94-82c1-cbd6a6e36212" />

# Environment
  
- PyTorch >= 1.7
- BasicSR == 1.3.4.9

# How To Test

The HAT model is used as an example here.
- Refer to `./options/test/HAT` for the configuration files of the models to be evaluated.
- Prepare the testing dataset and pretrained checkpoints before inference.
- The testing results will be saved in the `./results` directory.

```bash
python basicsr/test.py -opt options/test/HAT/HAT_SRx4_ImageNet-LR.yml
```

# How To Train

The HAT model is used as an example here.
- Refer to `./options/train/HAT` for the training configuration files.
- Prepare the training datasets before starting training.
- Training logs and checkpoints will be saved in the `./experiments` directory.

## Stage 1: Training on SISTR-Syn

```bash
python basicsr/train.py -opt options/train/HAT/train_HAT-L_SRx4_ImageNet_from_scratch_test.yml
```

## Stage 2: Finetuning on SISTR-LVM

```bash
python basicsr/train.py -opt options/train/HAT/train_HAT-L_SRx4_finetune_from_ImageNet_pretrain_test.yml
```


