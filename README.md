# SteleSR
A Benchmark for Chinese Stele Inscription Text Image Super-Resolution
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


