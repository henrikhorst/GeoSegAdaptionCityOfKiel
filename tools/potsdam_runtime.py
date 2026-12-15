"""Shared runtime policy and UNetFormer configuration for the Potsdam stages.

Python 3.8 compatible. Run configs via GeoSeg's training/evaluation entry points
from analysis/airs. Environment variables take precedence over platform defaults.
Importing this module alone does not initialize PyTorch, datasets or models.
"""
import os
import platform
from random import Random

DEMO_TRAIN_BATCHES = 2
DEMO_VAL_BATCHES = 1
PILOT_TRAIN_SAMPLES = 96
SUBSET_SEED = 42
STAGE_EPOCHS = {'demo': 1, 'pilot': 3, 'full': 45}
EXPECTED_SPLITS = (2376, 36, 504)


def resolve_runtime(system, cuda_available, environ=None):
    """Resolve policy without importing torch; useful for tests on any host."""
    env = os.environ if environ is None else environ

    def integer(name, default, minimum=0):
        try:
            value = int(env.get(name, str(default)))
        except (ValueError, TypeError) as exc:
            raise ValueError(f'{name} must be an integer') from exc
        if value < minimum:
            raise ValueError(f'{name} must be >= {minimum}')
        return value

    requested = env.get('GEOSEG_DEVICE', 'auto').strip().lower()
    if requested not in ('auto', 'cpu', 'cuda'):
        raise ValueError('GEOSEG_DEVICE must be auto, cpu or cuda')
    if requested == 'cuda' and not cuda_available:
        raise RuntimeError('CUDA requested, but torch.cuda.is_available() is False. Check your PyTorch build and GPU driver.')
    use_cuda = requested == 'cuda' or (requested == 'auto' and cuda_available)
    accelerator = 'cuda' if use_cuda else 'cpu'
    train_batch_size = integer('GEOSEG_TRAIN_BATCH_SIZE', 8, 1)
    val_batch_size = integer('GEOSEG_VAL_BATCH_SIZE', 8, 1)
    num_workers = integer('GEOSEG_NUM_WORKERS', 1 if system.lower() == 'linux' else 0)
    pin = integer('GEOSEG_PIN_MEMORY', int(use_cuda))
    if pin not in (0, 1):
        raise ValueError('GEOSEG_PIN_MEMORY must be 0 or 1')
    prefetch = integer('GEOSEG_PREFETCH_FACTOR', 1, 1)
    try:
        mosaic = float(env.get('GEOSEG_MOSAIC_RATIO', '0.25'))
    except (ValueError, TypeError) as exc:
        raise ValueError('GEOSEG_MOSAIC_RATIO must be a number between 0 and 1') from exc
    if not 0 <= mosaic <= 1:
        raise ValueError('GEOSEG_MOSAIC_RATIO must be between 0 and 1')
    return dict(accelerator=accelerator, gpus=1, train_batch_size=train_batch_size,
                val_batch_size=val_batch_size, num_workers=num_workers,
                pin_memory=bool(pin), prefetch_factor=prefetch, mosaic_ratio=mosaic)


def sample_counts(stage, train_count, val_count, train_batch_size, val_batch_size):
    """Return base training/validation sample counts before augmentation.

    Demo takes complete training batches. Pilot rounds its target UP to a full
    batch (capped by the available number of complete batches). Full keeps the
    whole split and preserves GeoSeg's drop_last=True training loader.
    """
    if stage not in STAGE_EPOCHS:
        raise ValueError(f'Unknown Potsdam training stage: {stage}')
    if train_batch_size < 1 or val_batch_size < 1:
        raise ValueError('Batch sizes must be positive')
    if val_count < 1 or train_count < train_batch_size:
        raise ValueError('Validation split is empty or training batch size exceeds the dataset size.')
    complete_batches = train_count // train_batch_size
    if stage == 'demo':
        return (min(DEMO_TRAIN_BATCHES, complete_batches) * train_batch_size,
                min(DEMO_VAL_BATCHES * val_batch_size, val_count))
    if stage == 'pilot':
        batches = (PILOT_TRAIN_SAMPLES + train_batch_size - 1) // train_batch_size
        return min(batches, complete_batches) * train_batch_size, val_count
    return train_count, val_count


def stable_subset(dataset, count, subset_class, seed=SUBSET_SEED):
    if count == len(dataset):
        return dataset
    if not 0 < count <= len(dataset):
        raise ValueError('Subset size must be positive and no larger than the dataset.')
    # GeoSeg uses image IDs derived from directory listings. Sort them before
    # sampling so a different filesystem listing order does not change the IDs.
    ids = getattr(dataset, 'img_ids', None)
    indices = list(range(len(dataset)))
    if ids is not None:
        if len(ids) != len(dataset):
            raise ValueError('Potsdam dataset image IDs do not match its length.')
        indices.sort(key=lambda i: str(ids[i]))
    return subset_class(dataset, Random(seed).sample(indices, count))


def experiment_name(stage, runtime, train_samples, val_samples, environ=None):
    env = os.environ if environ is None else environ
    r = runtime
    profile = (f"{r['accelerator']}-b{r['train_batch_size']}-v{r['val_batch_size']}"
               f"-w{r['num_workers']}-p{int(r['pin_memory'])}-m{r['mosaic_ratio']:g}")
    if r['num_workers']:
        profile += f"-pf{r['prefetch_factor']}"
    if stage == 'full':
        base = 'unetformer-r18-768crop-ms-e45-benchmark'
    else:
        base = f'unetformer-r18-potsdam-benchmark-{stage}-n{train_samples}-v{val_samples}-e{STAGE_EPOCHS[stage]}'
    name = env.get('GEOSEG_RUN_NAME', f'{base}-{profile}')
    if (not name or name != name.strip() or name.endswith('.')
            or any(c in name for c in '/\\:<>|?*"') or any(ord(c) < 32 for c in name)):
        raise ValueError('GEOSEG_RUN_NAME must be a nonempty filename, not a path')
    return name


def build_potsdam_config(stage):
    """Create fresh model, datasets, loaders and optimizer for exactly one stage.

    Return only GeoSeg's configuration values; no shared mutable models or
    optimizers. The three small config entry files export this dictionary.
    """
    if stage not in STAGE_EPOCHS:
        raise ValueError(f'Unknown Potsdam training stage: {stage}')
    import torch
    from torch.utils.data import DataLoader, Subset
    from geoseg.losses import UnetFormerLoss
    from geoseg.datasets.potsdam_dataset import CLASSES, PotsdamDataset, train_aug, val_aug
    from geoseg.models.UNetFormer import UNetFormer
    from tools.utils import Lookahead, process_model_params

    system = platform.system()
    cuda_available = torch.cuda.is_available()
    r = resolve_runtime(system, cuda_available)
    max_epoch = STAGE_EPOCHS[stage]
    print(f'Runtime: {system}, torch={torch.__version__}, CUDA build={torch.version.cuda}, '
          f"CUDA available={cuda_available}, accelerator={r['accelerator']}, devices={r['gpus']}", flush=True)
    if r['accelerator'] == 'cuda':
        print(f'GPU: {torch.cuda.get_device_name(0)}', flush=True)
    prefetch = r['prefetch_factor'] if r['num_workers'] else 'disabled'
    print(f"Runtime settings: train_batch={r['train_batch_size']}, val_batch={r['val_batch_size']}, "
          f"workers={r['num_workers']}, pin_memory={r['pin_memory']}, mosaic={r['mosaic_ratio']}, "
          f'prefetch={prefetch}, stage={stage}, epochs={max_epoch}', flush=True)

    # Independent validation and test datasets. Keep the underlying training
    # dataset intact: mosaics may draw additional source patches from it even
    # when the demo/pilot loader uses a small subset of base sample indices.
    train_dataset = PotsdamDataset(data_root='data/potsdam/train', mode='train',
                                   mosaic_ratio=r['mosaic_ratio'], img_dir='images_1024',
                                   mask_dir='masks_1024', transform=train_aug)
    val_dataset = PotsdamDataset(data_root='data/potsdam/val', mode='val',
                                 img_dir='images_1024', mask_dir='masks_1024', transform=val_aug)
    test_dataset = PotsdamDataset(data_root='data/potsdam/test', mode='test',
                                  img_dir='images_1024', mask_dir='masks_1024', transform=val_aug)
    sizes = (len(train_dataset), len(val_dataset), len(test_dataset))
    if sizes != EXPECTED_SPLITS:
        raise ValueError(f'Expected Potsdam benchmark splits {EXPECTED_SPLITS}; found {sizes}. Check the prepared data.')
    train_samples, val_samples = sample_counts(stage, sizes[0], sizes[1],
                                               r['train_batch_size'], r['val_batch_size'])
    train_selection = stable_subset(train_dataset, train_samples, Subset)
    val_selection = stable_subset(val_dataset, val_samples, Subset)
    loader_options = dict(num_workers=r['num_workers'], pin_memory=r['pin_memory'])
    if r['num_workers']:
        loader_options['prefetch_factor'] = r['prefetch_factor']
    # Do not pass prefetch_factor when multiprocessing is disabled.
    train_loader = DataLoader(dataset=train_selection, batch_size=r['train_batch_size'],
                              shuffle=True, drop_last=True, **loader_options)
    val_loader = DataLoader(dataset=val_selection, batch_size=r['val_batch_size'],
                            shuffle=False, drop_last=False, **loader_options)
    weights_name = experiment_name(stage, r, train_samples, val_samples)
    print(f'Datasets: train={sizes[0]}, val={sizes[1]}, test={sizes[2]}; '
          f'loader samples: train={train_samples}, val={val_samples}; '
          f'batches/epoch: train={len(train_loader)}, val={len(val_loader)}', flush=True)
    if stage == 'full' and train_samples % r['train_batch_size']:
        print(f"Training drop_last=True: {train_samples % r['train_batch_size']} "
              'base sample(s) omitted per epoch with the chosen batch size.', flush=True)
    print(f'Run name: {weights_name}', flush=True)

    # Keep the original model and optimization protocol in all three stages.
    ignore_index = len(CLASSES)
    num_classes = len(CLASSES)
    lr, weight_decay = 6e-4, 0.01
    backbone_lr, backbone_weight_decay = 6e-5, 0.01
    net = UNetFormer(num_classes=num_classes)
    loss = UnetFormerLoss(ignore_index=ignore_index)
    layerwise_params = {'backbone.*': dict(lr=backbone_lr, weight_decay=backbone_weight_decay)}
    net_params = process_model_params(net, layerwise_params=layerwise_params)
    base_optimizer = torch.optim.AdamW(net_params, lr=lr, weight_decay=weight_decay)
    optimizer = Lookahead(base_optimizer)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=15, T_mult=2)

    return dict(r, stage=stage, max_epoch=max_epoch, ignore_index=ignore_index,
                lr=lr, weight_decay=weight_decay, backbone_lr=backbone_lr,
                backbone_weight_decay=backbone_weight_decay, num_classes=num_classes,
                classes=CLASSES, weights_name=weights_name,
                weights_path=f'model_weights/potsdam/{weights_name}', test_weights_name=weights_name,
                log_name=f'potsdam/{weights_name}', monitor='val_F1', monitor_mode='max',
                save_top_k=1, save_last=True, check_val_every_n_epoch=1,
                pretrained_ckpt_path=None, resume_ckpt_path=None, net=net, loss=loss,
                use_aux_loss=True, train_dataset=train_dataset, val_dataset=val_dataset,
                test_dataset=test_dataset, train_loader=train_loader, val_loader=val_loader,
                train_samples=train_samples, val_samples=val_samples, subset_seed=SUBSET_SEED,
                layerwise_params=layerwise_params, net_params=net_params,
                base_optimizer=base_optimizer, optimizer=optimizer, lr_scheduler=lr_scheduler)
