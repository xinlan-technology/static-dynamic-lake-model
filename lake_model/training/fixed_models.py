"""Train one base model with given hyperparameters and save its checkpoint."""

from dataclasses import dataclass

from lake_model.data.datasets import create_dataloaders
from lake_model.io_utils import save_torch_atomic
from lake_model.models.lake_temperature import LakeTemperatureModel
from lake_model.training.trainer import Trainer, set_global_seed


@dataclass(frozen=True)
class ModelSpec:
    """Encoder type, model settings and training hyperparameters of one fit."""

    encoder_type: str
    model_config: dict
    best_params: dict


def train_fixed_model(
    config,
    spec,
    observation_splits,
    glm_splits,
    device,
    checkpoint_path,
    history_dir,
    seed,
    glm_sampling_rate,
    use_embedding=True,
):
    """Pretrain on GLM samples when glm_sampling_rate > 0, fine-tune on observations, save the checkpoint.

    use_embedding: False zeroes the normalized embedding in both stages; the checkpoint stores the value.
    """
    batch_size = int(spec.best_params['batch_size'])

    set_global_seed(seed)
    model = LakeTemperatureModel(spec.model_config, encoder_type=spec.encoder_type)
    trainer = Trainer(
        model,
        device,
        float(spec.best_params['learning_rate']),
        float(spec.best_params['weight_decay']),
        float(spec.best_params['grad_clip_norm']),
        history_dir,
    )

    # Built first so that both stages use the statistics of the observation training samples; building
    # the loaders draws no random numbers
    finetune_seed = int(seed) + 1
    observation_loaders = create_dataloaders(
        config,
        observation_splits,
        batch_size=batch_size,
        seed=finetune_seed,
        num_workers=0,
        use_embedding=use_embedding,
    )
    if glm_sampling_rate > 0:
        glm_loaders = create_dataloaders(
            config,
            glm_splits,
            batch_size=batch_size,
            seed=seed,
            stats=observation_loaders['stats'],
            use_embedding=use_embedding,
        )
        trainer.pretrain(
            glm_loaders['train'],
            glm_loaders['val'],
            epochs=config.training.pretrain_epochs,
        )

    # Reseed so that the dropout draws of fine-tuning do not depend on whether or how long pretraining ran
    set_global_seed(finetune_seed)
    trainer.finetune(
        observation_loaders['train'],
        observation_loaders['val'],
        epochs=config.training.finetune_epochs,
    )
    save_torch_atomic({
        'encoder_type': spec.encoder_type,
        'model_state_dict': model.state_dict(),
        'model_config': spec.model_config,
        'best_params': spec.best_params,
        'normalization_stats': observation_loaders['stats'],
        'glm_sampling_rate': float(glm_sampling_rate),
        'training_seed': int(seed),
        'use_embedding': bool(use_embedding),
    }, checkpoint_path)
