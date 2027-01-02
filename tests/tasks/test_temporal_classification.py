# Copyright (c) TorchGeo Contributors. All rights reserved.
# Licensed under the MIT License.

import os
from typing import Literal

import pytest
from lightning.pytorch import Trainer

from torchgeo.datamodules import CropHarvestDataModule, MisconfigurationException
from torchgeo.datasets import CropHarvest
from torchgeo.main import main
from torchgeo.tasks import TemporalClassification


class TestTemporalClassification:
    @pytest.mark.parametrize('name', ['cropharvest_binary', 'cropharvest_multiclass'])
    def test_trainer(self, name: str, fast_dev_run: bool) -> None:
        config = os.path.join('tests', 'conf', name + '.yaml')

        args = [
            '--config',
            config,
            '--trainer.accelerator',
            'cpu',
            '--trainer.fast_dev_run',
            str(fast_dev_run),
            '--trainer.max_epochs',
            '1',
            '--trainer.log_every_n_steps',
            '1',
        ]

        main(['fit', *args])
        try:
            main(['test', *args])
        except MisconfigurationException:
            pass
        try:
            main(['predict', *args])
        except MisconfigurationException:
            pass

    @pytest.mark.parametrize('task', ['binary', 'multiclass'])
    def test_predict(self, task: Literal['binary', 'multiclass']) -> None:
        root = os.path.join('tests', 'data', 'cropharvest')
        model = TemporalClassification(
            in_channels=18, task=task, num_classes=6, len_max_seq=12
        )
        datamodule = CropHarvestDataModule(root=root, task=task)
        datamodule.predict_dataset = CropHarvest(root)
        trainer = Trainer(accelerator='cpu')
        trainer.predict(model=model, datamodule=datamodule)
