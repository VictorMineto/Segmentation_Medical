import numpy
import torch
import random
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from dataio.loader import get_dataset, get_dataset_path
from dataio.transformation import get_dataset_transformation
from utils.util import json_file_to_pyobj
from utils.visualiser import Visualiser
from utils.error_logger import ErrorLogger


from models import get_model


def train(arguments):

    # Reproducibility
    random.seed(42)
    numpy.random.seed(42)
    torch.manual_seed(42)

    # Parse input arguments
    json_filename = arguments.config
    network_debug = arguments.debug

    # Load options
    json_opts = json_file_to_pyobj(json_filename)
    train_opts = json_opts.training

    # Architecture type
    arch_type = train_opts.arch_type

    # Setup Dataset and Augmentation
    ds_class = get_dataset(arch_type)
    ds_path = get_dataset_path(arch_type, json_opts.data_path)
    ds_transform = get_dataset_transformation(
        arch_type,
        opts=json_opts.augmentation
    )

    # Setup the NN Model
    model = get_model(json_opts.model)

    if network_debug:
        print('# of pars: ', model.get_number_parameters())
        print(
            'fp time: {0:.3f} sec\tbp time: {1:.3f} sec per sample'.format(
                *model.get_fp_bp_time()
            )
        )
        exit()

    # ==========================================================
    # DEBUG: SINGLE FIXED PATCH OVERFITTING TEST
    # Set to False to return to normal training
    # ==========================================================

    DEBUG_ONE_PATCH = False

    # Setup Training Dataset
    train_dataset = ds_class(
        ds_path,
        split='train',
        transform=(
            ds_transform['valid']
            if DEBUG_ONE_PATCH
            else ds_transform['train']
        ),
        preload_data=train_opts.preloadData
    )

    if DEBUG_ONE_PATCH:

        print("\n========== ONE PATCH OVERFITTING TEST ==========")

        # Find the training center crop containing
        # the largest number of different organs
        candidates = []

        for i in range(len(train_dataset)):

            _, label = train_dataset[i]

            present = set(torch.unique(label).tolist())
            organ_classes = present & {1, 2, 3, 4}

            score = len(organ_classes)

            candidates.append((score, i, present))

        score, index, present = max(
            candidates,
            key=lambda x: x[0]
        )

        print("Selected training case:", index)
        print("Classes present:", sorted(present))
        print("Number of foreground organs:", score)

        # Keep only one training sample
        train_dataset = Subset(train_dataset, [index])

        print("Number of training patches:", len(train_dataset))
        print("================================================\n")

    # Setup Training DataLoader
    train_loader = DataLoader(
        dataset=train_dataset,
        num_workers=0,
        batch_size=1 if DEBUG_ONE_PATCH else train_opts.batchSize,
        shuffle=not DEBUG_ONE_PATCH
    )

  
        # Validation Dataset
    # No held-out test data used during training
    if not DEBUG_ONE_PATCH:

        valid_dataset = ds_class(
            ds_path,
            split='validation',
            transform=ds_transform['valid'],
            preload_data=train_opts.preloadData
        )

        valid_loader = DataLoader(
            dataset=valid_dataset,
            num_workers=0,
            batch_size=train_opts.batchSize,
            shuffle=False
        )

    # Check dataset sizes
    print("DEBUG_ONE_PATCH:", DEBUG_ONE_PATCH)
    print("Training samples:", len(train_dataset))

    if not DEBUG_ONE_PATCH:
        print("Validation samples:", len(valid_dataset))

    # Visualisation Parameters
    visualizer = Visualiser(
        json_opts.visualisation,
        save_dir=model.save_dir
    )

    error_logger = ErrorLogger()

    # Training Function
    model.set_scheduler(train_opts)

    if DEBUG_ONE_PATCH:
        print("Optimizer:", type(model.optimizer_S).__name__)
        assert isinstance(model.optimizer_S, torch.optim.SGD), (
            "The one-patch experiment is configured to use SGD."
        )

    for epoch in range(model.which_epoch, train_opts.n_epochs):

        print(
            '(epoch: %d, total # iters: %d)' %
            (epoch, len(train_loader))
        )

        # ======================================================
        # TRAINING
        # ======================================================

        for epoch_iter, (images, labels) in tqdm(
            enumerate(train_loader, 1),
            total=len(train_loader)
        ):

            # Make a training update
            model.set_input(images, labels)
            model.optimize_parameters()

            # Error visualisation
            errors = model.get_current_errors()
            error_logger.update(errors, split='train')

        # ======================================================
        # VALIDATION
        # ======================================================

                # ======================================================
        # VALIDATION
        # ======================================================

        # Debug: evaluate the SAME training patch
        # Normal: evaluate the validation dataset

        if DEBUG_ONE_PATCH:
            eval_pairs = [(train_loader, 'validation')]
        else:
            eval_pairs = [(valid_loader, 'validation')]

        for loader, split in eval_pairs:

            for epoch_iter, (images, labels) in tqdm(
                enumerate(loader, 1),
                total=len(loader)
            ):

                # Forward pass
                model.set_input(images, labels)
                model.validate()

                # DEBUG: Check spleen predictions at final epoch
                if DEBUG_ONE_PATCH and epoch == train_opts.n_epochs - 1:

                    gt = labels.squeeze(1).long().cpu()
                    pred = model.prediction.detach().argmax(dim=1).cpu()

                    print("Spleen GT voxels:", (gt == 4).sum().item())
                    print("Spleen predicted voxels:", (pred == 4).sum().item())
                    print(
                        "Correct spleen voxels:",
                        ((gt == 4) & (pred == 4)).sum().item()
                    )

                # Error visualisation
                # IMPORTANT: These lines must be OUTSIDE the DEBUG if
                errors = model.get_current_errors()
                stats = model.get_segmentation_stats()

                error_logger.update(
                    {**errors, **stats},
                    split=split
                )

                # Visualise predictions
                visuals = model.get_current_visuals()

                visualizer.display_current_results(
                    visuals,
                    epoch=epoch,
                    save_result=False
                )

        # ======================================================
        # LOGGING
        # ======================================================

        for split in ['train', 'validation']:

            visualizer.plot_current_errors(
                epoch,
                error_logger.get_errors(split),
                split_name=split
            )

            visualizer.print_current_errors(
                epoch,
                error_logger.get_errors(split),
                split_name=split
            )

        error_logger.reset()

        # ======================================================
        # SAVE MODEL
        # ======================================================

        if DEBUG_ONE_PATCH:
            # Save only the final debug checkpoint
            if epoch == train_opts.n_epochs - 1:
                model.save(epoch)

        else:
            if epoch % train_opts.save_epoch_freq == 0:
                model.save(epoch)

        # ======================================================
        # UPDATE LEARNING RATE
        # ======================================================

        # Keep LR constant during the overfitting test
        if not DEBUG_ONE_PATCH:
            model.update_learning_rate()


if __name__ == '__main__':

    import argparse

    parser = argparse.ArgumentParser(
        description='CNN Seg Training Function'
    )

    parser.add_argument(
        '-c',
        '--config',
        help='training config file',
        required=True
    )

    parser.add_argument(
        '-d',
        '--debug',
        help='returns number of parameters and bp/fp runtime',
        action='store_true'
    )

    args = parser.parse_args()

    train(args)