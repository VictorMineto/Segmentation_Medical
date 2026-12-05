import numpy
import torch
import random
from torch.utils.data import DataLoader
from tqdm import tqdm


from dataio.loader import get_dataset, get_dataset_path
from dataio.transformation import get_dataset_transformation
from utils.util import json_file_to_pyobj
from utils.visualiser import Visualiser
from utils.error_logger import ErrorLogger

from models import get_model

NUM_CLASSES = 5
DIAGNOSTIC_EVERY = 10  # Log class distributions every 10 epochs

def as_label_map(labels):
    """Return labels as [batch, x, y, z] on CPU."""
    labels = labels.detach().cpu().long()
    if labels.ndim == 5 and labels.shape[1] == 1:
        labels = labels[:, 0]
    if labels.ndim != 4:
        raise ValueError(f"Unexpected label shape: {tuple(labels.shape)}")
    if labels.min().item() < 0 or labels.max().item() >= NUM_CLASSES:
        raise ValueError(f"Unexpected label values: {torch.unique(labels).tolist()}")
    return labels


def add_counts(label_maps, totals, cases_present):
    for label in label_maps:
        counts = torch.bincount(label.reshape(-1), minlength=NUM_CLASSES)
        totals += counts
        cases_present += (counts > 0).long()


def get_predicted_labels(model, targets):
    """Use already-computed predictions; do not run a second forward pass."""
    prediction = getattr(model, 'prediction', None)
    if not isinstance(prediction, torch.Tensor):
        return None
    if prediction.ndim == targets.ndim + 1 and prediction.shape[1] == NUM_CLASSES:
        prediction = prediction.argmax(dim=1)
    elif prediction.ndim == targets.ndim + 1 and prediction.shape[1] == 1:
        prediction = prediction[:, 0]
    elif prediction.ndim != targets.ndim:
        return None
    prediction = prediction.detach().cpu().long()
    return prediction if prediction.shape == targets.shape else None


def print_distribution(name, totals, cases_present, sample_count):
    voxel_total = int(totals.sum().item())
    print(f"\n[{name}] {sample_count} patches, total voxels: {voxel_total}")
    for cls in range(NUM_CLASSES):
        fraction = 100 * totals[cls].item() / max(voxel_total, 1)
        print(f"  Class_{cls}: {fraction:6.2f}% of voxels; "
              f"present in {cases_present[cls].item()}/{sample_count} patches")

def train(arguments):

    # Seed before model initialization, data loading, and augmentation.
    random.seed(arguments.seed)
    numpy.random.seed(arguments.seed)
    torch.manual_seed(arguments.seed)
    print("Random seed:", arguments.seed)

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
    ds_path  = get_dataset_path(arch_type, json_opts.data_path)
    ds_transform = get_dataset_transformation(arch_type, opts=json_opts.augmentation)

    # Setup the NN Model
    model = get_model(json_opts.model)
    if network_debug:
        print('# of pars: ', model.get_number_parameters())
        print('fp time: {0:.3f} sec\tbp time: {1:.3f} sec per sample'.format(*model.get_fp_bp_time()))
        exit()

    # Setup Data Loader
    train_dataset = ds_class(ds_path, split='train',      transform=ds_transform['train'], preload_data=train_opts.preloadData)
    valid_dataset = ds_class(ds_path, split='validation', transform=ds_transform['valid'], preload_data=train_opts.preloadData)
    test_dataset  = ds_class(ds_path, split='test',       transform=ds_transform['valid'], preload_data=train_opts.preloadData)
    shuffle_generator = torch.Generator().manual_seed(arguments.seed)
    train_loader = DataLoader(dataset=train_dataset, num_workers=0, batch_size=train_opts.batchSize, shuffle=True, generator=shuffle_generator)
    valid_loader = DataLoader(dataset=valid_dataset, num_workers=0, batch_size=train_opts.batchSize, shuffle=False)
    test_loader  = DataLoader(dataset=test_dataset,  num_workers=0, batch_size=train_opts.batchSize, shuffle=False)

    print('Training samples:', len(train_dataset))
    print('Validation samples:', len(valid_dataset))
    print('Loss criterion:', getattr(json_opts.model, 'criterion', '(not specified)'))
    print('Configured LR:', getattr(json_opts.model, 'lr_rate', '(not specified)'))
    print('LR policy:', train_opts.lr_policy)
    print('LR decay interval:', getattr(train_opts, 'lr_decay_iters', '(not specified)'))

    # Visualisation Parameters
    visualizer = Visualiser(json_opts.visualisation, save_dir=model.save_dir)
    error_logger = ErrorLogger()
    model.set_scheduler(train_opts)

    optimizer = getattr(model, 'optimizer_S', None)
    if optimizer is not None:
        print('Actual optimizer:', type(optimizer).__name__)
        print('Actual starting LR:', [pg['lr'] for pg in optimizer.param_groups])
    else:
        print('Could not inspect optimizer_S; check scheduler log.')

    # Training Function
    
    for epoch in range(model.which_epoch, train_opts.n_epochs):
        print('(epoch: %d, total # iters: %d)' % (epoch, len(train_loader)))

        #Diagnostic
        diagnose = (epoch == model.which_epoch or
                    (epoch + 1) % DIAGNOSTIC_EVERY == 0 or
                    epoch == train_opts.n_epochs - 1)
        
        train_counts = torch.zeros(NUM_CLASSES, dtype=torch.long)
        train_present = torch.zeros(NUM_CLASSES, dtype=torch.long)

        # Training Iterations
        for epoch_iter, (images, labels) in tqdm(enumerate(train_loader, 1), total=len(train_loader)):

            if diagnose:
                if epoch_iter == 1:
                    print('Training batch shape:', tuple(images.shape),
                          'label shape:', tuple(labels.shape))
                add_counts(as_label_map(labels), train_counts, train_present)

            # Make a training update
            model.set_input(images, labels)
            model.optimize_parameters()
            #model.optimize_parameters_accumulate_grd(epoch_iter)

            # Error visualisation
            errors = model.get_current_errors()
            error_logger.update(errors, split='train')

        valid_counts = torch.zeros(NUM_CLASSES, dtype=torch.long)
        valid_present = torch.zeros(NUM_CLASSES, dtype=torch.long)
        pred_counts = torch.zeros(NUM_CLASSES, dtype=torch.long)
        intersections = torch.zeros(NUM_CLASSES, dtype=torch.long)
        have_predictions = True

        # Validation and Testing Iterations
        for loader, split in [(valid_loader, 'validation')]:
            for epoch_iter, (images, labels) in tqdm(enumerate(loader, 1), total=len(loader)):

                # check validation shapes
                if diagnose and epoch_iter == 1:
                    print('Validation batch shape:', tuple(images.shape),
                          'label shape:', tuple(labels.shape))
            
                #forward pass with the model
                model.set_input(images, labels)
                model.validate()

                # Error visualisation
                errors = model.get_current_errors()
                stats = model.get_segmentation_stats()
                error_logger.update({**errors, **stats}, split='validation')

                # prediction visualisation
                visuals = model.get_current_visuals()
                visualizer.display_current_results(
                    visuals, epoch=epoch, save_result=False
                )

                # Diagnostic: compute class distributions and Dice scores
                if diagnose:
                    target = as_label_map(labels)

                    # Count ground truth voxels per class and how many patches contain each class
                    add_counts(target, valid_counts, valid_present)
                    predicted = get_predicted_labels(model, target)
                    if predicted is None:
                        have_predictions = False
                    else:
                        for cls in range(NUM_CLASSES):
                            pred_counts[cls] += (predicted == cls).sum().item()
                            intersections[cls] += (
                                (predicted == cls) & (target == cls)
                            ).sum().item()

        # Diagnostic: print class distributions and Dice scores
        if diagnose:
            print_distribution('Train patches (augmented)', train_counts,
                                    train_present, len(train_dataset))
            print_distribution('Validation center crops', valid_counts,
                                    valid_present, len(valid_dataset))
                
            if have_predictions:
                print('\n[Validation predictions]')
                for cls in range(NUM_CLASSES):
                    gt_n = valid_counts[cls].item()
                    pr_n = pred_counts[cls].item()
                    overlap = intersections[cls].item()
                    dice = (2 * overlap / (gt_n + pr_n)
                            if gt_n + pr_n else float('nan'))
                    print(f'  Class_{cls}: GT={gt_n}, predicted={pr_n}, '
                          f'overlap={overlap}, pooled Dice={dice:.3f}')
                else:
                    print('Prediction counts not available through model.prediction; '
                          'existing repository Dice logging is unchanged.')

        # Update the plots
        for split in ['train', 'validation']:
            visualizer.plot_current_errors(epoch, error_logger.get_errors(split), split_name=split)
            visualizer.print_current_errors(epoch, error_logger.get_errors(split), split_name=split)
        error_logger.reset()

        # Save the model parameters
        if epoch % train_opts.save_epoch_freq == 0:
            model.save(epoch)

        # Update the model learning rate
        model.update_learning_rate()
        if optimizer is not None and diagnose:
            print('Actual LR after scheduler:',
                  [pg['lr'] for pg in optimizer.param_groups])


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='CNN Seg Training Function')

    parser.add_argument('-c', '--config',  help='training config file', required=True)
    parser.add_argument('-d', '--debug',   help='returns number of parameters and bp/fp runtime', action='store_true')
    parser.add_argument('--seed', type=int, default=42,
                        help='seed for Python, NumPy and PyTorch')
    args = parser.parse_args()
    train(args)
