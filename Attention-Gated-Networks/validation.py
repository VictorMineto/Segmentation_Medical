from torch.utils import data
from torch.utils.data import DataLoader

from dataio.loader import get_dataset, get_dataset_path
from dataio.transformation import get_dataset_transformation
from utils.util import json_file_to_pyobj

from models import get_model
import numpy as np
import os
from utils.metrics import dice_score, distance_metric, precision_and_recall
from utils.error_logger import StatLogger
import csv
from scipy.ndimage import binary_erosion, distance_transform_edt


def mkdirfun(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)

def hd95_voxels(gt, pred):
    gt = np.asarray(gt, dtype=bool)
    pred = np.asarray(pred, dtype=bool)

    # HD95 is undefined if either mask is empty.
    if not gt.any() or not pred.any():
        return np.nan

    # Crop to the organ region to reduce computation.
    coords = np.where(gt | pred)
    crop = tuple(slice(c.min(), c.max() + 1) for c in coords)

    gt = gt[crop]
    pred = pred[crop]

    gt_surface = gt & ~binary_erosion(gt)
    pred_surface = pred & ~binary_erosion(pred)

    dist_to_gt = distance_transform_edt(~gt_surface)
    dist_to_pred = distance_transform_edt(~pred_surface)

    distances = np.concatenate([
        dist_to_gt[pred_surface],
        dist_to_pred[gt_surface]
    ])

    return float(np.percentile(distances, 95))


def validation(json_name):
    # Load options
    json_opts = json_file_to_pyobj(json_name)
    train_opts = json_opts.training
    eval_split = 'validation'

    # Setup the NN Model
    model = get_model(json_opts.model)
    save_directory = os.path.join(
        model.save_dir,
        train_opts.arch_type,
        f'{eval_split}_full'
    )
    mkdirfun(save_directory)

    # Setup Dataset and Augmentation
    dataset_class = get_dataset(train_opts.arch_type)
    dataset_path = get_dataset_path(train_opts.arch_type, json_opts.data_path)
    dataset_transform = get_dataset_transformation(train_opts.arch_type, opts=json_opts.augmentation)
    #TEMPORARY: full volume validation
    full_transform = dataset_transform['valid']

    print("Original transforms:",
        [type(t).__name__ for t in full_transform.transforms])

    original_count = len(full_transform.transforms)

    full_transform.transforms = [
        t for t in full_transform.transforms
        if type(t).__name__ != 'SpecialCrop'
    ]

    assert len(full_transform.transforms) == original_count - 1, \
        "Expected exactly one SpecialCrop to be removed"

    print("Full-volume transforms:",
        [type(t).__name__ for t in full_transform.transforms])

    # END TEMPORARY

    # Setup Data Loader
    dataset = dataset_class(dataset_path, split=eval_split, transform=full_transform)
    data_loader = DataLoader(dataset=dataset, num_workers=0, batch_size=1, shuffle=False)

    # Visualisation Parameters
    #visualizer = Visualiser(json_opts.visualisation, save_dir=model.save_dir)

    # Setup stats logger
    stat_logger = StatLogger()
    metrics_rows = []

    # test
    for iteration, data in enumerate(data_loader, 1):
        model.set_input(data[0], data[1])
        model.test()

        print("Network in training mode?", model.net.training)

        print(f"\nValidation patient {iteration}")
        print("Input shape:", tuple(data[0].shape))
        print("Label shape:", tuple(data[1].shape))
        print("Prediction shape:", tuple(model.pred_seg.shape))

        input_arr  = np.squeeze(data[0].cpu().numpy()).astype(np.float32)
        label_arr  = np.squeeze(data[1].cpu().numpy()).astype(np.int16)
        output_arr = np.squeeze(model.pred_seg.cpu().byte().numpy()).astype(np.int16)

        confusion = np.bincount(
                label_arr.ravel().astype(np.int64) * 5
                + output_arr.ravel().astype(np.int64),
                minlength=25
            ).reshape(5, 5)
        
        print("Confusion matrix:")
        print("Rows = ground truth, columns = prediction")
        print("Classes: 0=background, 1=liver, 2=right kidney, 3=left kidney, 4=spleen")
        print(confusion)

        assert label_arr.shape == output_arr.shape, \
            f"Shape mismatch: {label_arr.shape} vs {output_arr.shape}"

        print("Ground-truth classes:", np.unique(label_arr))
        print("Predicted classes:", np.unique(output_arr))
        
        for cls, name in enumerate(
            ['background', 'liver', 'right kidney', 'left kidney', 'spleen']
        ):
            gt = label_arr == cls
            pred = output_arr == cls

            print(
                f'{name}: GT={gt.sum()}, '
                f'predicted={pred.sum()}, '
                f'overlap={np.logical_and(gt, pred).sum()}'
            )

        

        # If there is a label image - compute statistics
        dice_vals = dice_score(label_arr, output_arr, n_class=int(5))

        stat_logger.update(split=eval_split, input_dict={'dice_liver': float(dice_vals[1]),
                                                     'dice_right_kidney': float(dice_vals[2]),
                                                     'dice_left_kidney': float(dice_vals[3]),
                                                     'dice_spleen': float(dice_vals[4])
                                                    }
                                                )

        patient_metrics = {
            'patient': iteration,
            'split': eval_split
        }

        organs = {
            1: 'liver',
            2: 'right_kidney',
            3: 'left_kidney',
            4: 'spleen'
        }

        for cls, name in organs.items():
            tp = float(confusion[cls, cls])
            fp = float(confusion[:, cls].sum() - tp)
            fn = float(confusion[cls, :].sum() - tp)

            sensitivity = tp / (tp + fn) if tp + fn > 0 else np.nan
            precision = tp / (tp + fp) if tp + fp > 0 else np.nan

            hd95 = hd95_voxels(
                label_arr == cls,
                output_arr == cls
            )

            patient_metrics[f'dice_{name}'] = float(dice_vals[cls])
            patient_metrics[f'sensitivity_{name}'] = sensitivity
            patient_metrics[f'precision_{name}'] = precision
            patient_metrics[f'hd95_{name}_vox'] = hd95

        metrics_rows.append(patient_metrics)


        # Write a nifti image
        import SimpleITK as sitk
        input_img = sitk.GetImageFromArray(np.transpose(input_arr, (2, 1, 0))); input_img.SetDirection([-1,0,0,0,-1,0,0,0,1])
        label_img = sitk.GetImageFromArray(np.transpose(label_arr, (2, 1, 0))); label_img.SetDirection([-1,0,0,0,-1,0,0,0,1])
        predi_img = sitk.GetImageFromArray(np.transpose(output_arr,(2, 1, 0))); predi_img.SetDirection([-1,0,0,0,-1,0,0,0,1])

        sitk.WriteImage(input_img, os.path.join(save_directory,'{}_img.nii.gz'.format(iteration)))
        sitk.WriteImage(label_img, os.path.join(save_directory,'{}_lbl.nii.gz'.format(iteration)))
        sitk.WriteImage(predi_img, os.path.join(save_directory,'{}_pred.nii.gz'.format(iteration)))

    
    # Save detailed metrics after evaluating all patients
    if metrics_rows:
        metrics_path = os.path.join(
            save_directory,
            'metrics_per_patient.csv'
        )

        with open(metrics_path, 'w', newline='') as f:
            writer = csv.DictWriter(
                f,
                fieldnames=metrics_rows[0].keys()
            )
            writer.writeheader()
            writer.writerows(metrics_rows)

        print("Detailed metrics saved to:", metrics_path)

    # Save original Dice statistics
    stat_logger.statlogger2csv(
        split=eval_split,
        out_csv_name=os.path.join(save_directory, 'stats.csv')
    )

    for key, (mean_val, std_val) in stat_logger.get_errors(split=eval_split).items():
        print('-', key, ': \t{0:.3f}+-{1:.3f}'.format(mean_val, std_val), '-')


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='CNN Seg Validation Function')

    parser.add_argument('-c', '--config', help='testing config file', required=True)
    args = parser.parse_args()

    validation(args.config)
