#  Copyright Université de Rouen Normandie (1), INSA Rouen (2),
#  tutelles du laboratoire LITIS (1 et 2)
#  contributors :
#  - Denis Coquenet
#
#  This software is a computer program written in Python whose purpose is 
#  to automatically recognize text from text-block images following a single-column layout.
#
#  This software is governed by the CeCILL-C license under French law and
#  abiding by the rules of distribution of free software.  You can  use,
#  modify and/ or redistribute the software under the terms of the CeCILL-C
#  license as circulated by CEA, CNRS and INRIA at the following URL
#  "http://www.cecill.info".
#
#  As a counterpart to the access to the source code and  rights to copy,
#  modify and redistribute granted by the license, users are provided only
#  with a limited warranty  and the software's author,  the holder of the
#  economic rights,  and the successive licensors  have only  limited
#  liability.
#
#  In this respect, the user's attention is drawn to the risks associated
#  with loading,  using,  modifying and/or developing or reproducing the
#  software by the user in light of its specific status of free software,
#  that may mean  that it is complicated to manipulate,  and  that  also
#  therefore means  that it is reserved for developers  and  experienced
#  professionals having in-depth computer knowledge. Users are therefore
#  encouraged to load and test the software's suitability as regards their
#  requirements in conditions enabling the security of their systems and/or
#  data to be ensured and,  more generally, to use and operate it in the
#  same conditions as regards security.
#
#  The fact that you are presently reading this means that you have had
#  knowledge of the CeCILL-C license and that you accept its terms.

import sys
sys.path.insert(0, '../../..')
from torch.optim import Adam
from OCR.document_OCR.v_attention.trainer_pg_va import Manager
from OCR.document_OCR.v_attention.models_pg_va import VerticalAttention, LineDecoderCTC
from basic.models import FCN_Encoder
from basic.generic_dataset_manager import OCRDataset
import torch
import torch.multiprocessing as mp
from glob import glob
import argparse
import os
import time
import numpy as np
from basic.presets import LINE_PRESETS, PARAGRAPH_RECIPE, apply_preset


def bench(model, dataset_name, device, nb_timed, set_name="test", nb_warmup=10):
    """
    Reads the paragraphs of a set one at a time and writes results/bench_<device>_<precision>.txt: time per
    paragraph (the first nb_warmup paragraphs are not timed, data loading is not included) and peak GPU memory.
    """
    custom_name = "{}-{}".format(dataset_name, set_name)
    model.dataset.generate_test_loader(custom_name, [(dataset_name, set_name), ])
    for m in model.models.values():
        m.eval()
    on_gpu = device == "gpu" and torch.cuda.is_available()
    times = list()
    with torch.no_grad():
        for i, batch_data in enumerate(model.dataset.test_loaders[custom_name]):
            if i == nb_warmup and on_gpu:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            model.evaluate_batch(batch_data, ["cer", "wer"])
            if on_gpu:
                torch.cuda.synchronize()
            if i >= nb_warmup:
                times.append(time.perf_counter() - start)
            if nb_timed and len(times) >= nb_timed:
                break
    peak = torch.cuda.max_memory_allocated() / 2 ** 20 if on_gpu else float("nan")
    nb_params = sum(p.numel() for m in model.models.values() for p in m.parameters())
    hardware = torch.cuda.get_device_name(0) if on_gpu else "CPU, {} threads".format(torch.get_num_threads())
    precision = "amp" if model.params["training_params"]["use_amp"] else "fp32"
    line = "{}: {} paragraphs timed, {:.1f} ms per paragraph (median {:.1f} ms, 10% {:.1f} ms, 90% {:.1f} ms), " \
           "peak GPU memory {:.0f} MB, {} parameters, {}, {}".format(
               custom_name, len(times), 1000 * np.mean(times), 1000 * np.median(times),
               1000 * np.percentile(times, 10), 1000 * np.percentile(times, 90), peak, nb_params, hardware, precision)
    print(line, flush=True)
    with open(os.path.join(model.paths["results"], "bench_{}_{}.txt".format(device, precision)), "w") as f:
        f.write(line + "\n")


def train_and_test(rank, params):
    params["training_params"]["ddp_rank"] = rank
    model = Manager(params)
    if params["training_params"].get("eval_only", False):
        if model.latest_epoch < 0:
            raise SystemExit("no checkpoint in {}".format(model.paths["checkpoints"]))
    else:
        # Model trains until max_time_training or max_nb_epochs is reached
        model.train()

    # load weights giving best CER on valid set
    model.params["training_params"]["load_epoch"] = "best"
    model.load_model()

    if params["training_params"].get("bench"):
        for dataset_name in params["dataset_params"]["datasets"].keys():
            bench(model, dataset_name, params["training_params"]["bench"], params["training_params"]["bench_n"])
        return

    # compute metrics on train, valid and test sets (in eval conditions)
    metrics = ["cer", "wer", "diff_len", "time", "worst_cer"]
    if params["training_params"].get("save_lines"):
        metrics.append("pred")
    for dataset_name in params["dataset_params"]["datasets"].keys():
        for set_name in ["test", "valid", "train"]:
            model.predict("{}-{}".format(dataset_name, set_name), [(dataset_name, set_name), ], metrics, output=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", default="van", choices=["van", "zipvan"])
    parser.add_argument("--line_preset", default="L6", choices=list(LINE_PRESETS.keys()),
                        help="zipvan: line-level preset the encoder comes from")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--line_folder", default=None, help="zipvan: line-level output folder, default <line_preset>_seed<seed>")
    parser.add_argument("--output_folder", default=None, help="zipvan: default P_<line_preset>_seed<seed>")
    parser.add_argument("--eval_only", action="store_true", help="evaluate the best checkpoint of the output folder")
    parser.add_argument("--max_epochs", type=int, default=None, help="number of epochs, overrides the preset")
    parser.add_argument("--save_lines", action="store_true",
                        help="write the ground-truth and predicted lines of each paragraph to results/lines_*.json")
    parser.add_argument("--bench", default=None, choices=["gpu", "cpu"],
                        help="time the best checkpoint on the test paragraphs, one at a time")
    parser.add_argument("--bench_n", type=int, default=0, help="number of timed paragraphs, 0 for all")
    parser.add_argument("--no_amp", action="store_true", help="run in fp32 even if the preset uses mixed precision")
    parser.add_argument("--resume", action="store_true",
                        help="continue from the last checkpoint of the output folder instead of the best one")
    args = parser.parse_args()
    if args.bench is not None:
        args.eval_only = True

    if args.preset == "zipvan":
        seed = PARAGRAPH_RECIPE["manual_seed"] if args.seed is None else args.seed
        line_folder = args.line_folder or "{}_seed{}".format(args.line_preset, seed)
    else:
        line_folder = args.line_folder or "fcn_iam_line"

    dataset_name = "IAM"  # ["RIMES", "IAM", "READ_2016"]

    # encoder and decoder are initialized from a line-level run (main_line_ctc.py)
    line_checkpoint = glob("../../line_OCR/ctc/outputs/{}/checkpoints/best_*.pt".format(line_folder))
    if len(line_checkpoint) != 1 and not args.eval_only:
        raise SystemExit("expected one line-level best_*.pt checkpoint, found {}".format(line_checkpoint))
    line_checkpoint = line_checkpoint or [None]

    params = {
        "dataset_params": {
            "datasets": {
                dataset_name: "../../../Datasets/formatted/{}_paragraph".format(dataset_name),
            },
            "train": {
                "name": "{}-train".format(dataset_name),
                "datasets": [dataset_name, ],
            },
            "valid": {
                "{}-valid".format(dataset_name): [dataset_name, ],
            },
            "dataset_class": OCRDataset,
            "config": {
                "width_divisor": 8,  # Image width will be divided by 8
                "height_divisor": 32,  # Image height will be divided by 32
                "padding_value": 0,  # Image padding value
                "padding_token": None,  # Label padding value (None: default value is chosen)
                "charset_mode": "CTC",  # add blank label
                "constraints": ["padding", "CTC_va"],  # Padding for models constraints and CTC requirements
                "padding": {
                    "min_height": 480,  # to handle model requirements (AdaptivePooling)
                    "min_width": 800,  # to handle model requirements (AdaptivePooling)
                },
                "preprocessings": [
                    {
                        "type": "dpi",  # modify image resolution
                        "source": 300,  # from 300 dpi
                        "target": 150,  # to 150 dpi
                    },
                    {
                        "type": "to_RGB",
                        # if grayscale image, produce RGB one (3 channels with same value) otherwise do nothing
                    },
                ],
                # Augmentation techniques to use at training time
                "augmentation": {
                    "dpi": {
                        "proba": 0.2,
                        "min_factor": 0.75,
                        "max_factor": 1,
                    },
                    "perspective": {
                        "proba": 0.2,
                        "min_factor": 0,
                        "max_factor": 0.3,
                    },
                    "elastic_distortion": {
                        "proba": 0.2,
                        "max_magnitude": 20,
                        "max_kernel": 3,
                    },
                    "random_transform": {
                        "proba": 0.2,
                        "max_val": 125,
                    },
                    "dilation_erosion": {
                        "proba": 0.2,
                        "min_kernel": 1,
                        "max_kernel": 3,
                        "iterations": 1,
                    },
                    "brightness": {
                        "proba": 0.2,
                        "min_factor": 0.01,
                        "max_factor": 1,
                    },
                    "contrast": {
                        "proba": 0.2,
                        "min_factor": 0.01,
                        "max_factor": 1,
                    },
                    "sign_flipping": {
                        "proba": 0.2,
                    },
                },
            }
        },

        "model_params": {
            # Model classes to use for each module
            "models": {
                "encoder": FCN_Encoder,
                "attention": VerticalAttention,
                "decoder": LineDecoderCTC,
            },
            "transfer_learning": {
                # model_name: [state_dict_name, checkpoint_path, learnable, strict]
                "encoder": ["encoder", line_checkpoint[0], True, True],
                "decoder": ["decoder", line_checkpoint[0], True, True],
            },
            "input_channels": 3,  # 3 for RGB images, 1 for grayscale images

            # dropout probability for standard dropout (half dropout probability is taken for spatial dropout)
            "dropout": 0.5,  # dropout for encoder module
            "dec_dropout": 0.5,  # dropout for decoder module
            "att_dropout": 0,  # dropout for attention module

            "features_size": 256,  # encoder output features maps
            "att_fc_size": 256,  # number of channels for attention sum computation

            "use_location": True,  # use previous attention weights in attention module
            "use_coverage_vector": True,  # use coverage vector in attention module
            "coverage_mode": "clamp",  # mode to use for the coverage vector

            "emb_max_features_width": 250,  # maximum feature width (for use_abs_position)
            "emb_max_features_height": 100,  # maximum feature height (for use_abs_position)

            "use_hidden": True,  # use decoder hidden state in attention (and thus LSTM in decoder)
            "hidden_size": 256,  # number of cells for LSTM decoder hidden state
            "nb_layers_decoder": 1,  # number of layers for LSTM decoder

            "min_height_feat": 15,  # min height for attention module (AdaptivePooling)
            "min_width_feat": 100,  # min width for attention module (AdaptivePooling)
        },

        "training_params": {
            "output_folder": "van_iam_paragraph_learned_stop",  # folder names for logs and weigths
            "max_nb_epochs": 5000,  # max number of epochs for the training
            "completed_epochs" : None,
            "max_training_time": 3600 * 24 * 7,  # max training time limit (in seconds)
            "load_epoch": "best",  # ["best", "last"], to load weights from best epoch or last trained epoch
            "interval_save_weights": None,  # None: keep best and last only
            "batch_size": 8,  # mini-batch size per GPU
            "use_ddp": False,  # Use DistributedDataParallel
            "ddp_port": "10000",  # Port for Distributed Data Parallel communications
            "use_amp": True,  # Enable mixed precision with torch.amp
            "manual_seed": 2222,
            "nb_gpu": torch.cuda.device_count(),
            "optimizer": {
                "class": Adam,
                "args": {
                    "lr": 0.0001,
                    "amsgrad": False,
                }
            },
            "total_runtime_hours": None,
            "average_runtime_per_epoch": None,
            "peak_gpu_allocated_gb": None,
            "peak_gpu_reserved_gb": None,
            "eval_on_valid": True,  # Whether to eval and logs metrics on validation set during training or not
            "eval_on_valid_interval": 2,  # Interval (in epochs) to evaluate during training
            "focus_metric": "cer",  # Metrics to focus on to determine best epoch
            "expected_metric_value": "low",  # ["high", "low"] What is best for the focus metric value
            "set_name_focus_metric": "{}-valid".format(dataset_name),
            "train_metrics": ["loss_ctc", "cer", "wer"],  # Metrics name for training
            "eval_metrics": ["cer", "wer", "diff_len"],  # Metrics name for evaluation on validation set during training
            "force_cpu": False,  # True for debug purposes to run on cpu only
            "max_pred_lines": 30,  # Maximum number of line predictions at evaluation time
            "stop_mode": "learned",  # ["fixed", "early", "learned"]

        },

    }

    if args.preset == "zipvan":
        apply_preset(params, LINE_PRESETS[args.line_preset][0], PARAGRAPH_RECIPE)
        params["training_params"]["output_folder"] = "P_{}_seed{}".format(args.line_preset, seed)
    if args.output_folder:
        params["training_params"]["output_folder"] = args.output_folder
    if args.seed is not None:
        params["training_params"]["manual_seed"] = args.seed
    if args.eval_only:
        params["model_params"]["transfer_learning"] = None
    if args.max_epochs:
        params["training_params"]["max_nb_epochs"] = args.max_epochs
    if args.resume:
        params["training_params"]["load_epoch"] = "last"

    params["training_params"]["eval_only"] = args.eval_only
    params["training_params"]["save_lines"] = args.save_lines
    params["training_params"]["bench"] = args.bench
    params["training_params"]["bench_n"] = args.bench_n
    if args.bench is not None:
        # one paragraph at a time, as a deployed model reads them
        params["training_params"]["batch_size"] = 1
        params["training_params"]["force_cpu"] = args.bench == "cpu"
    if args.no_amp:
        params["training_params"]["use_amp"] = False

    if params["training_params"]["stop_mode"] == "learned":
        params["training_params"]["train_metrics"].append("loss_ce")
    params["model_params"]["stop_mode"] = params["training_params"]["stop_mode"]

    if params["training_params"]["use_ddp"] and not params["training_params"]["force_cpu"]:
        mp.spawn(train_and_test, args=(params,), nprocs=params["training_params"]["nb_gpu"])
    else:
        train_and_test(0, params)
