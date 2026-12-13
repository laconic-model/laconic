import argparse
import ast


def get_default_params(model_name):
    # Params from paper (LINKS REMOVED DUE TO THE LIMITATIONS FROM AAAI)
    model_name = model_name.lower()
    if "vit" in model_name:
        return {"lr": 5.0e-4, "beta1": 0.9, "beta2": 0.98, "eps": 1.0e-6}
    else:
        return {"lr": 5.0e-4, "beta1": 0.9, "beta2": 0.999, "eps": 1.0e-8}


class ParseKwargs(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        kw = {}
        for value in values:
            key, value = value.split('=')
            try:
                kw[key] = ast.literal_eval(value)
            except ValueError:
                kw[key] = str(value)  # fallback to string (avoid need to escape on command line)
        setattr(namespace, self.dest, kw)


def parse_args(args):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train-data",
        type=str,
        default=None,
        help="Path to file(s) with training data. When using webdataset, multiple datasources can be combined using the `::` separator.",
    )
    parser.add_argument(
        "--train-data-upsampling-factors",
        type=str,
        default=None,
        help=(
            "When using multiple data sources with webdataset and sampling with replacement, this can be used to upsample specific data sources. "
            "Similar to --train-data, this should be a string with as many numbers as there are data sources, separated by `::` (e.g. 1::2::0.5) "
            "By default, datapoints are sampled uniformly regardless of the dataset sizes."
        )
    )
    parser.add_argument(
        "--val-data",
        type=str,
        default=None,
        help="Path to file(s) with validation data",
    )
    parser.add_argument(
        "--train-num-samples",
        type=int,
        default=None,
        help="Number of samples in dataset. Required for webdataset if not available in info file.",
    )
    parser.add_argument(
        "--val-num-samples",
        type=int,
        default=None,
        help="Number of samples in dataset. Useful for webdataset if not available in info file.",
    )
    parser.add_argument(
        "--dataset-type",
        choices=["webdataset", "csv", "synthetic", "auto", "json", "wids"],
        default="auto",
        help="Which type of dataset to process."
    )
    parser.add_argument(
        "--dataset-resampled",
        default=False,
        action="store_true",
        help="Whether to use sampling with replacement for webdataset shard selection."
    )
    parser.add_argument(
        "--csv-separator",
        type=str,
        default="\t",
        help="For csv-like datasets, which separator to use."
    )
    parser.add_argument(
        "--csv-img-key",
        type=str,
        default="filepath",
        help="For csv-like datasets, the name of the key for the image paths."
    )
    parser.add_argument(
        "--csv-caption-key",
        type=str,
        default="title",
        help="For csv-like datasets, the name of the key for the captions."
    )
    parser.add_argument(
        "--imagenet-val",
        type=str,
        default=None,
        help="Path to imagenet val set for conducting zero shot evaluation.",
    )
    parser.add_argument(
        "--imagenet-v2",
        type=str,
        default=None,
        help="Path to imagenet v2 for conducting zero shot evaluation.",
    )
    parser.add_argument(
        "--logs",
        type=str,
        default="./logs/",
        help="Where to store tensorboard logs. Use None to avoid storing logs.",
    )
    parser.add_argument(
        "--log-local",
        action="store_true",
        default=False,
        help="log files on local master, otherwise global master only.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Optional identifier for the experiment when storing logs. Otherwise use current time.",
    )
    parser.add_argument(
        "--gpt-tokenizer",
        type=bool,
        default=False,
        help="Use GPT tokenizer for text processing."
    )
    parser.add_argument(
        "--workers", type=int, default=4, help="Number of dataloader workers per GPU."
    )
    parser.add_argument(
        "--batch-size", type=int, default=64, help="Batch size per GPU."
    )
    parser.add_argument(
        "--epochs", type=int, default=32, help="Number of epochs to train for."
    )
    parser.add_argument(
        "--epochs-cooldown", type=int, default=None,
        help="When scheduler w/ cooldown used, perform cooldown from total_epochs - cooldown_epochs onwards."
    )
    parser.add_argument("--lr", type=float, default=None, help="Learning rate.")
    parser.add_argument("--beta1", type=float, default=None, help="Adam beta 1.")
    parser.add_argument("--beta2", type=float, default=None, help="Adam beta 2.")
    parser.add_argument("--eps", type=float, default=None, help="Adam epsilon.")
    parser.add_argument("--wd", type=float, default=0.2, help="Weight decay.")
    parser.add_argument(
        "--warmup", type=int, default=10000, help="Number of steps to warmup for."
    )
    parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=None,
        help="Warmup fraction of total optimizer steps; overrides --warmup when set."
    )
    parser.add_argument(
        "--use-bn-sync",
        default=False,
        action="store_true",
        help="Whether to use batch norm sync.")
    parser.add_argument(
        "--skip-scheduler",
        action="store_true",
        default=False,
        help="Use this flag to skip the learning rate decay.",
    )
    parser.add_argument(
        "--lr-scheduler",
        type=str,
        default='cosine',
        help="LR scheduler. One of: 'cosine', 'const' (constant), 'const-cooldown' (constant w/ cooldown). Default: cosine",
    )
    parser.add_argument(
        "--lr-cooldown-end", type=float, default=0.0,
        help="End learning rate for cooldown schedule. Default: 0"
    )
    parser.add_argument(
        "--lr-cooldown-power", type=float, default=1.0,
        help="Power for polynomial cooldown schedule. Default: 1.0 (linear decay)"
    )
    parser.add_argument(
        "--save-frequency", type=int, default=1, help="How often to save checkpoints."
    )
    parser.add_argument(
        "--save-most-recent",
        action="store_true",
        default=False,
        help="Always save the most recent model trained to epoch_latest.pt.",
    )
    parser.add_argument(
        "--zeroshot-frequency", type=int, default=2, help="How often to run zero shot."
    )
    parser.add_argument(
        "--val-frequency", type=int, default=1, help="How often to run evaluation with val data."
    )
    parser.add_argument(
        "--resume",
        default=None,
        type=str,
        help="path to latest checkpoint (default: none)",
    )
    parser.add_argument(
        "--precision",
        choices=["amp", "amp_bf16", "amp_bfloat16", "bf16", "fp16", "pure_bf16", "pure_fp16", "fp32"],
        default="amp",
        help="Floating point precision."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="RN50",
        help="Name of the vision backbone to use.",
    )
    parser.add_argument(
        "--pretrained",
        default='',
        type=str,
        help="Use a pretrained CLIP model weights with the specified tag or file path.",
    )
    parser.add_argument(
        "--pretrained-image",
        default=False,
        action='store_true',
        help="Load imagenet pretrained weights for image tower backbone if available.",
    )
    parser.add_argument(
        "--lock-image",
        default=False,
        action='store_true',
        help="Lock full image tower by disabling gradients.",
    )
    parser.add_argument(
        "--lock-image-unlocked-groups",
        type=int,
        default=0,
        help="Leave last n image tower layer groups unlocked.",
    )
    parser.add_argument(
        "--lock-image-freeze-bn-stats",
        default=False,
        action='store_true',
        help="Freeze BatchNorm running stats in image tower for any locked layers.",
    )
    parser.add_argument(
        '--image-mean', type=float, nargs='+', default=None, metavar='MEAN',
        help='Override default image mean value of dataset')
    parser.add_argument(
        '--image-std', type=float, nargs='+', default=None, metavar='STD',
        help='Override default image std deviation of of dataset')
    parser.add_argument(
        '--image-interpolation',
        default=None, type=str, choices=['bicubic', 'bilinear', 'random'],
        help="Override default image resize interpolation"
    )
    parser.add_argument(
        '--image-resize-mode',
        default=None, type=str, choices=['shortest', 'longest', 'squash'],
        help="Override default image resize (& crop) mode during inference"
    )
    parser.add_argument('--aug-cfg', nargs='*', default={}, action=ParseKwargs)
    parser.add_argument(
        "--grad-checkpointing",
        default=False,
        action='store_true',
        help="Enable gradient checkpointing.",
    )
    parser.add_argument(
        "--local-loss",
        default=False,
        action="store_true",
        help="calculate loss w/ local features @ global (instead of realizing full global @ global matrix)"
    )
    parser.add_argument(
        "--gather-with-grad",
        default=False,
        action="store_true",
        help="enable full distributed gradient for feature gather"
    )
    parser.add_argument(
        '--force-image-size', type=int, nargs='+', default=None,
        help='Override default image size'
    )
    parser.add_argument(
        "--force-quick-gelu",
        default=False,
        action='store_true',
        help="Force use of QuickGELU activation for non-OpenAI transformer models.",
    )
    parser.add_argument(
        "--force-patch-dropout",
        default=None,
        type=float,
        help="Override the patch dropout during training, for fine tuning with no dropout near the end as in the paper",
    )
    parser.add_argument(
        "--force-custom-text",
        default=False,
        action='store_true',
        help="Force use of CustomTextCLIP model (separate text-tower).",
    )
    parser.add_argument(
        "--torchscript",
        default=False,
        action='store_true',
        help="torch.jit.script the model, also uses jit version of OpenAI models if pretrained=='openai'",
    )
    parser.add_argument(
        "--torchcompile",
        default=False,
        action='store_true',
        help="torch.compile() the model, requires pytorch 2.0 or later.",
    )
    parser.add_argument(
        "--trace",
        default=False,
        action='store_true',
        help="torch.jit.trace the model for inference / eval only",
    )
    parser.add_argument(
        "--accum-freq", type=int, default=1, help="Update the model every --acum-freq steps."
    )
    # arguments for distributed training
    parser.add_argument(
        "--dist-url",
        default="env://",
        type=str,
        help="url used to set up distributed training",
    )
    parser.add_argument(
        "--dist-backend", default="nccl", type=str, help="distributed backend"
    )
    parser.add_argument(
        "--report-to",
        default='',
        type=str,
        help="Options are ['wandb', 'tensorboard', 'wandb,tensorboard']"
    )
    parser.add_argument(
        "--wandb-notes",
        default='',
        type=str,
        help="Notes if logging with wandb"
    )
    parser.add_argument(
        "--wandb-project-name",
        type=str,
        default='open-clip',
        help="Name of the project if logging with wandb.",
    )
    parser.add_argument(
        "--debug",
        default=False,
        action="store_true",
        help="If true, more information is logged."
    )
    parser.add_argument(
        "--copy-codebase",
        default=False,
        action="store_true",
        help="If true, we copy the entire base on the log directory, and execute from there."
    )
    parser.add_argument(
        "--horovod",
        default=False,
        action="store_true",
        help="Use horovod for distributed training."
    )
    parser.add_argument(
        "--ddp-static-graph",
        default=False,
        action='store_true',
        help="Enable static graph optimization for DDP in PyTorch >= 1.11.",
    )
    parser.add_argument(
        "--no-set-device-rank",
        default=False,
        action="store_true",
        help="Don't set device index from local rank (when CUDA_VISIBLE_DEVICES restricted to one per proc)."
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Default random seed."
    )
    parser.add_argument(
        "--grad-clip-norm", type=float, default=None, help="Gradient clip."
    )
    # bootstrap-kep
    parser.add_argument(
        "--bootstrap-kep",
        default=False,
        action='store_true',
        help=(
            "Bootstrap the visual tower from a local ViT-B-16 checkpoint specified by "
            "LACONIC_BOOTSTRAP_KEP_CHECKPOINT. This does not load an official KEP checkpoint."
        ),
    )
    # --clip-weight
    parser.add_argument(
        "--clip-weight",
        type=float,
        default=1.0,
        help="Weight assigned to clip loss.",
    )
    parser.add_argument(
        "--lock-text",
        default=False,
        action='store_true',
        help="Lock full text tower by disabling gradients.",
    )
    parser.add_argument(
        "--lock-text-unlocked-layers",
        type=int,
        default=0,
        help="Leave last n text tower layer groups unlocked.",
    )
    parser.add_argument(
        "--lock-text-freeze-layer-norm",
        default=False,
        action='store_true',
        help="Freeze LayerNorm running stats in text tower for any locked layers.",
    )
    parser.add_argument(
        "--log-every-n-steps",
        type=int,
        default=100,
        help="Log every n steps to tensorboard/console/wandb.",
    )
    parser.add_argument(
        "--coca-caption-loss-weight",
        type=float,
        default=2.0,
        help="Weight assigned to caption loss in CoCa."
    )
    parser.add_argument(
        "--coca-contrastive-loss-weight",
        type=float,
        default=1.0,
        help="Weight assigned to contrastive loss when training CoCa."
    )
    parser.add_argument(
        "--remote-sync",
        type=str,
        default=None,
        help="Optinoally sync with a remote path specified by this arg",
    )
    parser.add_argument(
        "--remote-sync-frequency",
        type=int,
        default=300,
        help="How frequently to sync to a remote directly if --remote-sync is not None.",
    )
    parser.add_argument(
        "--remote-sync-protocol",
        choices=["s3", "fsspec"],
        default="s3",
        help="How to do the remote sync backup if --remote-sync is not None.",
    )
    parser.add_argument(
        "--delete-previous-checkpoint",
        default=False,
        action="store_true",
        help="If true, delete previous checkpoint after storing a new one."
    )
    parser.add_argument(
        "--distill-model",
        default=None,
        help='Which model arch to distill from, if any.'
    )
    parser.add_argument(
        "--distill-pretrained",
        default=None,
        help='Which pre-trained weights to distill from, if any.'
    )
    parser.add_argument(
        "--use-bnb-linear",
        default=None,
        help='Replace the network linear layers from the bitsandbytes library. '
        'Allows int8 training/inference, etc.'
    )
    parser.add_argument(
        "--siglip",
        default=False,
        action="store_true",
        help='Use SigLip (sigmoid) loss.'
    )
    # LACONIC parameters: control whether to use laconic, k value, image dataset path, topk h5 file path, and image prefix folder
    parser.add_argument(
        "--laconic",
        default=False,
        action="store_true",
        help="Use LACONIC method for training."
    )
    parser.add_argument(
        "--laconic-image-manifest",
        "--laconic-image-csv",
        dest="laconic_image_csv",
        default=None,
        type=str,
        help="Unlabeled CSV, Arrow IPC file, or Arrow shard specification."
    )
    parser.add_argument(
        "--laconic-topk-h5",
        default=None,
        type=str,
        help="Path to the top k h5 file. Must be provided together with --laconic."
    )
    parser.add_argument(
        "--laconic-image-prefix",
        default=None,
        type=str,
        help="Path to the image prefix. Must be provided together with --laconic."
    )
    parser.add_argument(
        "--laconic-with-caption",
        default=False,
        action="store_true",
        help="Use LACONIC with generated caption."
    )
    # laconic_grad controls whether to use the gradient of the image features interpolated
    parser.add_argument(
        "--laconic-grad",
        default=False,
        action="store_true",
        help="Use LACONIC with gradient when interpolating features."
    )
    parser.add_argument(
        "--laconic-gl",
        default=False,
        action="store_true",
        help="Use LACONIC with both global and local interploation. use it with --laconic-stuff and --laconic-grad."
    )
    parser.add_argument(
        "--laconic-stuff",
        default=False,
        action="store_true",
        help="Just stack topk captions together, but not to use interpolation."
    )
    parser.add_argument(
        "--laconic-global-prob",
        default=0.5,
        type=float,
        help="Probability of using global interpolation. Local interpolation is used by 1 - global_prob."
    )
    parser.add_argument(
        "--laconic-weighted",
        default=False,
        action="store_true",
        help="Use LACONIC with weighted interpolation, must be provided with --laconic-weight-file."
    )
    parser.add_argument(
        "--laconic-weight-file",
        default=None,
        type=str,
        help="Path to the weight file for LACONIC."
    )
    parser.add_argument(
        "--forbid-img-ids-list",
        default=None,
        type=str,
        help="Path to the forbid img ids list file."
    )
    parser.add_argument(
        "--random-select-top-k",
        type=int,
        default=None,
        help="Randomly select laconic_k from select_top_k images for training."
    )
    parser.add_argument(
        "--surrogate-captions",
        default=False,
        action="store_true",
        help="Use surrogate captions for training. Surrogate captions is all the random-select-top-k captions permuted and then concatenated by \\n."
    )
    parser.add_argument(
        "--model-interpolation",
        action="store_true",
        help="Use model interpolation for training. Must be specified with --rom-chkp-path and --assist-feature-h5."
    )
    parser.add_argument(
        "--rom-chkp-path",
        default=None,
        type=str,
        help="Path to the ROM checkpoint file."
    )
    parser.add_argument(
        "--assist-feature-h5",
        default=None,
        type=str,
        help="Path to the assist feature h5 file."
    )
    parser.add_argument(
        "--assist-feature-h5-image-text-pairs",
        default=None,
        type=str,
        help="Path to the assist feature h5 image text pairs file."
    )
    parser.add_argument(
        "--embed-dim",
        default=512,
        type=int,
        help="The embed dim of the model to be trained. if you specified --model-interpolation, you must pass this."
    )
    parser.add_argument(
        "--assist-dim",
        default=1536,
        type=int,
        help="The assist dim of the model to be trained. if you specified --model-interpolation, you must pass this."
    )
    parser.add_argument(
        "--model-encode-layer",
        default=6,
        type=int,
        help="The number of encode layers of the model to be trained. if you specified --model-interpolation, you must pass this."
    )
    parser.add_argument(
        "--model-cross-attn-layer",
        default=2,
        type=int,
        help="The number of cross attention layers of the model to be trained. if you specified --model-interpolation, you must pass this."
    )
    parser.add_argument(
        "--laconic-gess",
        default=False,
        action="store_true",
        help="Use LACONIC-GESS method for training."
    )
    parser.add_argument(
        "--laconic-gess-ub",
        default=False,
        action="store_true",
        help="Use unbalanced LACONIC-GESS method for training."
    )
    parser.add_argument(
        "--laconic-caption-neighbors",
        default=32,
        type=int,
        help="Number of ranked anchor captions concatenated for every unlabeled image."
    )
    parser.add_argument(
        "--laconic-hrg-k",
        default=5,
        type=int,
        help="Number of self-excluding directed HRG neighbours."
    )
    parser.add_argument(
        "--laconic-tau",
        default=0.8,
        type=float,
        help="Fraction of absolute spectral mass retained by CRS."
    )
    parser.add_argument(
        "--laconic-lambda",
        default=1.0,
        type=float,
        help="Weight applied to the sum of image and text entropic GW terms."
    )
    parser.add_argument(
        "--laconic-gw-epsilon",
        default=0.05,
        type=float,
        help="Entropic regularization used by the POT Gromov-Wasserstein solver."
    )
    parser.add_argument(
        "--laconic-gw-iterations",
        default=5,
        type=int,
        help="Projected GW/Sinkhorn iteration budget."
    )
    parser.add_argument(
        "--no-pin-memory",
        default=False,
        action="store_true",
        help="Do not pin memory for training."
    )
    parser.add_argument(
        "--parquet",
        action="store_true",
        help="Use parquet file for training. (unused)"
    )
    parser.add_argument(
        "--image-parquet",
        default="img.df.arrows",
        type=str,
        help="Path to the image path parquet file."
    )
    parser.add_argument(
        "--topk-parquet",
        default="topk.arrows",
        type=str,
        help="Path to the topk indices parquet file."
    )
    parser.add_argument(
        "--assist-parquet",
        default="assist.arrows",
        type=str,
        help="Path to the assist features parquet file."
    )
    args = parser.parse_args(args)

    # If some params are not passed, we use the default values based on model name.
    default_params = get_default_params(args.model)
    for name, val in default_params.items():
        if getattr(args, name) is None:
            setattr(args, name, val)

    if args.laconic_weight_file is not None:
        args.laconic_weighted = True

    if args.laconic_gess or args.laconic_gess_ub:
        args.laconic = True
    if args.warmup_ratio is not None and not 0.0 <= args.warmup_ratio < 1.0:
        parser.error("--warmup-ratio must lie in [0, 1)")
    if args.laconic:
        required = {
            "--laconic-image-manifest": args.laconic_image_csv,
            "--laconic-topk-h5": args.laconic_topk_h5,
            "--assist-feature-h5": args.assist_feature_h5,
            "--assist-feature-h5-image-text-pairs": args.assist_feature_h5_image_text_pairs,
        }
        missing = [name for name, value in required.items() if not value]
        if missing:
            parser.error("LACONIC requires " + ", ".join(missing))
        if args.local_loss:
            parser.error("LACONIC requires the complete global batch; do not use --local-loss")

    return args
