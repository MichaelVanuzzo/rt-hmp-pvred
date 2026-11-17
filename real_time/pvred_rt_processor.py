# processor for the pvred model.

import numpy as np
from typing import Optional
from ....base_processor import BaseProcessor

import os
import yaml
import argparse
import torch
from ..model.seq2seq import EncodeDecodeModel
from hmp_utils import BodyModelType


class PvredProcessor(BaseProcessor):
    """Real-time processor wrapper for the PVRED human motion prediction model."""

    def __init__(
        self,
        config_file_path: str,
    ) -> None:
        """
        Initialize PVRED Processor.

        Args:
            config_file_path: Path to YAML configuration file.
        """

        # Enable CUDA optimizations for better performance
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        # Load the config file
        with open(config_file_path, "r") as f:
            yaml_args = yaml.safe_load(f)

        # Parse the arguments
        args = argparse.Namespace(**yaml_args)

        if args.dataset == "h36m":
            args.num_joint = args.num_joint_h36m
            self.body_model_type = "h36m"
        elif args.dataset == "amass":
            args.num_joint = args.num_joint_amass
            self.body_model_type = "smpl"
        else:
            raise NotImplementedError(f"Invalid dataset: {args.dataset}")

        # Save the arguments
        self.args = args

        # Create the model
        self.model = EncodeDecodeModel(
            3 * args.num_joint,
            args.hid_size,
            args.num_layer,
            args.rnn_unit,
            args.out_dropout,
            args.std_mask,
            args.learning_rate,
            args.step_size,
            args.gamma,
            args.source_seq_len,
            args.target_seq_len,
            residual=args.residual,
            cuda=(not args.cpu),
            veloc=args.veloc,
            loss_type=args.loss_type,
            pos_embed=args.pos_embed,
            pos_embed_dim=args.pos_embed_dim,
        )

        # Load the checkpoint
        self.args.checkpoint = os.path.expanduser(os.path.join(self.args.checkpoint_dir, self.args.checkpoint_file))
        if not os.path.exists(self.args.checkpoint):
            raise FileNotFoundError(f"Checkpoint file not found: {self.args.checkpoint}")
        checkpoint = torch.load(self.args.checkpoint, weights_only=False)
        self.model.load(checkpoint)

        # Set model to evaluation mode
        self.model.model.eval()

        # NOTE: torch.compile is NOT applied to PVRED.
        # PVRED uses an autoregressive GRU decoder with a Python for-loop,
        # which causes hangs with torch.compile (especially mode="reduce-overhead").
        # cuDNN already optimizes GRU/LSTM kernels internally.

    def process(
        self,
        rots: np.ndarray,
        trans: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """Run PVRED forward inference on an input joint-rotation sequence."""

        # check number of input frames
        if rots.shape[0] != self.args.source_seq_len:
            raise ValueError(f"The number of input frames ({rots.shape[0]}) does not match the value in the config file ({self.args.source_seq_len}).")

        # Create the target, it is necessary for the pvred model, but the actual content is not used
        target = np.zeros((self.args.target_seq_len + 1, self.args.num_joint, 3))

        # Move the last frame of rots to the beginning of the target
        target[0] = rots[-1]
        rots = rots[:-1]

        with torch.no_grad():
            # Convert to contiguous float32 torch tensors and reshape to (frame, 1, num_joint * 3)
            rots_torch = torch.from_numpy(rots.reshape(self.args.source_seq_len - 1, 1, self.args.num_joint * 3).copy()).float()
            target_torch = torch.from_numpy(target.reshape(self.args.target_seq_len + 1, 1, self.args.num_joint * 3).copy()).float()

            # use GPU if requested
            if not self.args.cpu:
                rots_torch = rots_torch.cuda()
                target_torch = target_torch.cuda()

            # Use the model
            predicted_rots: torch.Tensor = self.model.eval(rots_torch, target_torch)

            # reshape to (frame, num_joints, 3)
            predicted_rots = predicted_rots.reshape(self.args.target_seq_len, self.args.num_joint, 3).cpu().numpy()

        return predicted_rots, None

    def get_model_frames(self) -> tuple[int, int]:
        return self.args.source_seq_len, self.args.target_seq_len

    def get_framerate(self) -> int:
        return self.args.framerate

    def get_body_model_type(self) -> BodyModelType:
        if self.body_model_type == "h36m":
            return BodyModelType.H36M
        elif self.body_model_type == "smpl":
            return BodyModelType.SMPL
        else:
            raise NotImplementedError(f"Invalid body model type: {self.body_model_type}")

    def forward_kinematic_in_process(self) -> bool:
        return False
