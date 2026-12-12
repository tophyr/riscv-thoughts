#!/usr/bin/env python3
"""Train a T2 encoder on top of a frozen T1 encoder over
multi-instruction RVT chunks.

For each chunk, the frozen T1 encodes each instruction and (under
--route binding) emits its wiring; T2 runs the register-state core over the
chunk with that wiring and pools the written slots into an essence.
Supervision is value prediction, the binding heads, and (with
--distance-weight) the behavioral distance term, and (with --anchor-weight)
the behaviour anchor.

Usage (scripts/run_t2.sh is the canonical launcher):
    python -m datagen --rule cap=2 --batch-size 128 --n-states 8 \\
        --config configs/instr_alu_writers_chain010_degen025_aim050_nb16.json \\
        --count 3000000 \\
      | train_t2_encoder.py --t1-model runs/t1_anchor_nb16_s256_b128/encoder.pt \\
        --d-out 512 --op-cell-depth 4 --vp-head-depth 12 --n-pool-heads 16 \\
        --distance-weight 1.0 --anchor-weight 1.0 --lr 1.73e-4 --warmup-steps 30000 \\
        --n-steps 3000000 --out-dir "$OUT"
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from compressor.train import raw_batches, train_t2_encoder

from scripts._common import (
    resolve_device, add_common_train_args, open_run_dir, load_frozen_encoder)




def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--t1-model', required=True,
                   help='Path to T1 encoder.pt. Companion hparams.json '
                        'in the same dir is read automatically.')

    p.add_argument('--d-out', type=int, default=512,
                   help='T2 register-state width (d_value).')
    p.add_argument('--d-event', type=int, default=16,
                   help='Per-slot event-channel width (read/write trace).')
    p.add_argument('--op-cell-depth', type=int, default=1,
                   help='Number of op-cell blocks (1 = shallow baseline; '
                        '>1 stacks residual FFN blocks for deeper composition).')
    p.add_argument('--vp-head-depth', type=int, default=12,
                   help='vp value-prediction head hidden layers (residual '
                        'blocks with LayerNorm). 12 is the depth at which T2 '
                        'at len=2 is near-exact at held-out anchors '
                        '(EXPERIMENT_LOG, finding 35); a shallower head puts '
                        'more of the evaluation on the encoder.')
    p.add_argument('--n-pool-heads', type=int, default=1,
                   help='essence pool seed queries (1 = single-query sum; '
                        '>1 = multi-head, keeps multiple outputs separable). '
                        'Must divide d_out.')
    add_common_train_args(p, lr=1e-4)
    p.add_argument('--warmup-steps', type=int, default=10000,
                   help='Linear LR warmup from ~0 to --lr over this many '
                        'steps before the cosine schedule kicks in. Useful '
                        'for deeper encoders that stall at init under a high '
                        'starting LR. 0 = no warmup.')
    p.add_argument('--valid-weight', type=float, default=0.1,
                   help='Magnitude-validity loss weight. 0 for '
                        'corpora without invalid windows.')
    p.add_argument('--live-in-weight', type=float, default=0.1,
                   help='BCE on live_in_head (which regs are read).')
    p.add_argument('--live-out-weight', type=float, default=0.1,
                   help='BCE on live_out_head (which regs are written).')
    p.add_argument('--pc-writes-weight', type=float, default=0.1,
                   help='BCE on pc_writes_head (does chunk write PC).')
    p.add_argument('--in-slot-weight', type=float, default=0.1,
                   help='ListMLE on the input-slot register ordering.')
    p.add_argument('--out-slot-weight', type=float, default=0.1,
                   help='ListMLE on the output-slot register ordering.')
    p.add_argument('--value-predict-weight', type=float, default=1.0,
                   help='value prediction read from the essence: every '
                        "output's value, predicted as a set from the essence "
                        "and the values of the chunk's inputs in canonical "
                        'role order, which ride in each batch.')
    p.add_argument('--anchor-weight', type=float, default=0.0,
                   help='squared chord between each row\'s essence and the '
                        'behaviour anchor Φ: a learned function of what the '
                        'chunk does, averaged over anchor states drawn fresh '
                        'for each row. With it on, the distance term grades Φ.')
    p.add_argument('--distance-weight', type=float, default=0.0,
                   help='MSE between every two rows\' essence distance and '
                        'their behavioral distance at shared witness states, '
                        'inputs placed by canonical role, outputs combined by '
                        'root-mean-square.')
    p.add_argument('--vp-smooth-weight', type=float, default=0.2,
                   help='weight on the vp smooth-magnitude (ordering) term; the '
                        'per-bit target carries resolution.')

    p.add_argument('--route', choices=('binding', 'tokens'), default='binding',
                   help="How T2 gets per-instruction wiring. 'binding' "
                        "(default): from the frozen T1's PREDICTED "
                        'binding — the real tier-recursion test. '
                        "'tokens': decoded-token wiring (diagnostic A/B, not "
                        'a valid recursion result).')
    p.add_argument('--resume', type=str, default=None,
                   help='Resume from a run directory (weights plus its '
                        'train_state.pt: optimizer, LR schedule, step and RNG '
                        'continue) or from a bare t2.pt (weights only, fresh '
                        'optimizer). Model hparams must match.')
    p.add_argument('--no-compile', action='store_true',
                   help='Disable torch.compile (CUDA-graph) of the train '
                        'step. Compile is on by default (saturates the GPU); '
                        'disable for a bit-faithful eager run or fast-start '
                        'short runs.')
    args = p.parse_args()

    device = resolve_device('auto')
    save_dir, save = open_run_dir(args, 't2', suffix='_t2')

    t1 = load_frozen_encoder(args.t1_model, device)

    reader = raw_batches(sys.stdin.buffer)

    t2, losses = train_t2_encoder(
        reader, t1,
        d_out=args.d_out, d_event=args.d_event, op_cell_depth=args.op_cell_depth,
        vp_head_depth=args.vp_head_depth, n_pool_heads=args.n_pool_heads,
        lr=args.lr, n_steps=args.n_steps, log_every=args.log_every,
        warmup_steps=args.warmup_steps,
        valid_weight=args.valid_weight,
        live_in_weight=args.live_in_weight,
        live_out_weight=args.live_out_weight,
        pc_writes_weight=args.pc_writes_weight,
        in_slot_weight=args.in_slot_weight,
        out_slot_weight=args.out_slot_weight,
        value_predict_weight=args.value_predict_weight,
        vp_smooth_weight=args.vp_smooth_weight,
        distance_weight=args.distance_weight,
        anchor_weight=args.anchor_weight,
        t2_checkpoint=args.resume,
        t2_route=args.route,
        device=device,
        on_log=save, save_every=args.save_every,
        compile_step=not args.no_compile,
    )
    print(f'\nDone: {losses[-1]["step"]} steps, '
          f'final loss {losses[-1]["total"]:.4f}')

    save(t2, losses)
    print(f'Saved to {save_dir}')


if __name__ == '__main__':
    main()
