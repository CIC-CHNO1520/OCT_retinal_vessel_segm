"""
Master entry point for the OCT retinal vessel segmentation pipeline.

Usage:
    python master_run.py annotate              → open annotation GUI
    python master_run.py train                 → train Attention U-Net
    python master_run.py train --epochs 200    → train with custom settings
    python master_run.py test                  → run inference on Test set
    python master_run.py test --tta            → inference + test-time augmentation
    python master_run.py test --show           → inference + open result viewer
    python master_run.py all                   → annotate → train → test in sequence
"""

import argparse
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CKPT_BEST = os.path.join(BASE_DIR, 'checkpoints_artery_vein', 'best_model_multiclass.pth')
PRED_DIR  = os.path.join(BASE_DIR, 'OCT_Dataset_axial', 'Test', 'predictions')


# =========================================================================
# Subcommand handlers
# =========================================================================

def cmd_annotate(args):
    from annotate_vessels import main as annotate_main
    annotate_main()


def cmd_train(args):
    import train_unet
    train_args = train_unet.argparse.Namespace(
        epochs=args.epochs,
        batch=args.batch,
        lr=args.lr,
        size=args.size,
        ckpt_dir=args.ckpt_dir,
    )
    train_unet.train(train_args)


def cmd_test(args):
    import test_unet
    test_args = test_unet.argparse.Namespace(
        ckpt=args.ckpt or CKPT_BEST,
        tta=args.tta,
        threshold=args.threshold,
    )

    if not os.path.exists(test_args.ckpt):
        print(f"[ERROR] No checkpoint found at: {test_args.ckpt}")
        print("        Run  python master_run.py train  first.")
        sys.exit(1)

    test_unet.run_inference(test_args)

    if args.show:
        _open_results()


def cmd_all(args):
    print("=== Step 1/3 : Annotate ===")
    cmd_annotate(args)
    print("\n=== Step 2/3 : Train ===")
    cmd_train(args)
    print("\n=== Step 3/3 : Test ===")
    cmd_test(args)


# =========================================================================
# Result viewer
# =========================================================================

def _open_results():
    """Quick Tkinter viewer to browse overlay images in predictions/."""
    import tkinter as tk
    from PIL import Image, ImageTk

    overlays = sorted([
        f for f in os.listdir(PRED_DIR) if f.endswith('_overlay.png')
    ])
    if not overlays:
        print("No overlay images found in", PRED_DIR)
        return

    root = tk.Tk()
    root.title("Prediction Viewer")

    state = {'idx': 0}
    photo_ref = [None]

    info_var = tk.StringVar()
    tk.Label(root, textvariable=info_var, font=('Arial', 11)).pack(pady=4)

    canvas = tk.Canvas(root, bg='black')
    canvas.pack(fill=tk.BOTH, expand=True)

    def show(idx):
        state['idx'] = idx % len(overlays)
        path = os.path.join(PRED_DIR, overlays[state['idx']])
        img = Image.open(path)
        # Scale to fit ~1400px wide
        max_w = 1400
        if img.width > max_w:
            scale = max_w / img.width
            img = img.resize((max_w, int(img.height * scale)), Image.LANCZOS)
        photo_ref[0] = ImageTk.PhotoImage(img)
        canvas.config(width=img.width, height=img.height)
        canvas.delete('all')
        canvas.create_image(0, 0, anchor=tk.NW, image=photo_ref[0])
        info_var.set(f"[{state['idx']+1}/{len(overlays)}] {overlays[state['idx']]}   (← / → to navigate)")

    btn_frame = tk.Frame(root)
    btn_frame.pack(pady=4)
    tk.Button(btn_frame, text="◀ Prev", command=lambda: show(state['idx'] - 1)).pack(side=tk.LEFT, padx=8)
    tk.Button(btn_frame, text="Next ▶", command=lambda: show(state['idx'] + 1)).pack(side=tk.LEFT, padx=8)

    root.bind('<Left>',  lambda _: show(state['idx'] - 1))
    root.bind('<Right>', lambda _: show(state['idx'] + 1))

    show(0)
    root.mainloop()


# =========================================================================
# CLI
# =========================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="OCT retinal vessel segmentation pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest='cmd', required=True)

    # annotate
    sub.add_parser('annotate', help='Open the annotation GUI')

    # train
    p_train = sub.add_parser('train', help='Train the Attention U-Net')
    p_train.add_argument('--epochs', type=int,   default=150)
    p_train.add_argument('--batch',  type=int,   default=4)
    p_train.add_argument('--lr',     type=float, default=1e-4)
    p_train.add_argument('--size',   type=int,   default=512,
                         help='Square input size for the model')
    p_train.add_argument('--ckpt-dir', type=str,
                         default=os.path.join(BASE_DIR, 'checkpoints_artery_vein'),
                         help='Output checkpoint directory for artery/vein model')

    # test / inference
    p_test = sub.add_parser('test', help='Run inference on the Test set')
    p_test.add_argument('--ckpt',      type=str,   default=None,
                        help='Path to checkpoint (default: checkpoints/best_model.pth)')
    p_test.add_argument('--tta',       action='store_true',
                        help='Enable test-time augmentation (4 flips averaged)')
    p_test.add_argument('--threshold', type=float, default=0.5,
                        help='Ignored for multiclass checkpoints; kept for CLI compatibility')
    p_test.add_argument('--show',      action='store_true',
                        help='Open result viewer after inference')

    # all
    p_all = sub.add_parser('all', help='Run full pipeline: annotate → train → test')
    p_all.add_argument('--epochs', type=int,   default=150)
    p_all.add_argument('--batch',  type=int,   default=4)
    p_all.add_argument('--lr',     type=float, default=1e-4)
    p_all.add_argument('--size',   type=int,   default=512)
    p_all.add_argument('--ckpt-dir', type=str,
                       default=os.path.join(BASE_DIR, 'checkpoints_artery_vein'))
    p_all.add_argument('--tta',    action='store_true')
    p_all.add_argument('--threshold', type=float, default=0.5)
    p_all.add_argument('--show',   action='store_true')

    return parser


def main():
    sys.path.insert(0, BASE_DIR)
    import train_unet as _tu   # make argparse available in namespace
    import test_unet  as _te

    # Patch argparse into module namespace so cmd_train / cmd_test can use it
    _tu.argparse = argparse
    _te.argparse = argparse

    parser = build_parser()
    args = parser.parse_args()

    dispatch = {
        'annotate': cmd_annotate,
        'train':    cmd_train,
        'test':     cmd_test,
        'all':      cmd_all,
    }
    dispatch[args.cmd](args)


if __name__ == '__main__':
    main()
