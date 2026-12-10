#runs the training for either detector depending on which dataset we give it
#reads the trainng options from the command line
import argparse


#patience is how many passes we wait for the score to improve before stopping
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="dentex.yaml (on Drive)")
    parser.add_argument("--model", default="yolov8n.pt", help="COCO-pretrained start, or an SSL backbone")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--imgsz", type=int, default=1024, help="panoramics are wide; keep this large")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--project", default="runs")
    parser.add_argument("--name", default="dentex_yolov8n")
    parser.add_argument("--patience", type=int, default=30, help="early-stop patience")
    parser.add_argument("--mosaic", type=float, default=0.0,
                        help="mosaic augmentation. Default 0 (OFF) and that is deliberate: mosaic "
                             "stitches four images into a collage, which destroys the whole-arch "
                             "geometry. Numbering (detector/number_teeth.py) is derived from the "
                             "shape of the arch, so training on collages teaches against it.")
    parser.add_argument("--resume", action="store_true",
                        help="continue an interrupted run from its last.pt (Colab disconnected, etc.)")
    return parser.parse_args()


#resume starts at last.pt and can reuse the old settings
def main():
    args = parse_args()

    from ultralytics import YOLO
    run_folder = f"{args.project}/{args.name}"
    weights_folder = f"{run_folder}/weights"
    if args.resume:
        #use the last checkpoint to continue a run
        ckpt = f"{weights_folder}/last.pt"
        print(f"resuming from {ckpt} (other train args are read from the saved run)")
        model = YOLO(ckpt)
        model.train(resume=True)
    else:
        #use the requested settings for a new run
        model = YOLO(args.model)
        train_new_model_helper(model, args)
    #prints where the best weights and graphs ended up
    best = f"{weights_folder}/best.pt"
    print(f"\nBest weights: {best}")
    print(f"Curves + confusion matrix + val-prediction images: {run_folder}/")


def train_new_model_helper(model, args):
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        patience=args.patience,
        mosaic=args.mosaic,
        cache=True,
        plots=True,
        seed=0,
    )

#importing this file shouldn't start training
if __name__ == "__main__":
    main()
